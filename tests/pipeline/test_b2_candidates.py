import json
import threading

import pytest

from a1 import b2_candidates as C
from a1.teacher import BudgetExhausted, request_key
from tests.pipeline.helpers import make_record


def rec(i):
    table = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["uid", f"u{i}", "1"]]
    return make_record(f"Q{i}/2020/page_1.pdf-1", table=table, pre=[f"unique {i} ."],
                       question=f"what is the percentage change in revenue from 2019 to 2020 for segment variant {i}?")


RECORDS = {r["id"]: r for r in (rec(i) for i in range(6))}
IDS = sorted(RECORDS)
PARAMS = {"temperature": 1.0, "max_tokens": 900}


def make_chat_fn(counter, wrong_seeds=(), fail=None):
    lock = threading.Lock()

    def chat_fn(request):
        with lock:
            counter["live"] += 1
        if fail:
            raise fail
        n_tools = sum(m["role"] == "tool" for m in request["messages"])
        if n_tools == 0:
            return {"content": "Search.", "tool_calls": [{"name": "search_report", "arguments": json.dumps({"query": "revenue 2020 2019"})}]}
        if n_tools == 1:
            return {"content": "Compute.", "tool_calls": [{"name": "calculate", "arguments": json.dumps({"expression": "(120 - 100) / 100 * 100"})}]}
        answer = "35%" if request.get("seed") in wrong_seeds else "20%"
        return {"content": f"Grew.\nFINAL ANSWER: {answer}", "tool_calls": []}
    return chat_fn


def run(tmp_path, counter, ks=(1, 2, 3), workers=4, wrong_seeds=(), max_requests=None, **kw):
    chat = C.ThreadSafeCachedChat(make_chat_fn(counter, wrong_seeds), str(tmp_path / "cache.jsonl"), max_requests=max_requests)
    summary = C.sample_candidates(RECORDS, IDS, ks, chat, "m", PARAMS, 7000, str(tmp_path / "attempts.jsonl"), workers=workers, **kw)
    return chat, summary


def test_samples_use_distinct_seeds_and_distinct_cache_keys_and_verify(tmp_path):
    counter = {"live": 0}
    chat, summary = run(tmp_path, counter, wrong_seeds=(7002,))
    assert summary["tasks_total"] == 18 and summary["verified"] == 12 and summary["rejected"] == 6
    assert summary["rejection_reasons"]["final_answer_wrong"] == 6
    entries = [json.loads(l) for l in open(tmp_path / "cache.jsonl")]
    assert len(entries) == counter["live"] == 54 == len({e["key"] for e in entries})          # no duplicate API calls
    assert all(e["key"] == request_key(e["request"]) for e in entries)
    seeds = {e["request"]["seed"] for e in entries}
    assert seeds == {7001, 7002, 7003} and all(e["request"]["temperature"] == 1.0 for e in entries)
    rows = C.read_attempts(tmp_path / "attempts.jsonl")
    assert all("messages" in r for r in rows if r["status"] == "verified") and not any("messages" in r for r in rows if r["status"] == "rejected")


def test_resume_makes_no_new_api_calls_and_no_duplicate_attempts(tmp_path):
    counter = {"live": 0}
    run(tmp_path, counter)
    before = counter["live"]
    counter2 = {"live": 0}
    chat2, summary = run(tmp_path, counter2)
    assert counter2["live"] == 0 and summary["tasks_total"] == 0 and summary["already_done"] == 18
    rows = C.read_attempts(tmp_path / "attempts.jsonl")
    assert len(rows) == 18 and before == 54
    # extending K only runs the new sample index
    counter3 = {"live": 0}
    _, summary3 = run(tmp_path, counter3, ks=(1, 2, 3, 4))
    assert summary3["tasks_total"] == 6 and counter3["live"] == 18


def test_interrupted_run_resumes_from_the_cache_even_without_attempt_records(tmp_path):
    counter = {"live": 0}
    run(tmp_path, counter)
    (tmp_path / "attempts.jsonl").unlink()                      # attempts lost, request cache survived
    counter2 = {"live": 0}
    _, summary = run(tmp_path, counter2)
    assert counter2["live"] == 0 and summary["verified"] == 18  # replayed entirely from the cache


def test_torn_attempt_line_is_ignored(tmp_path):
    p = tmp_path / "attempts.jsonl"
    p.write_text(json.dumps({"finqa_id": "a", "k": 1, "status": "verified"}) + "\n" + '{"finqa_id": "b", "k"')
    rows = C.read_attempts(p)
    assert len(rows) == 1 and C.finished_pairs(rows) == {("a", 1)}


def test_hard_request_budget_is_never_exceeded_under_concurrency(tmp_path):
    counter = {"live": 0}
    chat, summary = run(tmp_path, counter, workers=8, max_requests=20)
    assert counter["live"] <= 20 and chat.api_calls <= 20
    assert summary["stopped_early"] and summary["not_attempted"] > 0
    lines = (tmp_path / "cache.jsonl").read_text().splitlines()
    assert len(lines) == chat.api_calls
    # a partially finished set of attempts is resumable with a new budget
    counter2 = {"live": 0}
    _, summary2 = run(tmp_path, counter2, workers=4)
    assert summary2["verified"] + summary2["rejected"] + summary["verified"] + summary["rejected"] >= 18


def test_systematic_failure_aborts_instead_of_burning_the_session(tmp_path):
    counter = {"live": 0}
    chat = C.ThreadSafeCachedChat(make_chat_fn(counter, fail=PermissionError("401")), str(tmp_path / "c.jsonl"), max_retries=1)
    with pytest.raises(PermissionError):
        C.sample_candidates(RECORDS, IDS, (1, 2, 3), chat, "m", PARAMS, 7000, str(tmp_path / "a.jsonl"), workers=2, abort_after_errors=4)
    assert counter["live"] < 18 * 3                             # stopped long before attempting everything
    assert C.read_attempts(tmp_path / "a.jsonl") == []          # failures are never recorded as results


def test_wall_clock_budget_stops_new_attempts(tmp_path):
    counter = {"live": 0}
    _, summary = run(tmp_path, counter, max_wall_s=-1)
    assert summary["not_attempted"] == 18 and counter["live"] == 0


def test_provenance_is_recorded_per_request_and_budget_counts_inflight(tmp_path):
    def chat_fn(request):
        return {"content": "x", "tool_calls": [], "meta": {"endpoint_host": "openrouter.ai", "served_by": "UpstreamA"}}
    chat = C.ThreadSafeCachedChat(chat_fn, str(tmp_path / "c.jsonl"), max_requests=2)
    chat({"a": 1}); chat({"a": 2})
    with pytest.raises(BudgetExhausted):
        chat({"a": 3})
    prov = json.loads((tmp_path / "c.jsonl").read_text().splitlines()[0])["provenance"]
    assert prov["served_by"] == "UpstreamA" and prov["endpoint_host"] == "openrouter.ai"
    assert chat({"a": 1})["content"] == "x" and chat.cache_hits == 1


def test_candidate_pool_has_a1_as_k0_and_reports_incomplete_sampling(tmp_path):
    a1 = {qid: {"messages": [{"role": "assistant", "content": f"a1 {qid}"}]} for qid in IDS}
    counter = {"live": 0}
    run(tmp_path, counter, ks=(1, 2))
    rows = C.read_attempts(tmp_path / "attempts.jsonl")
    pool, report = C.candidate_pool(a1, rows, IDS, k_total=4)
    assert all(c[0]["k"] == 0 and c[0]["source"] == "a1_reused" for c in pool.values())
    assert all([x["k"] for x in c] == [0, 1, 2] for c in pool.values())
    assert not report["complete"] and report["missing_attempts"] == 6                     # k=3 never ran
    pool, report = C.candidate_pool(a1, rows, IDS, k_total=3)
    assert report["complete"]
