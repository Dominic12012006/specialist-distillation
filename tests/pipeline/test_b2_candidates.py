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


# ------------------------------------------------------------------ regressions from the Kaggle B2 run (docs/B2_EXECUTION_NOTES.md)
def test_identical_concurrent_requests_make_one_api_call_and_one_cache_line(tmp_path):
    """Two questions with the same text at the same k used to race past the cache and store two responses under one key."""
    import time
    calls, lock = [], threading.Lock()

    def slow(request):
        with lock:
            calls.append(1)
            n = len(calls)
        time.sleep(0.1)
        return {"content": f"answer {n}", "tool_calls": []}
    path = tmp_path / "cache.jsonl"
    chat = C.ThreadSafeCachedChat(slow, str(path))
    out, start = [], threading.Barrier(6)
    threads = [threading.Thread(target=lambda: (start.wait(), out.append(chat({"q": 1})["content"]))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert out == ["answer 1"] * 6 and len(calls) == 1 and len(path.read_text().splitlines()) == 1
    assert chat.api_calls == 1 and chat.cache_hits == 5
    assert C.cache_duplicates(str(path)) == {"duplicate_groups": 0, "conflicting_duplicate_groups": 0}


def test_a_waiter_takes_over_when_the_owner_of_an_identical_request_fails(tmp_path):
    import time
    calls, lock = [], threading.Lock()

    def first_fails(request):
        with lock:
            calls.append(1)
            n = len(calls)
        time.sleep(0.05)
        if n == 1:
            raise ValueError("not retryable")
        return {"content": "ok", "tool_calls": []}
    chat = C.ThreadSafeCachedChat(first_fails, str(tmp_path / "c.jsonl"), max_requests=1)
    out, start = [], threading.Barrier(2)

    def work():
        start.wait()
        try:
            out.append(chat({"q": 1})["content"])
        except ValueError:
            out.append("error")
    threads = [threading.Thread(target=work) for _ in range(2)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert sorted(out) == ["error", "ok"] and chat._inflight == {}


def _finished_pool(tmp_path):
    run(tmp_path, {"live": 0}, ks=(1, 2))
    rows = C.read_attempts(str(tmp_path / "attempts.jsonl"))
    messages = {r["finqa_id"]: {"messages": r["messages"]} for r in rows if r["k"] == 1}
    pool, _ = C.candidate_pool(messages, rows, IDS, 3)
    return rows, pool, tmp_path / "cache.jsonl"


def test_duplicate_cache_keys_are_a_warning_but_corruption_is_an_error(tmp_path):
    rows, pool, cache = _finished_pool(tmp_path)
    clean = C.audit_candidate_pool(rows, pool, RECORDS, IDS, 3, str(cache))
    assert clean["ok"] and not clean["warnings"] and clean["candidates_reverified"] == 18
    entries = [json.loads(line) for line in cache.read_text().splitlines()]
    altered = {**entries[1], "response": {**entries[1]["response"], "content": "another sample"}}
    with open(cache, "a") as handle:                    # one identical and one conflicting duplicate, as on Kaggle
        handle.write(json.dumps(entries[0]) + "\n" + json.dumps(altered) + "\n")
    before = cache.read_bytes()
    audit = C.audit_candidate_pool(rows, pool, RECORDS, IDS, 3, str(cache))
    assert audit["ok"] and audit["raw_cache_integrity"]["ok"] is False
    assert audit["duplicate_groups"] == 2 and audit["conflicting_duplicate_groups"] == 1 and len(audit["warnings"]) == 1
    assert cache.read_bytes() == before                 # the evidence is never edited
    with open(cache, "a") as handle:
        handle.write(json.dumps({**entries[0], "key": "0" * 64}) + "\n")
    broken = C.audit_candidate_pool(rows, pool, RECORDS, IDS, 3, str(cache))
    assert not broken["ok"] and "key_mismatches" in broken["problems"][0]


def test_audit_rejects_missing_repeated_and_unverifiable_attempts(tmp_path):
    rows, pool, cache = _finished_pool(tmp_path)
    missing = C.audit_candidate_pool(rows[1:], pool, RECORDS, IDS, 3)
    assert not missing["ok"] and C.audit_candidate_pool(rows[1:], pool, RECORDS, IDS, 3, allow_incomplete=True)["ok"]
    assert not C.audit_candidate_pool(rows + rows[:1], pool, RECORDS, IDS, 3)["ok"]
    bad = json.loads(json.dumps(pool))
    bad[IDS[0]][1]["messages"][-1]["content"] = "FINAL ANSWER: 99%"
    audit = C.audit_candidate_pool(rows, bad, RECORDS, IDS, 3)
    assert not audit["ok"] and audit["candidate_failures"] == [[IDS[0], bad[IDS[0]][1]["k"]]]


def test_api_errors_are_described_without_leaking_the_key():
    exc = RuntimeError("401 bad key SECRET-VALUE\n for model")
    exc.status_code = 401
    text = C.describe_api_error(exc, ["SECRET-VALUE", None])
    assert text == "RuntimeError (HTTP 401): 401 bad key [redacted] for model"


def test_interrupt_cancels_queued_attempts(tmp_path):
    import time
    counter = {"live": 0}

    def progress(done, total, verified):
        raise KeyboardInterrupt
    slow = make_chat_fn(counter)
    chat = C.ThreadSafeCachedChat(lambda r: (time.sleep(0.02), slow(r))[1], str(tmp_path / "cache.jsonl"))
    with pytest.raises(KeyboardInterrupt):
        C.sample_candidates(RECORDS, IDS, range(1, 6), chat, "m", PARAMS, 7000, str(tmp_path / "attempts.jsonl"), workers=1, progress=progress)
    live = counter["live"]
    time.sleep(0.1)
    assert counter["live"] == live < 30                 # 30 attempts x 3 requests were queued; nothing keeps running
