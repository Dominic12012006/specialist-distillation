import hashlib
import json

import pytest

from a1 import teacher as T
from a1.protocol import TOOL_SCHEMAS

FROZEN_TEACHER_SCHEMA_SHA256 = "889087c81d5563dd42869cf7ae8e7b20b158029dc32ac345c5cc4046a038617e"


def test_teacher_schema_is_frozen_so_the_paid_cache_stays_valid():
    digest = hashlib.sha256(json.dumps(T.TEACHER_TOOL_SCHEMAS, sort_keys=True).encode()).hexdigest()
    assert digest == FROZEN_TEACHER_SCHEMA_SHA256, "TEACHER_TOOL_SCHEMAS changed: every cached teacher response would be invalidated"


def test_student_schema_has_no_numeric_example_but_teacher_copy_keeps_the_pilot_text():
    student = json.dumps(TOOL_SCHEMAS)
    assert "(120 - 100)" not in student and "e.g." not in student
    calc = next(t for t in TOOL_SCHEMAS if t["function"]["name"] == "calculate")
    assert not any(ch.isdigit() for ch in json.dumps(calc["function"]["description"] + calc["function"]["parameters"]["properties"]["expression"]["description"]))
    assert TOOL_SCHEMAS != T.TEACHER_TOOL_SCHEMAS
    assert "(120 - 100)" in json.dumps(T.TEACHER_TOOL_SCHEMAS)


def test_requests_sent_to_the_teacher_use_the_frozen_schema(tmp_path):
    from tests.pipeline.test_teacher import GOOD_SCRIPT, RECORD, scripted_chat_fn
    fn = scripted_chat_fn(GOOD_SCRIPT)
    seen = []
    chat = T.CachedChat(lambda r: (seen.append(r), fn(r))[1], str(tmp_path / "c.jsonl"))
    T.run_teacher_episode(RECORD, chat, "m", {})
    assert seen and all(r["tools"] == T.TEACHER_TOOL_SCHEMAS for r in seen)


def test_provenance_comes_from_the_actual_client_not_from_config(tmp_path):
    def chat_fn(request):
        return {"content": "ok", "tool_calls": [], "finish_reason": "stop", "usage": {},
                "meta": {"endpoint_host": "openrouter.ai", "endpoint_base_url": "https://openrouter.ai/api/v1",
                         "model_returned": "openai/gpt-oss-120b", "served_by": "SomeUpstream"}}
    path = tmp_path / "c.jsonl"
    chat = T.CachedChat(chat_fn, str(path))
    response = chat({"model": "openai/gpt-oss-120b", "messages": []})
    assert "meta" not in response                                   # provenance is stored beside, not inside, the response
    entry = json.loads(path.read_text().splitlines()[0])
    prov = entry["provenance"]
    assert prov["endpoint_host"] == "openrouter.ai" and prov["served_by"] == "SomeUpstream"
    assert prov["model_requested"] == "openai/gpt-oss-120b" and prov["model_returned"] == "openai/gpt-oss-120b"
    assert prov["attempts"] == 1 and prov["recorded_utc"].endswith("Z")
    # replay returns the cached response without re-recording or contacting the provider
    chat2 = T.CachedChat(lambda r: pytest.fail("API call"), str(path))
    assert chat2({"model": "openai/gpt-oss-120b", "messages": []})["content"] == "ok"
    assert len(path.read_text().splitlines()) == 1


def test_endpoint_info_attribute_is_used_when_the_response_has_no_meta(tmp_path):
    def chat_fn(request):
        return {"content": "ok", "tool_calls": []}
    chat_fn.endpoint_info = {"endpoint_host": "api.groq.com"}
    path = tmp_path / "c.jsonl"
    T.CachedChat(chat_fn, str(path))({"model": "m", "messages": [1]})
    assert json.loads(path.read_text())["provenance"]["endpoint_host"] == "api.groq.com"


def test_sanitize_base_url_strips_credentials_and_query():
    assert T.sanitize_base_url("https://user:secret@openrouter.ai/api/v1/?key=abc#x") == "https://openrouter.ai/api/v1"
    assert T.sanitize_base_url("https://api.groq.com:8443/openai/v1") == "https://api.groq.com:8443/openai/v1"
    assert "secret" not in T.sanitize_base_url("https://user:secret@h.com/p")


def test_verify_cache_detects_corruption_and_counts_legacy_entries(tmp_path):
    path = tmp_path / "c.jsonl"
    good = {"model": "m", "messages": []}
    entries = [
        {"key": T.request_key(good), "request": good, "response": {"content": "a", "tool_calls": []},
         "provenance": {"endpoint_host": "h", "model_requested": "m", "served_by": "u"}},
        {"key": T.request_key({"x": 1}), "request": {"x": 1}, "response": {"content": "b", "tool_calls": []}},   # legacy: no provenance
    ]
    path.write_text("\n".join(json.dumps(e) for e in entries) + "\n")
    report = T.verify_cache(str(path))
    assert report["ok"] and report["entries"] == 2 and report["with_provenance"] == 1 and report["without_provenance_legacy"] == 1
    assert report["endpoints"] == {"h": 1} and report["served_by"] == {"u": 1}
    # tampering with a request breaks the key
    tampered = dict(entries[0], request={"model": "OTHER", "messages": []})
    dup = entries[1]
    path.write_text("\n".join(json.dumps(e) for e in (tampered, dup, dup)) + "\n" + '{"torn": ')
    bad = T.verify_cache(str(path))
    assert not bad["ok"] and bad["key_mismatches"] == 1 and bad["duplicate_keys"] == 1 and bad["unparseable_lines"] == 1
    path.write_text(json.dumps({"key": "k", "request": {}, "response": {"content": 5}}) + "\n")
    assert T.verify_cache(str(path))["malformed_responses"] == 1


def test_retry_honours_retry_after_header_and_has_bounded_waits(tmp_path):
    class Headers(dict):
        pass

    class Resp:
        headers = {"retry-after": "7"}

    class RateLimited(Exception):
        status_code = 429
        response = Resp()
    waits, attempts = [], {"n": 0}

    def flaky(request):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RateLimited()
        return {"content": "ok", "tool_calls": []}
    chat = T.CachedChat(flaky, str(tmp_path / "c.jsonl"), sleep=waits.append)
    assert chat({"a": 1})["content"] == "ok"
    assert waits == [7.0, 7.0] and json.loads((tmp_path / "c.jsonl").read_text())["provenance"]["attempts"] == 3
    assert T._retry_after_seconds(ValueError()) is None


def test_wall_clock_budget_stops_politely(tmp_path):
    from tests.pipeline.test_teacher import GOOD_SCRIPT, RECORD, scripted_chat_fn
    from tests.pipeline.helpers import make_record
    chat = T.CachedChat(scripted_chat_fn(GOOD_SCRIPT), str(tmp_path / "c.jsonl"))
    accepted, ledger = T.generate_verified([RECORD, make_record("X/1-1")], chat, "m", {}, max_wall_s=-1)
    assert accepted == [] and all(e["reasons"] == ["wall_clock_budget"] for e in ledger)


def test_existing_pilot_cache_matches_the_frozen_schema_if_present():
    """Cache-reuse proof against the real pilot cache (skipped when the private outputs are absent)."""
    import os
    path = "runs/a1_pilot/a1_work/teacher/cache/teacher_requests.jsonl"
    if not os.path.exists(path):
        pytest.skip("private pilot cache not present")
    report = T.verify_cache(path)
    assert report["ok"] and report["entries"] == 698
    first = json.loads(open(path).readline())
    assert first["request"]["tools"] == T.TEACHER_TOOL_SCHEMAS
