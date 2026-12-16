import json

import pytest

from a1.teacher import BudgetExhausted, CachedChat, generate_verified, run_teacher_episode
from tests.pipeline.helpers import make_record

RECORD = make_record(question="what is the percentage change in revenue from 2019 to 2020?")


def scripted_chat_fn(script):
    """Return a chat_fn that replays ``script`` and counts real calls."""
    state = {"calls": 0}

    def chat_fn(request):
        response = script[state["calls"]]
        state["calls"] += 1
        return response
    chat_fn.state = state
    return chat_fn


def call(name, **arguments):
    return {"content": f"Using {name}.", "tool_calls": [{"name": name, "arguments": json.dumps(arguments)}],
            "finish_reason": "tool_calls", "usage": {}}


GOOD_SCRIPT = [
    call("search_report", query="revenue 2020 2019"),
    call("calculate", expression="(120 - 100) / 100 * 100"),
    {"content": "Revenue grew 20%.\nFINAL ANSWER: 20%", "tool_calls": [], "finish_reason": "stop", "usage": {}},
]


def test_episode_executes_real_tools_and_verifies(tmp_path):
    chat = CachedChat(scripted_chat_fn(GOOD_SCRIPT), str(tmp_path / "c.jsonl"))
    accepted, ledger = generate_verified([RECORD], chat, "m", {})
    assert len(accepted) == 1 and ledger[0]["status"] == "verified"
    roles = [m["role"] for m in accepted[0]["messages"]]
    assert roles == ["assistant", "tool", "assistant", "tool", "assistant"]
    assert "[columns:" in accepted[0]["messages"][1]["content"] or "results" in accepted[0]["messages"][1]["content"]


def test_cache_resume_makes_zero_api_calls(tmp_path):
    path = str(tmp_path / "c.jsonl")
    fn = scripted_chat_fn(GOOD_SCRIPT)
    generate_verified([RECORD], CachedChat(fn, path), "m", {})
    assert fn.state["calls"] == 3
    fn2 = scripted_chat_fn([])  # any real call would raise IndexError
    chat2 = CachedChat(fn2, path)
    accepted, _ = generate_verified([RECORD], chat2, "m", {})
    assert len(accepted) == 1 and fn2.state["calls"] == 0 and chat2.cache_hits == 3


def test_torn_cache_line_is_ignored(tmp_path):
    path = tmp_path / "c.jsonl"
    path.write_text('{"key": "abc", "response": {"content": "x"\n')
    CachedChat(lambda r: {}, str(path))  # must not raise


def test_budget_exhaustion_is_reported_not_silent(tmp_path):
    chat = CachedChat(scripted_chat_fn(GOOD_SCRIPT), str(tmp_path / "c.jsonl"), max_requests=1)
    accepted, ledger = generate_verified([RECORD, make_record("X/1-1")], chat, "m", {})
    assert accepted == []
    assert any("budget_exhausted" in e.get("reasons", []) for e in ledger)


def test_wrong_answer_rejected_with_reason(tmp_path):
    script = GOOD_SCRIPT[:2] + [{"content": "FINAL ANSWER: 35%", "tool_calls": [], "finish_reason": "stop", "usage": {}}]
    chat = CachedChat(scripted_chat_fn(script), str(tmp_path / "c.jsonl"))
    accepted, ledger = generate_verified([RECORD], chat, "m", {})
    assert accepted == [] and "final_answer_wrong" in ledger[0]["reasons"]


def test_tool_error_and_parallel_calls_rejected(tmp_path):
    bad = [call("calculate", expression="1 +")]
    chat = CachedChat(scripted_chat_fn(bad), str(tmp_path / "a.jsonl"))
    result = run_teacher_episode(RECORD, chat, "m", {})
    assert result["status"] == "rejected" and result["reason"].startswith("tool_error:calculate")
    parallel = [{"content": "", "tool_calls": [{"name": "calculate", "arguments": "{}"}] * 2,
                 "finish_reason": "tool_calls", "usage": {}}]
    chat = CachedChat(scripted_chat_fn(parallel), str(tmp_path / "b.jsonl"))
    assert run_teacher_episode(RECORD, chat, "m", {})["reason"] == "multiple_tool_calls_in_turn"


def test_retry_on_rate_limit(tmp_path):
    class RateLimited(Exception):
        status_code = 429
    attempts = {"n": 0}

    def flaky(request):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RateLimited()
        return {"content": "ok", "tool_calls": []}
    chat = CachedChat(flaky, str(tmp_path / "c.jsonl"), sleep=lambda s: None)
    assert chat({"a": 1})["content"] == "ok" and attempts["n"] == 3
    with pytest.raises(ValueError):
        CachedChat(lambda r: (_ for _ in ()).throw(ValueError("fatal")), str(tmp_path / "d.jsonl"))({"b": 2})
