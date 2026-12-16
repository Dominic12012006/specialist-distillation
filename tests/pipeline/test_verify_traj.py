import copy

from a1.finqa_data import build_b1_trajectory
from a1.protocol import make_assistant_message
from a1.verify_traj import verify_trajectory
from tests.pipeline.helpers import make_record

RECORD = make_record(question="what is the percentage change in revenue 120 100?")


def good():
    messages, _ = build_b1_trajectory(RECORD)
    return messages


def test_good_trajectory_accepted():
    assert verify_trajectory(RECORD, good())["accepted"]


def test_tampered_observation_rejected():
    m = good(); m[1]["content"] = '{"results": []}'
    assert "observation_not_reproducible" in verify_trajectory(RECORD, m)["reasons"]


def test_wrong_final_answer_rejected():
    m = good(); m[-1] = make_assistant_message("FINAL ANSWER: 35%", [])
    assert "final_answer_wrong" in verify_trajectory(RECORD, m)["reasons"]


def test_missing_marker_rejected():
    m = good(); m[-1] = make_assistant_message("It is 20%", [])
    assert "final_answer_marker_missing" in verify_trajectory(RECORD, m)["reasons"]


def test_ungrounded_numbers_rejected():
    m = good()
    m[2] = make_assistant_message("", [{"name": "calculate", "arguments": {"expression": "(777 - 100) / 100"}}])
    m[3] = {"role": "tool", "name": "calculate", "content": '{"result": 6.77}'}  # genuine result of the new call
    reasons = verify_trajectory(RECORD, m)["reasons"]
    assert any(r.startswith("ungrounded_numbers") for r in reasons)


def test_must_use_both_tools_and_search_first():
    m = good()[2:]  # starts with calculate
    assert "first_call_not_search_report" in verify_trajectory(RECORD, m)["reasons"]
    m = good()[:2] + [make_assistant_message("FINAL ANSWER: 20%", [])]
    assert "calculate_never_used" in verify_trajectory(RECORD, m)["reasons"]


def test_answer_not_derived_from_calculate_rejected():
    m = good()
    m[2] = make_assistant_message("", [{"name": "calculate", "arguments": {"expression": "120 - 100"}}])
    m[3] = {"role": "tool", "name": "calculate", "content": '{"result": 20}'}
    m[-1] = make_assistant_message("FINAL ANSWER: 0.2", [])
    # 0.2 is the gold value but no calculate result produced it
    assert "final_answer_not_derived_from_calculate" in verify_trajectory(RECORD, m)["reasons"]


def test_multiple_calls_in_one_turn_rejected():
    m = good()
    call = m[0]["tool_calls"][0]
    m[0]["tool_calls"] = [call, copy.deepcopy(call)]
    assert "multiple_tool_calls_in_turn" in verify_trajectory(RECORD, m)["reasons"]
