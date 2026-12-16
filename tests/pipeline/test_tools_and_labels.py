import json

from a1.finqa_data import (
    build_b1_trajectory, build_fingerprint_index, sealed_shadow, cross_split_audit, label_audit, operand_coverage,
    program_operands, program_to_expression,
)
from a1.tools import ToolSession
from a1.verify_traj import verify_trajectory
from domain.finqa.tools.calculate import calculate
from tests.pipeline.helpers import make_record


def test_tool_session_rejects_model_supplied_report_and_extra_args():
    session = ToolSession(make_record())
    bad = session.execute("search_report", {"query": "revenue", "table": [["x"]]})
    assert not bad["success"] and bad["error_type"] == "bad_arguments"
    assert session.execute("search_report", {"query": ""})["error_type"] == "bad_arguments"
    assert session.execute("calculate", {"expression": 5})["error_type"] == "bad_arguments"
    assert session.execute("drop_tables", {"x": "y"})["error_type"] == "unknown_tool"
    ok = session.execute("calculate", {"expression": "(120 - 100) / 100"})
    assert ok["success"] and json.loads(ok["observation"])["result"] == 0.2
    assert session.execute("calculate", {"expression": "__import__('os')"})["error_type"] == "execution_error"


def test_search_observation_has_table_header_and_hits():
    session = ToolSession(make_record())
    result = session.execute("search_report", {"query": "revenue 2020"})
    obs = json.loads(result["observation"])
    assert any("[columns:  | 2020 | 2019]".replace("  ", " ") in r["text"] or "[columns:" in r["text"] for r in obs["results"] if r["source"] == "table")


def test_label_audit_statuses():
    assert label_audit(make_record())["label_status"] == "clean"
    assert label_audit(make_record(answer=""))["label_status"] == "unlabeled_answer"
    conflict = label_audit(make_record(answer="-20%"))
    assert conflict["label_status"] == "conflict"
    assert label_audit(make_record(exe="0.5"))["reason"] == "program_result_differs_from_exe_ans"
    assert label_audit(make_record(program="divide(1, 0)"))["reason"] == "program_failed"


def test_program_to_expression_matches_executor():
    table = [["", "a", "b"], ["row", "10", "20"]]
    for program, expected in [
        ("subtract(120, 100), divide(#0, 100)", 0.2),
        ("add(1, 2), add(#0, 3), divide(#1, const_3)", 2.0),
        ("multiply(2, 3), exp(#0, const_2)", 36.0),
        ("table_sum(row, none), divide(#0, const_2)", 15.0),
        ("table_average(row, none)", 15.0),
    ]:
        expression, yes_no = program_to_expression(program, table)
        assert not yes_no
        assert abs(calculate(expression)["result"] - expected) < 1e-9, (program, expression)
    expression, yes_no = program_to_expression("greater(5, 3)", table)
    assert yes_no and calculate(expression)["result"] > 0


def test_b1_trajectory_is_built_and_verified_under_same_protocol():
    record = make_record(question="what is the percentage change in revenue 120 100?")
    messages, info = build_b1_trajectory(record)
    assert info["rejected"] is None
    assert [m["role"] for m in messages] == ["assistant", "tool", "assistant", "tool", "assistant"]
    verdict = verify_trajectory(record, messages)
    assert verdict["accepted"], verdict["reasons"]
    # table_max cannot be expressed with calculate -> reported, not silently dropped
    messages, info = build_b1_trajectory(make_record(program="table_max(revenue, none)", exe="120", answer="120"))
    assert messages is None and "unsupported_program" in info["rejected"]
    messages, info = build_b1_trajectory(make_record(answer="-20%"))
    assert info["rejected"] == "label_conflict"


def test_operand_coverage():
    record = make_record()
    assert program_operands(record["program"]) == [120.0, 100.0, 100.0]
    assert operand_coverage(record, ['{"results": [{"text": "revenue | $ 120 | $ 100"}]}']) == 1.0
    assert operand_coverage(record, ["nothing"]) == 0.0


def test_cross_split_audit_flags_shared_report_and_hides_test_text():
    train = [make_record("A/1-1", filename="A/1"), make_record("B/1-1", filename="B/1", question="q different",
             table=[["", "x"], ["y", "1"]])]
    dev = [make_record("C/1-1", filename="C/1")]  # same table as train[0]
    test = [make_record("D/1-1", filename="B/1")]  # same filename as train[1]
    flagged, summary = cross_split_audit(train, dev, build_fingerprint_index(sealed_shadow(test)))
    assert all(k not in r for r in sealed_shadow(test) for k in ('program', 'gold_answer', 'execution_answer'))
    assert set(flagged) == {"A/1-1", "B/1-1"}
    assert summary["train_vs_dev"]["table"] == 1 and summary["train_vs_test"]["filename"] == 1
