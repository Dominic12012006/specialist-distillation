import copy

import pytest

from a1.assemble import tool_trajectory_example
from a1.b1_verify import verify_b1_dataset, verify_b1_example
from a1.finqa_data import build_b1_trajectory
from tests.pipeline.helpers import make_record

TABLE = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["uid", "u", "1"]]


def build(rid="R/2020/page_1.pdf-1", **kw):
    rec = make_record(rid, filename=rid.rsplit("-", 1)[0], question="what is the percentage change in revenue 120 100?", table=TABLE, **kw)
    msgs, _ = build_b1_trajectory(rec)
    ex = tool_trajectory_example(rec, msgs, "B1", "human", {"status": "human_gold_program"}, {})
    return rec, ex


def test_valid_b1_example_has_no_problems():
    rec, ex = build()
    assert verify_b1_example(ex, rec) == []


@pytest.mark.parametrize("mutate,expected", [
    (lambda e: e["messages"][4]["tool_calls"][0]["function"]["arguments"].update(expression="120 - 100"), "expression_differs_from_gold_program"),
    (lambda e: e["messages"][4]["tool_calls"][0]["function"]["arguments"].update(expression="(130 - 100) / 100"), "expression_differs_from_gold_program"),
    (lambda e: e["messages"][-1].update(content="FINAL ANSWER: 35%"), "final_answer_text_is_not_the_human_answer"),
    (lambda e: e["messages"][2].update(content="I will search"), "unexpected_assistant_text_before_final_answer"),
    (lambda e: e["messages"][2]["tool_calls"][0]["function"]["arguments"].update(query="revenue"), "search_query_is_not_the_question"),
    (lambda e: e.update(arm="A1"), "wrong_arm_or_layer"),
    (lambda e: e["verification"].update(status="verified_tools_executed"), "wrong_verification_status"),
])
def test_tampering_is_detected(mutate, expected):
    rec, ex = build()
    ex = copy.deepcopy(ex)
    mutate(ex)
    problems = " ".join(verify_b1_example(ex, rec))
    assert expected in problems


def test_conflicting_source_label_is_flagged():
    rec, ex = build()
    rec = dict(rec, gold_answer="-20%")        # the source record's human answer now contradicts its program
    assert "source_label_not_clean" in verify_b1_example(ex, rec)


def test_dataset_level_checks():
    recs, exs = {}, []
    for i in range(4):
        rec, ex = build(f"R{i}/2020/page_1.pdf-1")
        recs[rec["id"]] = rec
        exs.append(ex)
    pool = list(recs)
    report = verify_b1_dataset(exs, recs, set(), pool, size_matched=exs[:2], expected_counts=4)
    assert report["ok"] and report["size_matched_is_prefix_of_full"] and report["unique_questions"] == 4
    assert not verify_b1_dataset(exs, recs, {exs[0]["finqa_id"]}, pool)["ok"]                    # dev leakage
    assert not verify_b1_dataset(exs, recs, set(), pool[1:])["ok"]                                # outside clean pool
    assert not verify_b1_dataset(exs, recs, set(), pool, size_matched=exs[1:3])["ok"]             # not a prefix
    assert not verify_b1_dataset(exs, recs, set(), pool, expected_counts=5)["ok"]                 # wrong size
    assert not verify_b1_dataset(exs + [exs[0]], recs, set(), pool)["ok"]                         # duplicate ids
    orphan = dict(exs[0], id="b1-tool-ghost", finqa_id="GHOST")
    assert verify_b1_dataset([orphan], recs, set(), pool)["problem_counts"] == {"source_record_not_in_train": 1}
