"""Failure taxonomy: mutually exclusive, exhaustive, and each category reachable."""
import pytest

from a1.eval_harness import (
    FAILURE_CATEGORIES, aggregate, expression_operators, gold_operators, render_prompt_factory, run_episodes,
    score_episode,
)
from tests.pipeline.helpers import FakeTokenizer, make_record

RECORD = make_record(question="what is the percentage change in revenue from 2019 to 2020?")  # subtract(120,100), divide(#0,100)
SEARCH = 'Looking.\n<tool_call>\n{"name": "search_report", "arguments": {"query": "revenue 2020 2019"}}\n</tool_call>'
BAD_SEARCH = '<tool_call>\n{"name": "search_report", "arguments": {"query": "zzzz qqqq"}}\n</tool_call>'


def calc(expr):
    return '<tool_call>\n{"name": "calculate", "arguments": {"expression": "' + expr + '"}}\n</tool_call>'


def episode(turns, max_turns=6, record=RECORD):
    state = {"i": 0}

    def generate(prompts):
        out = turns[min(state["i"], len(turns) - 1)]
        state["i"] += 1
        return [out] * len(prompts)
    return score_episode(run_episodes([record], generate, render_prompt_factory(FakeTokenizer()), max_turns=max_turns)[0])


SCENARIOS = {
    "verified_correct": [SEARCH, calc("(120 - 100) / 100 * 100"), "Grew.\nFINAL ANSWER: 20%"],
    "correct_answer_unverified_trajectory": ["FINAL ANSWER: 20%"],
    "tool_protocol_failure": ['<tool_call>{"name": "calculate", "arguments": {oops}}</tool_call>'],
    "no_final_answer": [SEARCH],
    "formatting_failure": [SEARCH, calc("(120 - 100) / 100 * 100"), "It grew 20%"],
    "never_called_calculate": [SEARCH, "FINAL ANSWER: 35%"],
    "retrieval_failure": [BAD_SEARCH, calc("5 * 5"), "FINAL ANSWER: 25%"],
    "correct_calculation_wrong_final_answer": [SEARCH, calc("(120 - 100) / 100 * 100"), "FINAL ANSWER: 35%"],
    "incorrect_operands": [SEARCH, calc("(130 - 100) / 100 * 100"), "FINAL ANSWER: 30%"],
    "incorrect_formula": [SEARCH, calc("120 / 100"), "FINAL ANSWER: 120%"],
    "incorrect_calculation": [SEARCH, calc("120 - 100 / 100"), "FINAL ANSWER: 119"],
}


@pytest.mark.parametrize("category", list(SCENARIOS))
def test_each_category_is_reachable(category):
    score = episode(SCENARIOS[category], max_turns=3 if category == "no_final_answer" else 6)
    assert score["failure_category"] == category, (category, score["failure_category"], score["category"])


def test_scenarios_cover_every_declared_category():
    assert set(SCENARIOS) == set(FAILURE_CATEGORIES)


def test_unknown_tool_and_execution_error_are_protocol_failures():
    unknown = '<tool_call>{"name": "drop_tables", "arguments": {"x": "y"}}</tool_call>'
    assert episode([unknown, "FINAL ANSWER: 1"])["failure_category"] == "tool_protocol_failure"
    assert episode([SEARCH, calc("1 +"), "FINAL ANSWER: 1"])["failure_category"] == "tool_protocol_failure"


def test_counts_sum_to_n_and_never_double_count():
    scores = [episode(t, max_turns=3 if c == "no_final_answer" else 6) for c, t in SCENARIOS.items()] * 2
    agg = aggregate(scores)
    assert sum(agg["failure_taxonomy"].values()) == len(scores) == agg["n_questions"]
    assert set(agg["failure_taxonomy"]) == set(FAILURE_CATEGORIES)
    assert all(v == 2 for v in agg["failure_taxonomy"].values())          # each scenario counted once per repeat
    assert all(s["failure_category"] in FAILURE_CATEGORIES for s in scores)


def test_legacy_taxonomy_is_still_reported_unchanged():
    score = episode(SCENARIOS["incorrect_operands"])
    assert score["category"] == "calculation_wrong"                        # the pilot's coarse label is preserved
    assert "error_taxonomy" in aggregate([score])


def test_helpers():
    assert expression_operators("(120 - 100) / 100 * 100") == {"-", "/", "*"}
    assert expression_operators("1 +") is None
    assert expression_operators("-5") == set()                             # unary minus is not a binary operation
    assert gold_operators("subtract(120, 100), divide(#0, 100)") == {"-", "/"}
    assert gold_operators("table_max(revenue, none)") is None
    assert gold_operators("greater(5, 3)") == {"-"}


def test_table_operation_programs_fall_to_incorrect_formula():
    record = make_record(program="table_average(revenue, none)", exe="110.0", answer="110")
    turns = [SEARCH, calc("120 + 100"), "FINAL ANSWER: 220"]
    assert episode(turns, record=record)["failure_category"] in ("incorrect_formula", "retrieval_failure", "incorrect_operands")
