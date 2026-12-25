"""Regression tests for the calc_result_matches_gold correction (see docs/A1_METRIC_CORRECTION.md)."""
import json

import pytest

from a1.eval_harness import (
    aggregate, calc_result_matches_gold, render_prompt_factory, run_episodes, score_episode, state_from_trace,
)
from a1.protocol import answers_match
from tests.pipeline.helpers import FakeTokenizer, make_record


def legacy_calc_hit(value, gold):
    """The ORIGINAL rule from the Kaggle run, kept here only to document the defect."""
    return isinstance(value, (int, float)) and (
        answers_match(str(value), gold) or answers_match(str(-value), gold) or str(gold).lower() in ("yes", "no"))


# ---- the defect itself -----------------------------------------------------------------------
def test_original_defect_rejects_correct_full_precision_results():
    # real case class from the A1 run: calculator returns 14.1363636..., gold exe_ans is 0.14136
    assert legacy_calc_hit(14.13636364, 0.14136) is False           # the bug
    assert calc_result_matches_gold(14.13636364, 0.14136) is True   # corrected
    assert legacy_calc_hit(0.14136364, 0.14136) is False
    assert calc_result_matches_gold(0.14136364, 0.14136) is True
    assert calc_result_matches_gold(87.66728782, 0.8766728782) is True


# ---- correctness on both forms ---------------------------------------------------------------
@pytest.mark.parametrize("value,gold,expected", [
    (3.8, 3.8, True),
    (62154, 62154.0, True),                 # int vs float
    (62154.0, "62154.0", True),             # gold as string (normalized records store exe_ans as str)
    (20.0, 0.2, True),                      # percent form (x100)
    (0.2, 0.2, True),
    (-20.0, 0.2, True),                     # sign-flipped (b-a vs a-b): same leniency as the original rule
    (-0.04097, -0.04097, True),
    (4.097, -0.04097, True),                # |x100| form with flipped sign
    (0.0, 0.0, True),
    (1e-12, 0.0, True),
    (0.5, 0.0, False),
])
def test_numeric_matching(value, gold, expected):
    assert calc_result_matches_gold(value, gold) is expected


def test_wrong_values_are_rejected():
    assert calc_result_matches_gold(15.0, 0.14136) is False
    assert calc_result_matches_gold(62.37623762, 0.04097) is False        # wrong ratio
    assert calc_result_matches_gold(481630000, 62154.0) is False
    assert calc_result_matches_gold(14.2, 0.14136) is False               # rounded display is NOT a calc result


def test_tolerance_is_the_golds_own_rounding_not_looser():
    gold = 0.14136                                       # stored to 5 decimals: true value in +-5e-6
    assert calc_result_matches_gold(0.14136 + 4.9e-6, gold) is True
    assert calc_result_matches_gold(0.14136 + 5.5e-6, gold) is False
    # percent form: tolerance scales x100
    assert calc_result_matches_gold(14.136 + 4.9e-4, gold) is True
    assert calc_result_matches_gold(14.136 + 5.5e-4, gold) is False
    # the verifier's own 1e-4 absolute standard is looser than this, so nothing the verifier rejects is accepted here
    assert calc_result_matches_gold(0.14136 + 2e-4, gold) is False


def test_large_values_absorb_observation_formatting():
    # observations are formatted to 10 significant digits: 643822410.12345 -> 643822410.1
    assert calc_result_matches_gold(643822410.1, 643822410.12345) is True
    assert calc_result_matches_gold(643822411.0, 643822410.12345) is False


# ---- yes/no (latent second defect: the original returned True for ANY successful calculation) ---
def test_yes_no_uses_greater_convention():
    assert legacy_calc_hit(-5.0, "yes") is True and legacy_calc_hit(123.0, "no") is True   # documents the defect
    assert calc_result_matches_gold(2.0, "yes") is True
    assert calc_result_matches_gold(-2.0, "yes") is False
    assert calc_result_matches_gold(0.0, "no") is True
    assert calc_result_matches_gold(-2.0, "no") is True
    assert calc_result_matches_gold(2.0, "no") is False
    assert calc_result_matches_gold(2.0, " YES ") is True


# ---- invalid inputs --------------------------------------------------------------------------
@pytest.mark.parametrize("value", [None, "3.8", True, False, float("nan"), float("inf"), [1.0]])
def test_non_numeric_or_non_finite_results_are_rejected(value):
    assert calc_result_matches_gold(value, 3.8) is False


@pytest.mark.parametrize("gold", [None, "n/a", "", float("nan"), float("inf")])
def test_unparseable_gold_is_rejected(gold):
    assert calc_result_matches_gold(3.8, gold) is False


# ---- score_episode integration: legacy reproducible via injection, corrected is the default -------
def _states(record, expression):
    turns = [
        'Search.\n<tool_call>\n{"name": "search_report", "arguments": {"query": "revenue 2020 2019"}}\n</tool_call>',
        '<tool_call>\n{"name": "calculate", "arguments": {"expression": "' + expression + '"}}\n</tool_call>',
        "Revenue grew.\nFINAL ANSWER: 14.1%",
    ]
    state = {"i": 0}

    def generate(prompts):
        out = turns[state["i"]]
        state["i"] += 1
        return [out] * len(prompts)
    return run_episodes([record], generate, render_prompt_factory(FakeTokenizer()))


def test_score_episode_uses_corrected_rule_and_legacy_is_reproducible():
    # gold ratio 0.14136 (program divide(...)), model computes 120/849 -> 14.1342... use exact gold-matching value
    record = make_record(program="divide(120, 849)", exe="0.14134", answer="14.1%",
                         question="what is the ratio of revenue to the total in 2020?",
                         table=[["", "2020"], ["revenue", "$ 120"], ["total", "$ 849"]])
    state = _states(record, "120 / 849 * 100")[0]
    corrected = score_episode(state)
    legacy = score_episode(state, calc_matcher=legacy_calc_hit)
    assert corrected["calc_hit"] is True and legacy["calc_hit"] is False
    # nothing else about the score changes
    assert {k: v for k, v in corrected.items() if k not in ("calc_hit", "category")} == \
           {k: v for k, v in legacy.items() if k not in ("calc_hit", "category")}
    assert corrected["category"] == "correct"      # unchanged: final answer was right


def test_corrected_rule_changes_only_the_secondary_metric_not_accuracy():
    record = make_record(program="divide(120, 849)", exe="0.14134", answer="14.1%",
                         table=[["", "2020"], ["revenue", "$ 120"], ["total", "$ 849"]])
    state = _states(record, "120 / 849 * 100")[0]
    new, old = aggregate([score_episode(state)]), aggregate([score_episode(state, calc_matcher=legacy_calc_hit)])
    assert new["accuracy"] == old["accuracy"]
    assert new["tool_use"]["calc_result_matches_gold_rate"] == 1.0 and old["tool_use"]["calc_result_matches_gold_rate"] == 0.0
    assert {k: v for k, v in new["tool_use"].items() if k != "calc_result_matches_gold_rate"} == \
           {k: v for k, v in old["tool_use"].items() if k != "calc_result_matches_gold_rate"}


# ---- offline reconstruction from saved traces reproduces the live scoring exactly --------------------
def test_state_from_trace_reproduces_live_score():
    record = make_record(question="what is the percentage change in revenue from 2019 to 2020?")
    live = _states(record, "(120 - 100) / 100 * 100")[0]
    trace = {"messages": live["messages"], "status": live["status"]}
    rebuilt = state_from_trace(record, trace)
    assert score_episode(rebuilt) == score_episode(live)
    assert score_episode(rebuilt, calc_matcher=legacy_calc_hit) == score_episode(live, calc_matcher=legacy_calc_hit)


def test_state_from_trace_handles_errors_and_unanswered():
    record = make_record()
    turns = ['<tool_call>{"name": "calculate", "arguments": {"expression": "1 +"}}</tool_call>'] * 3
    live = run_episodes([record], lambda ps: [turns[0]] * len(ps), render_prompt_factory(FakeTokenizer()), max_turns=2)[0]
    rebuilt = state_from_trace(record, {"messages": live["messages"], "status": live["status"]})
    a, b = score_episode(live), score_episode(rebuilt)
    assert a == b and a["category"] in ("tool_execution_error", "max_turns_no_answer")
    # unknown tool / bad arguments recovered from observation text
    bad = {"messages": [
        {"role": "system", "content": "s"}, {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "drop", "arguments": {"x": "y"}}}]},
        {"role": "tool", "name": "drop", "content": json.dumps({"error": "Unknown tool: drop"})},
    ], "status": "max_turns"}
    call = state_from_trace(record, bad)["calls"][0]
    assert call["error_type"] == "unknown_tool" and call["valid"] is False and call["success"] is False
