import pytest

from a1.assemble import (
    config_hash, domain_reasoning_example, language_example, seeded_order, split_train_val,
    tool_trajectory_example, validate_example,
)
from a1.eval_harness import aggregate, render_prompt_factory, run_episodes, score_episode, wilson_interval
from a1.finqa_data import build_b1_trajectory
from a1.protocol import SYSTEM_PROMPT
from a1.train import build_schedule, epoch_order, lr_factor, n_optimizer_steps, supervised_token_count
from tests.pipeline.helpers import FakeTokenizer, make_record

RECORD = make_record(question="what is the percentage change in revenue 120 100?")


def test_examples_validate_and_split_is_deterministic():
    messages, _ = build_b1_trajectory(RECORD)
    ex = tool_trajectory_example(RECORD, messages, "B1", "human_gold_program", {"status": "human_gold_program"}, {})
    assert validate_example(ex) and ex["id"].startswith("b1-tool-")
    lang = language_example({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
                             "prompt_sha1": "a" * 40}, "smol-rewrite", "rev")
    assert validate_example(lang) and lang["verification"]["status"] == "unverified_public"
    items = [{"id": f"x{i}"} for i in range(200)]
    t1, v1 = split_train_val(items, 0.1, 7)
    t2, v2 = split_train_val(list(reversed(items)), 0.1, 7)
    assert {i["id"] for i in v1} == {i["id"] for i in v2} and 5 < len(v1) < 40
    assert [i["id"] for i in seeded_order(items, 1)] == [i["id"] for i in seeded_order(list(reversed(items)), 1)]


def test_validate_rejects_bad_examples():
    messages, _ = build_b1_trajectory(RECORD)
    ex = tool_trajectory_example(RECORD, messages[:-1], "A1", "p", {}, {})
    with pytest.raises(ValueError):
        validate_example(ex)  # ends with a tool call turn, not a final assistant answer
    with pytest.raises(ValueError):
        validate_example({"id": "z"})


def test_domain_example_appends_marker_only_when_missing():
    entry = {"matched_id": "A-1", "operand_coverage": 1.0,
             "fino1": {"question": "ctx Question: q", "answer": "20%", "cot": "c", "response": "It is 20%."}}
    ex = domain_reasoning_example(entry)
    assert ex["messages"][-1]["content"].endswith("FINAL ANSWER: 20%") and validate_example(ex)
    entry["fino1"]["response"] = "yes.\nFINAL ANSWER: 20%"
    assert domain_reasoning_example(entry)["messages"][-1]["content"].count("FINAL ANSWER") == 1


def test_config_hash_changes_with_config():
    assert config_hash({"a": 1}) == config_hash({"a": 1}) != config_hash({"a": 2})


def test_schedule_is_deterministic_and_complete():
    s1, s2 = build_schedule(10, 3, 4, 42), build_schedule(10, 3, 4, 42)
    assert s1 == s2 and len(s1) == 9
    for epoch in range(3):
        seen = sorted(i for e, b in s1 if e == epoch for i in b)
        assert seen == list(range(10))
    assert epoch_order(10, 0, 42) != epoch_order(10, 1, 42)
    assert n_optimizer_steps(9, 4) == 3


def test_lr_schedule_and_token_count():
    assert lr_factor(0, 100) < lr_factor(2, 100) <= 1.0
    assert abs(lr_factor(99, 100) - 0.1) < 0.02
    assert supervised_token_count([-100, 5, -100, 7, 8]) == 3
    assert supervised_token_count([5, -100, 7]) == 1  # first label is never predicted


def scripted_generate(outputs_by_turn):
    state = {"turn": 0}

    def generate(prompts):
        out = outputs_by_turn[state["turn"]]
        state["turn"] += 1
        return [out] * len(prompts)
    return generate


def test_harness_scores_correct_tool_use_and_taxonomy():
    tok = FakeTokenizer()
    render = render_prompt_factory(tok)
    turns = [
        'Search.\n<tool_call>\n{"name": "search_report", "arguments": {"query": "revenue 2020 2019"}}\n</tool_call>',
        '<tool_call>\n{"name": "calculate", "arguments": {"expression": "(120 - 100) / 100 * 100"}}\n</tool_call>',
        "Revenue grew 20%.\nFINAL ANSWER: 20%",
    ]
    states = run_episodes([RECORD], scripted_generate(turns), render)
    score = score_episode(states[0])
    assert score["correct_strict"] and score["trajectory_verified"] and score["category"] == "correct"
    assert score["tool_selection_ok"] and score["search_first"] and score["retrieval_operand_coverage"] == 1.0

    # model that answers from memory: correct number, but no tools -> separate failure category
    states = run_episodes([RECORD], scripted_generate(["FINAL ANSWER: 20%"]), render)
    score = score_episode(states[0])
    assert score["correct_strict"] and not score["trajectory_verified"]  # accuracy and tool use reported apart
    assert score["n_calls"] == 0

    states = run_episodes([RECORD], scripted_generate(['<tool_call>{"name": "calculate", "arguments": {oops}}</tool_call>']), render)
    assert score_episode(states[0])["category"] == "malformed_tool_call"
    states = run_episodes([RECORD], scripted_generate(['<tool_call>{"name": "calculate", "arguments": {"expression": "1 +"}}</tool_call>'] * 6), render, max_turns=2)
    assert score_episode(states[0])["category"] in ("tool_execution_error", "max_turns_no_answer")


def test_aggregate_and_wilson():
    tok = FakeTokenizer()
    states = run_episodes([RECORD, RECORD], scripted_generate(["FINAL ANSWER: 20%"]), render_prompt_factory(tok))
    agg = aggregate([score_episode(s) for s in states])
    assert agg["accuracy"]["all_dev_strict"]["accuracy"] == 1.0
    assert agg["tool_use"]["any_tool_call_rate"] == 0.0 and agg["tool_use"]["fully_verified_trajectory_rate"] == 0.0
    low, high = wilson_interval(5, 10)
    assert low < 0.5 < high and wilson_interval(0, 0) == (None, None)
