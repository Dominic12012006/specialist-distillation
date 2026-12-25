import pytest

from a1.eval_harness import (
    render_prompt_factory, run_episodes, score_episode, state_from_trace,
)
from a1.finqa_data import build_b1_trajectory
from a1.fewshot import fewshot_prefix, select_fewshot
from tests.pipeline.helpers import FakeTokenizer, make_record

TABLE = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["cost", "$ 50", "$ 40"]]


def candidates(n=6):
    records, items = {}, []
    for i in range(n):
        rec = make_record(f"R{i}/2020/page_1.pdf-1", filename=f"R{i}/2020/page_1.pdf",
                          table=TABLE + [["uid", str(i), "1"]], question="what is the percentage change in revenue 120 100?")
        records[rec["id"]] = rec
        messages, _ = build_b1_trajectory(rec)
        items.append({"id": rec["id"], "messages": messages})
    return records, items


def test_select_is_deterministic_distinct_reports_and_excludes_forbidden():
    records, items = candidates()
    a = select_fewshot(items, records, k=2, seed=1)
    b = select_fewshot(list(reversed(items)), records, k=2, seed=1)
    assert [d["finqa_id"] for d in a] == [d["finqa_id"] for d in b]
    assert len({records[d["finqa_id"]]["filename"] for d in a}) == 2
    forbidden = {a[0]["finqa_id"], a[1]["finqa_id"]}
    c = select_fewshot(items, records, k=2, seed=1, forbidden_ids=forbidden)
    assert not forbidden & {d["finqa_id"] for d in c}


def test_select_rejects_unsuitable_and_raises_when_short():
    records, items = candidates(3)
    items[0]["messages"] = items[0]["messages"][:2] + [items[0]["messages"][-1]]      # only one tool call
    items[1]["messages"][-1] = dict(items[1]["messages"][-1], content="x" * 5000)     # too long
    with pytest.raises(ValueError):
        select_fewshot(items, records, k=2, seed=1)
    with pytest.raises(ValueError):
        select_fewshot(items, {}, k=1, seed=1)                                         # not train records


def test_prefix_structure_and_scoring_ignores_demonstrations():
    records, items = candidates(3)
    demos = select_fewshot(items, records, k=2, seed=0)
    prefix = fewshot_prefix(demos)
    # per demonstration: user, assistant(call), tool, assistant(call), tool, assistant(final)
    assert [m["role"] for m in prefix] == ["user", "assistant", "tool", "assistant", "tool", "assistant"] * 2
    record = make_record(question="what is the percentage change in revenue from 2019 to 2020?")
    turns = ["FINAL ANSWER: 20%"]
    states = run_episodes([record], lambda ps: [turns[0]] * len(ps), render_prompt_factory(FakeTokenizer()),
                          prefix_messages=prefix)
    state = states[0]
    assert state["messages"][0]["role"] == "system" and state["messages"][1:1 + len(prefix)] == prefix
    assert state["trajectory_start"] == 2 + len(prefix)
    score = score_episode(state)
    assert score["n_calls"] == 0                      # demonstration tool calls are NOT counted as the model's calls
    assert score["failure_category"] == "correct_answer_unverified_trajectory"


def test_prefix_appears_in_the_rendered_prompt_but_trace_reconstruction_matches_live():
    records, items = candidates(3)
    prefix = fewshot_prefix(select_fewshot(items, records, k=2, seed=0))
    record = make_record(question="what is the percentage change in revenue from 2019 to 2020?")
    turns = ['<tool_call>\n{"name": "search_report", "arguments": {"query": "revenue 2020 2019"}}\n</tool_call>',
             '<tool_call>\n{"name": "calculate", "arguments": {"expression": "(120 - 100) / 100 * 100"}}\n</tool_call>',
             "Grew.\nFINAL ANSWER: 20%"]
    seen = {"i": 0, "prompts": []}

    def generate(prompts):
        seen["prompts"].append(prompts[0])
        out = turns[seen["i"]]
        seen["i"] += 1
        return [out] * len(prompts)
    live = run_episodes([record], generate, render_prompt_factory(FakeTokenizer()), prefix_messages=prefix)[0]
    assert "what is the percentage change in revenue 120 100?" in seen["prompts"][0]     # demonstration question present
    rebuilt = state_from_trace(record, {"messages": live["messages"], "status": live["status"], "prefix_len": len(prefix)})
    assert score_episode(rebuilt) == score_episode(live)
    assert score_episode(live)["trajectory_verified"] is True and score_episode(live)["n_calls"] == 2
    # WITHOUT telling the reconstruction about the prefix, demo calls would be miscounted -> prefix_len is required
    wrong = state_from_trace(record, {"messages": live["messages"], "status": live["status"]})
    assert score_episode(wrong)["n_calls"] > 2
