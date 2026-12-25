"""B2 segment weights: alignment with the real Qwen chat template, equivalence with A1 when weights are all 1."""

from a1.assemble import tool_trajectory_example
from a1.b2_segments import (
    SEGMENT_WEIGHTS, render_with_segments, render_with_turns, segment_summary, weighted_group_total,
)
from a1.chatdata import IGNORE_INDEX, render_with_mask, trained_text
from a1.finqa_data import build_b1_trajectory
from a1.train import supervised_token_count
from tests.pipeline.helpers import FakeTokenizer, make_record

TOK = FakeTokenizer()
RECORD = make_record(question="what is the percentage change in revenue 120 100?")


def example():
    messages, _ = build_b1_trajectory(RECORD)
    messages[0]["content"] = "I will search the report first."
    messages[0]["tool_calls"][0]["function"]["arguments"] = {"query": "revenue 2020 2019"}
    messages[2]["content"] = "Now I compute the change."
    messages[-1]["content"] = "Revenue grew twenty percent.\nFINAL ANSWER: 20%"
    return tool_trajectory_example(RECORD, messages, "B2", "test", {"status": "verified_tools_executed"}, {})


def segment_text(rendered, segment):
    kept = [t for t, s in zip(rendered["input_ids"], rendered["segments"]) if s == segment]
    return TOK.decode(kept)


def test_segments_follow_the_decided_mapping():
    ex = example()
    r = render_with_segments(TOK, ex["messages"], ex["tools"])
    reason, action, final = segment_text(r, "reason"), segment_text(r, "action"), segment_text(r, "final")
    assert "I will search the report first." in reason and "Now I compute the change." in reason
    assert "<tool_call>" not in reason and "FINAL ANSWER" not in reason
    assert action.count("<tool_call>") == 2 and action.count("</tool_call>") == 2 and '"name": "calculate"' in action
    assert action.count("<|im_end|>") == 2                       # each call turn's end-of-turn token belongs to the action
    assert "FINAL ANSWER: 20%" in final and "Revenue grew twenty percent." in final      # the WHOLE last assistant message
    assert final.endswith("<|im_end|>")
    assert "<tool_response>" not in reason + action + final and "financial analysis assistant" not in reason + action + final


def test_weights_are_1_1p5_2_on_supervised_tokens_and_0_elsewhere():
    ex = example()
    r = render_with_segments(TOK, ex["messages"], ex["tools"])
    for label, weight, segment in zip(r["labels"], r["weights"], r["segments"]):
        if label == IGNORE_INDEX:
            assert weight == 0.0 and segment is None
        else:
            assert weight == SEGMENT_WEIGHTS[segment]
    assert set(r["weights"]) == {0.0, 1.0, 1.5, 2.0}
    counts = segment_summary(r)
    assert counts["reason"] > 0 and counts["action"] > counts["reason"] and counts["final"] > 0
    assert sum(counts.values()) == r["n_trained"]


def test_labels_and_ids_are_identical_to_a1s_masking():
    ex = example()
    a1 = render_with_mask(TOK, ex["messages"], ex["tools"])
    b2 = render_with_segments(TOK, ex["messages"], ex["tools"])
    assert a1["input_ids"] == b2["input_ids"] and a1["labels"] == b2["labels"] and a1["n_trained"] == b2["n_trained"]
    assert "<tool_response>" not in trained_text(TOK, b2)


def test_unweighted_layers_get_weight_one_on_supervised_tokens_only():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi to the world."},
                {"role": "assistant", "content": "Hello, world!"}]
    r = render_with_segments(TOK, messages, None, weighted=False)
    assert set(r["weights"]) == {0.0, 1.0} and sum(r["weights"]) == r["n_trained"]


def test_all_ones_weights_reproduce_a1_normalisation_exactly():
    ex = example()
    ones = {"reason": 1.0, "action": 1.0, "final": 1.0}
    r = render_with_segments(TOK, ex["messages"], ex["tools"], weights=ones)
    assert weighted_group_total(r["weights"], r["labels"]) == supervised_token_count(r["labels"])
    weighted = render_with_segments(TOK, ex["messages"], ex["tools"])
    assert weighted_group_total(weighted["weights"], weighted["labels"]) > supervised_token_count(weighted["labels"])


def test_turn_ids_group_supervised_tokens_by_assistant_message():
    ex = example()
    r = render_with_turns(TOK, ex["messages"], ex["tools"])
    assert r["n_turns"] == 3
    assert set(r["turn_ids"]) == {-1, 0, 1, 2}
    for label, turn in zip(r["labels"], r["turn_ids"]):
        assert (label == IGNORE_INDEX) == (turn == -1)
    last = [t for t, turn in zip(r["input_ids"], r["turn_ids"]) if turn == 2]
    assert "FINAL ANSWER: 20%" in TOK.decode(last)


def test_a_final_message_with_a_tool_call_is_treated_as_action_not_final():
    ex = example()
    messages = ex["messages"][:-1]                 # ends with a tool observation; drop the final answer entirely
    r = render_with_segments(TOK, messages, ex["tools"])
    assert segment_summary(r)["final"] == 0
