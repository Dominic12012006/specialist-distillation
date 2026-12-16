import pytest

from a1.assemble import tool_trajectory_example
from a1.chatdata import IGNORE_INDEX, assert_mask_invariants, assistant_spans, render_with_mask, trained_text
from a1.finqa_data import build_b1_trajectory
from a1.protocol import TOOL_SCHEMAS
from tests.pipeline.helpers import FakeTokenizer, make_record

TOK = FakeTokenizer()
RECORD = make_record(question="what is the percentage change in revenue 120 100?")


def example():
    messages, _ = build_b1_trajectory(RECORD)
    messages[0]["content"] = "I will search the report first."
    messages[0]["tool_calls"][0]["function"]["arguments"] = {"query": "revenue 2020 2019"}
    messages[2]["content"] = "Now I will compute the change."
    messages[-1]["content"] = "Revenue grew 20 percent.\nFINAL ANSWER: 20%"
    return tool_trajectory_example(RECORD, messages, "A1", "test", {"status": "verified_tools_executed"}, {})


def test_only_assistant_tokens_are_supervised():
    ex = example()
    rendered = render_with_mask(TOK, ex["messages"], ex["tools"])
    supervised = trained_text(TOK, rendered)
    # supervised: reasoning, the tool-call JSON, the final answer, and the closing end-of-turn token
    assert "I will search the report first." in supervised
    assert '"name": "search_report"' in supervised and '"name": "calculate"' in supervised
    assert "FINAL ANSWER: 20%" in supervised
    assert supervised.count("<|im_end|>") == 3  # one per assistant turn
    # NOT supervised: system prompt, tool schemas, user question, tool observations
    assert "financial analysis assistant" not in supervised
    assert "<tools>" not in supervised and "what is the percentage change" not in supervised
    assert "<tool_response>" not in supervised and '"results"' not in supervised and '"result"' not in supervised
    assert_mask_invariants(TOK, ex, rendered)


def test_labels_equal_input_ids_where_supervised_and_masked_elsewhere():
    ex = example()
    rendered = render_with_mask(TOK, ex["messages"], ex["tools"])
    for token, label in zip(rendered["input_ids"], rendered["labels"]):
        assert label in (IGNORE_INDEX, token)
    assert 0 < rendered["n_trained"] < rendered["n_tokens"] // 2


def test_observation_tokens_masked_even_when_observation_looks_like_assistant_text():
    ex = example()
    ex["messages"][3]["content"] = 'FINAL ANSWER: 99 {"result": 0.2}'
    rendered = render_with_mask(TOK, ex["messages"], ex["tools"])
    assert "99" not in trained_text(TOK, rendered)


def test_plain_chat_example_without_tools():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Say hi to the world."},
                {"role": "assistant", "content": "Hello, world!"}]
    rendered = render_with_mask(TOK, messages, None)
    assert trained_text(TOK, rendered).strip() == "Hello, world!<|im_end|>"


def test_too_long_is_flagged_not_truncated():
    ex = example()
    rendered = render_with_mask(TOK, ex["messages"], ex["tools"], max_len=50)
    assert rendered["too_long"] and len(rendered["input_ids"]) == rendered["n_tokens"]


def test_mask_check_detects_violations():
    ex = example()
    rendered = render_with_mask(TOK, ex["messages"], ex["tools"])
    rendered["labels"] = list(rendered["input_ids"])  # supervise everything
    with pytest.raises(AssertionError):
        assert_mask_invariants(TOK, ex, rendered)


def test_spans_are_prefix_consistent_for_all_assistant_turns():
    ex = example()
    full, spans = assistant_spans(TOK, ex["messages"], ex["tools"])
    assert len(spans) == 3
    for start, end in spans:
        assert full[end - len("<|im_end|>"):end] == "<|im_end|>"
