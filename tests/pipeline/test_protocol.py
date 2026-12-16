import json

from a1.protocol import (
    answers_match, extract_final_answer, format_observation, labels_consistent,
    make_assistant_message, parse_numeric, parse_tool_calls, text_before_tool_call,
)


def test_parse_tool_calls_valid_and_unclosed():
    text = 'Let me look.\n<tool_call>\n{"name": "search_report", "arguments": {"query": "revenue 2020"}}\n</tool_call>'
    calls, errors = parse_tool_calls(text)
    assert calls == [{"name": "search_report", "arguments": {"query": "revenue 2020"}}] and not errors
    unclosed = '<tool_call>\n{"name": "calculate", "arguments": {"expression": "1+1"}}'
    assert parse_tool_calls(unclosed)[0][0]["name"] == "calculate"
    assert text_before_tool_call(text) == "Let me look."


def test_parse_tool_calls_malformed():
    calls, errors = parse_tool_calls('<tool_call>{"name": "calculate", "arguments": {bad}}</tool_call>')
    assert calls == [] and errors and errors[0].startswith("invalid_json")
    calls, errors = parse_tool_calls('<tool_call>{"arguments": {}}</tool_call>')
    assert calls == [] and errors
    calls, _ = parse_tool_calls('<tool_call>{"name":"calculate","arguments":"{\\"expression\\": \\"2*3\\"}"}</tool_call>')
    assert calls[0]["arguments"] == {"expression": "2*3"}
    assert parse_tool_calls("no calls here") == ([], [])


def test_assistant_message_shape():
    m = make_assistant_message("hi", [{"name": "calculate", "arguments": {"expression": "1"}}])
    assert m["tool_calls"][0]["function"]["arguments"] == {"expression": "1"}
    assert "tool_calls" not in make_assistant_message("x", [])


def test_parse_numeric():
    assert parse_numeric("$1,234.50 million")["value"] == 1234.5
    assert parse_numeric("14.1%") == {"value": 14.1, "decimals": 1, "percent": True}
    assert parse_numeric("(5.2)")["value"] == -5.2
    assert parse_numeric("−3.8")["value"] == -3.8
    assert parse_numeric("2009, 2010")["value"] == 2009  # comma not a thousands separator
    assert parse_numeric("n/a") is None


def test_extract_final_answer():
    assert extract_final_answer("so\nFINAL ANSWER: 14.1%") == ("14.1%", True)
    assert extract_final_answer("The answer is 42") == ("42", False)
    assert extract_final_answer("") == (None, False)


def test_answers_match_percent_and_rounding():
    assert answers_match("14.1%", 0.14136)
    assert answers_match("14.14", 0.14136)       # x100 form without % sign
    assert answers_match("0.14", 0.14136)
    assert not answers_match("14.2%", 0.14136)
    assert not answers_match("1", 0.97656)       # coarse rounding rejected by relative bound
    assert answers_match("3.8", 3.8) and answers_match("-3.8", -3.8)
    assert not answers_match("3.8", -3.8)
    assert answers_match("yes", "yes") and not answers_match("yes", "no")
    assert not answers_match(None, 1.0)
    assert answers_match("$ 1,234", 1234.0)


def test_labels_consistent():
    assert labels_consistent("14.1%", 0.14136)[0] is True
    assert labels_consistent("0.96", 0.96667)[0] is True        # truncation tolerated
    assert labels_consistent("380", 3.8) == (False, "value_conflict") or labels_consistent("380", 3.8)[0] is True
    assert labels_consistent("", 3.8) == (None, "answer_field_empty")
    assert labels_consistent("-11.5%", 0.11349)[0] is False      # sign conflict
    assert labels_consistent("yes", "yes")[0] is True


def test_format_observation():
    result = {"success": True, "results": [{"source": "table", "index": 1, "text": "revenue | $ 120", "score": 1.0}]}
    obs = json.loads(format_observation("search_report", result, header="2020 | 2019"))
    assert obs["results"][0]["text"].startswith("[columns: 2020 | 2019]")
    assert "score" not in obs["results"][0]
    assert json.loads(format_observation("calculate", {"success": True, "result": 0.1 + 0.2}))["result"] == 0.3
    assert "error" in json.loads(format_observation("calculate", {"success": False, "error": "boom"}))
    empty = json.loads(format_observation("search_report", {"success": True, "results": []}))
    assert empty["results"] == [] and "note" in empty
