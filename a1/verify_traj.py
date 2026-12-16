"""Independent verification of tool trajectories.

A trajectory is accepted only if every tool call is RE-EXECUTED here against
the real tools and reproduces the stored observation, and the final answer
matches the program-executed FinQA value. No language model is consulted.
"""

import json
import re

from a1.finqa_data import extract_numbers, number_in
from a1.protocol import answers_match, extract_final_answer
from a1.tools import ToolSession

# Small numbers an expression may legitimately introduce without retrieving them
# (unit conversions, percent scaling, averaging counts).
ALLOWED_CONSTANTS = (0, 1, 2, 3, 4, 5, 10, 12, 100, 1000, 1_000_000, 365)
EXPR_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
MAX_FINAL_CHARS = 1200


def verify_trajectory(record, messages):
    """Verify assistant/tool messages (excluding system and user prompt).

    Returns dict(accepted, reasons, checks, n_calls). ``reasons`` lists every
    failed check so rejections are never silent.
    """
    reasons = []
    checks = {}
    session = ToolSession(record)
    question_numbers = [abs(n) for n in extract_numbers(record["question"])]
    observed_numbers = []
    calc_results = []
    tools_used = []

    index = 0
    n_calls = 0
    final_text = None
    while index < len(messages):
        message = messages[index]
        if message["role"] != "assistant":
            reasons.append("unexpected_role_order")
            break
        calls = message.get("tool_calls") or []
        if not calls:
            final_text = message.get("content", "")
            if index != len(messages) - 1:
                reasons.append("content_after_final_answer")
            break
        if len(calls) != 1:
            reasons.append("multiple_tool_calls_in_turn")
            break
        function = calls[0]["function"]
        name, arguments = function["name"], function["arguments"]
        if index + 1 >= len(messages) or messages[index + 1]["role"] != "tool":
            reasons.append("missing_tool_observation")
            break

        result = session.execute(name, arguments)  # real execution
        n_calls += 1
        tools_used.append(name)
        if not result["success"]:
            reasons.append(f"tool_error:{name}:{result['error_type']}")
            break
        if result["observation"] != messages[index + 1]["content"]:
            reasons.append("observation_not_reproducible")
            break

        if name == "search_report":
            observed_numbers.extend(abs(n) for n in extract_numbers(result["observation"]))
        else:
            expression = arguments["expression"]
            allowed = observed_numbers + question_numbers + calc_results + list(ALLOWED_CONSTANTS)
            ungrounded = [
                float(tok) for tok in EXPR_NUMBER_RE.findall(expression)
                if not number_in(float(tok), allowed)
            ]
            if ungrounded:
                reasons.append(f"ungrounded_numbers:{ungrounded[:3]}")
            calc_results.append(abs(result["raw"]["result"]))
        index += 2

    checks["n_tool_calls"] = n_calls
    checks["tools_used"] = tools_used
    if final_text is None and not reasons:
        reasons.append("no_final_answer_message")

    if not reasons:
        if not tools_used or tools_used[0] != "search_report":
            reasons.append("first_call_not_search_report")
        if "calculate" not in tools_used:
            reasons.append("calculate_never_used")

    if final_text is not None and not reasons:
        answer, strict = extract_final_answer(final_text)
        checks["final_answer"] = answer
        if not strict:
            reasons.append("final_answer_marker_missing")
        elif len(final_text) > MAX_FINAL_CHARS or "<think" in final_text.lower():
            reasons.append("final_message_malformed")
        elif not answers_match(answer, record["execution_answer"]):
            reasons.append("final_answer_wrong")
        elif str(record["execution_answer"]).lower() not in ("yes", "no"):
            derived = any(answers_match(answer, value) for value in calc_results) or any(
                answers_match(answer, -value) for value in calc_results
            )
            if not derived:
                reasons.append("final_answer_not_derived_from_calculate")
    checks["accepted"] = not reasons
    return {"accepted": not reasons, "reasons": reasons, "checks": checks, "n_calls": n_calls}


def messages_json(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True)
