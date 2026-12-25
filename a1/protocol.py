"""Single source of truth for the A1 tool protocol.

Training data, the teacher loop and the evaluation harness ALL import from
here, so the student is trained and evaluated under the same protocol:

* system prompt (SYSTEM_PROMPT) and tool schemas (TOOL_SCHEMAS),
* Qwen-native tool-call format: ``<tool_call>{"name":..,"arguments":{..}}</tool_call>``,
* tool observations are returned in a ``tool`` role message (masked from loss),
* the final reply ends with a single ``FINAL ANSWER: <value>`` line.
"""

import json
import math
import re

TOOL_NAMES = ("search_report", "calculate")

SYSTEM_PROMPT = (
    "You are a financial analysis assistant. You answer numerical questions about "
    "a company's annual-report excerpt (text and tables) that you cannot see "
    "directly. You can only read it through tools.\n\n"
    "Tools:\n"
    "- search_report(query): keyword search over the report text and tables. "
    "Returns the most relevant passages and table rows.\n"
    "- calculate(expression): evaluates an arithmetic expression using + - * / ** "
    "and parentheses. Use plain numbers only (no commas, $ or %).\n\n"
    "Rules:\n"
    "1. Use search_report to find every number you need. Never guess values from memory.\n"
    "2. Use calculate for all arithmetic. Make at most one tool call per turn, and "
    "briefly say what you are doing before each call.\n"
    "3. When you have the result, explain it in one or two sentences and end your "
    "reply with exactly one line: FINAL ANSWER: <number or yes/no>. "
    "Give percentages as a number followed by % (for example FINAL ANSWER: 14.1%). "
    "Give other values as plain numbers in the units used by the report."
)

# Student-facing tool schemas (used for training AND evaluation of every arm).
# NOTE: the calculate description deliberately contains NO concrete numbers: the pilot's description contained
# the example "(120 - 100) / 100 * 100", which the trained model copied verbatim on 1 of 24 dev questions.
# The teacher keeps a frozen copy of the pilot schema (a1.teacher.TEACHER_TOOL_SCHEMAS) purely so the
# existing teacher request cache stays valid; teacher trajectories never contained the example expression.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_report",
            "description": "Keyword search over the financial report text and tables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords describing the facts to look up.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Arithmetic expression built only from numbers found via search_report or given in the question.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]

# Only these argument names are accepted from a model. The report itself is
# bound by the harness and can never be supplied by the model.
ALLOWED_ARGUMENTS = {
    "search_report": ("query",),
    "calculate": ("expression",),
}

FINAL_ANSWER_RE = re.compile(r"FINAL ANSWER\s*:\s*(.+)", re.IGNORECASE)
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
NUMBER_RE = re.compile(r"[-+]?\(?\$?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?%?")


# --------------------------------------------------------------------------
# tool-call parsing
# --------------------------------------------------------------------------
def parse_tool_calls(text):
    """Extract Qwen-style tool calls from assistant text.

    Returns (calls, errors). Each call is {"name": str, "arguments": dict}.
    Errors are strings describing malformed calls (invalid JSON, wrong shape).
    """
    calls, errors = [], []
    for match in TOOL_CALL_RE.finditer(text or ""):
        body = match.group(1).strip()
        if not body:
            continue
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid_json: {exc.msg}")
            continue
        if not isinstance(payload, dict) or "name" not in payload:
            errors.append("invalid_shape: missing name")
            continue
        arguments = payload.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                errors.append("invalid_json: arguments string")
                continue
        if not isinstance(arguments, dict):
            errors.append("invalid_shape: arguments not an object")
            continue
        calls.append({"name": str(payload["name"]), "arguments": arguments})
    return calls, errors


def text_before_tool_call(text):
    """Assistant prose preceding the first <tool_call> block."""
    return (text or "").split("<tool_call>", 1)[0].strip()


def make_assistant_message(content, calls):
    """Canonical stored form of an assistant turn."""
    message = {"role": "assistant", "content": content or ""}
    if calls:
        message["tool_calls"] = [
            {"type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"]}}
            for c in calls
        ]
    return message


# --------------------------------------------------------------------------
# numeric parsing and answer matching
# --------------------------------------------------------------------------
def parse_numeric(text):
    """Parse a number from free text.

    Returns dict(value, decimals, percent) or None. Handles $, commas, a
    trailing %, unicode minus and accounting-style (123) negatives. Scale
    words (million, thousand) are ignored: the report's own units are used.
    """
    if text is None:
        return None
    s = str(text).strip().replace("−", "-").replace("–", "-")
    match = NUMBER_RE.search(s)
    if not match:
        return None
    token = match.group(0)
    negative = token.startswith("-") or (token.startswith("(") and token.rstrip("%").endswith(")"))
    percent = token.endswith("%") or bool(re.match(r"\s*%", s[match.end():]))
    digits = re.sub(r"[^\d.]", "", token)
    if not digits or digits.count(".") > 1:
        return None
    try:
        value = float(digits)
    except ValueError:
        return None
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    return {"value": -value if negative else value, "decimals": decimals, "percent": percent}


def extract_final_answer(text):
    """Return (answer_text, strict). strict=True when the marker line exists.

    The lenient fallback (last number in the text) is reported separately so a
    model that ignores the format is visible in the metrics.
    """
    if not text:
        return None, False
    matches = FINAL_ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip().splitlines()[0].strip(), True
    numbers = NUMBER_RE.findall(text)
    lowered = text.lower().strip()
    if numbers:
        return numbers[-1].strip(), False
    if lowered.endswith("yes") or lowered.endswith("no"):
        return lowered.split()[-1], False
    return None, False


def _is_yes_no(value):
    return str(value).strip().lower().rstrip(".") in ("yes", "no")


def answers_match(predicted, expected, rel_tol=0.01):
    """Score a predicted answer against a program-executed gold value.

    ``expected`` is FinQA's ``exe_ans`` (number or "yes"/"no"). FinQA reports
    ratios as fractions in ``exe_ans`` but as percentages in the human answer
    string, so a prediction is accepted in either form (x or 100x).

    A numeric prediction matches if it equals the gold value rounded to the
    prediction's own number of decimals AND is within ``rel_tol`` relative
    error. The relative bound stops a coarse "1" from matching 0.977.
    """
    if predicted is None or expected is None:
        return False
    if _is_yes_no(expected) or _is_yes_no(predicted):
        return str(predicted).strip().lower().rstrip(".") == str(expected).strip().lower()
    pred = parse_numeric(predicted)
    try:
        gold = float(expected)
    except (TypeError, ValueError):
        gold_parsed = parse_numeric(expected)
        if gold_parsed is None:
            return False
        gold = gold_parsed["value"]
    if pred is None or not math.isfinite(gold):
        return False
    for candidate in (gold, gold * 100.0):
        half_ulp = 0.5 * 10 ** (-pred["decimals"])
        diff = abs(pred["value"] - candidate)
        if diff <= half_ulp + 1e-9 and diff <= rel_tol * abs(candidate) + 1e-9:
            return True
    return False


def labels_consistent(answer_field, exe_answer):
    """Does FinQA's human ``answer`` string agree with its executed program?

    Returns (consistent: bool|None, reason). None means the answer field is
    empty/unparseable, so no judgement can be made (not the same as conflict).
    Truncation (0.96 vs 0.9667) is tolerated; scale (x100, x1e3, x1e6) is
    tolerated because reports mix units; sign/magnitude conflicts are not.
    """
    if answer_field is None or str(answer_field).strip() == "":
        return None, "answer_field_empty"
    if _is_yes_no(exe_answer) or _is_yes_no(answer_field):
        same = str(answer_field).strip().lower() == str(exe_answer).strip().lower()
        return same, "yes_no_equal" if same else "yes_no_conflict"
    pred = parse_numeric(answer_field)
    try:
        gold = float(exe_answer)
    except (TypeError, ValueError):
        return None, "exe_answer_not_numeric"
    if pred is None:
        return None, "answer_field_unparseable"
    value = pred["value"]
    for scale in (1.0, 100.0, 1e3, 1e6, 1e-3, 1e-6):
        candidate = gold * scale
        tolerance = max(10 ** (-pred["decimals"]), 1e-9) + 1e-4 * abs(candidate)
        if abs(value - candidate) <= tolerance:
            return True, "agree" if scale == 1.0 else f"agree_scale_{scale:g}"
    return False, "value_conflict"


# --------------------------------------------------------------------------
# observations
# --------------------------------------------------------------------------
def _format_number(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        return float(f"{value:.10g}")
    return value


def format_observation(name, result, header=None, max_text_chars=400):
    """Deterministic JSON string returned to the model as the tool observation."""
    if not isinstance(result, dict) or not result.get("success"):
        error = result.get("error") if isinstance(result, dict) else "unknown error"
        return json.dumps({"error": str(error)}, ensure_ascii=False)
    if name == "calculate":
        return json.dumps({"result": _format_number(result.get("result"))}, ensure_ascii=False)
    if name == "search_report":
        items = []
        for hit in result.get("results", []):
            text = hit["text"]
            if hit["source"] == "table" and header:
                text = f"[columns: {header}] {text}"
            items.append({
                "source": hit["source"],
                "index": hit["index"],
                "text": text[:max_text_chars],
            })
        payload = {"results": items}
        if not items:
            payload["note"] = "no matching passages; try different keywords"
        return json.dumps(payload, ensure_ascii=False)
    return json.dumps({"error": f"unknown tool {name}"})
