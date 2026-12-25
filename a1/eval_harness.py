"""Evaluation harness: any model -> same tool loop -> same scoring.

A0 (untrained base) and A1 (base + adapter) are evaluated through exactly this
code: same system prompt, tool schemas, real tool execution, greedy decoding,
turn limit and scoring. ``generate_fn`` is the only model-specific part.
"""

import ast
import collections
import json
import math
import re

from a1.finqa_data import label_audit, number_in, operand_coverage, program_operands
from a1.protocol import (
    SYSTEM_PROMPT,
    TOOL_SCHEMAS,
    answers_match,
    extract_final_answer,
    make_assistant_message,
    parse_tool_calls,
    text_before_tool_call,
)
from a1.tools import ToolSession
from a1.verify_traj import verify_trajectory
from domain.finqa.verification.answer_verifier import FinQAExecutionError, parse_program

MAX_CALLS_PER_TURN = 4


def render_prompt_factory(tokenizer, tools=None):
    tools = TOOL_SCHEMAS if tools is None else tools

    def render(messages):
        return tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True)
    return render


def run_episodes(records, generate_fn, render_prompt, max_turns=6, progress=None, prefix_messages=None):
    """Run the multi-turn tool loop for every record in lock-step batches.

    ``generate_fn(list[str]) -> list[str]`` returns one completion per prompt
    (text up to the end-of-turn token). Returns one state dict per record.

    ``prefix_messages`` (few-shot demonstrations: complete user/assistant/tool exchanges) are placed
    between the system prompt and the real question. They are NOT part of the scored trajectory:
    ``state["trajectory_start"]`` marks where the model's own episode begins.
    """
    prefix = list(prefix_messages or [])
    states = [{
        "record": record,
        "session": ToolSession(record),
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, *prefix,
                     {"role": "user", "content": record["question"]}],
        "trajectory_start": 2 + len(prefix),
        "calls": [],
        "raw_turns": [],
        "malformed_turns": 0,
        "extra_calls_ignored": 0,
        "final_text": None,
        "status": None,
    } for record in records]

    for turn in range(max_turns):
        active = [s for s in states if s["status"] is None]
        if not active:
            break
        outputs = generate_fn([render_prompt(s["messages"]) for s in active])
        for state, output in zip(active, outputs):
            state["raw_turns"].append(output)
            calls, errors = parse_tool_calls(output)
            if errors and not calls:
                state["malformed_turns"] += 1
                state["status"] = "malformed_tool_call"
                continue
            if not calls:
                state["final_text"] = output.strip()
                state["messages"].append(make_assistant_message(output.strip(), []))
                state["status"] = "answered"
                continue
            if len(calls) > MAX_CALLS_PER_TURN:
                state["extra_calls_ignored"] += len(calls) - MAX_CALLS_PER_TURN
                calls = calls[:MAX_CALLS_PER_TURN]
            state["messages"].append(make_assistant_message(text_before_tool_call(output), calls))
            for call in calls:
                result = state["session"].execute(call["name"], call["arguments"])
                state["calls"].append({
                    "name": call["name"], "arguments": call["arguments"],
                    "valid": result["error_type"] in (None, "execution_error"),
                    "success": result["success"], "error_type": result["error_type"],
                    "observation": result["observation"], "raw": result["raw"],
                })
                state["messages"].append({"role": "tool", "name": call["name"],
                                          "content": result["observation"]})
        if progress:
            progress(turn + 1, sum(s["status"] is not None for s in states), len(states))
    for state in states:
        if state["status"] is None:
            state["status"] = "max_turns"
    return states


# --- calculate() result vs gold (corrected definition; see docs/A1_METRIC_CORRECTION.md) ---------
# A calculator result is an UNROUNDED number, so it must not be judged at "its own precision"
# the way a human-written final answer is (that rule demanded ~1e-9 agreement with a gold value
# that FinQA only stores to 5 decimals: the project executor does round(result, 5)).
GOLD_DECIMALS = 5          # official FinQA exe_ans precision (answer_verifier.execute_program)
OBSERVATION_REL_SLACK = 1e-9   # calculate observations are formatted to 10 significant digits


def calc_result_matches_gold(value, gold):
    """Does one calculate() result equal the gold answer (up to the gold's own rounding)?

    * numeric gold: match x or 100x (FinQA stores ratios as fractions, answers as percents),
      within half a unit of the 5th decimal of the gold (scaled for the 100x form) plus a
      1e-9 relative slack for observation formatting. The sign-flipped result is also
      accepted (same leniency as the original rule: (b-a) vs (a-b)).
    * yes/no gold: follows the project's ``greater`` convention (see B1 construction):
      the expression is ``a - b``, positive means "yes".
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return False
    text = str(gold).strip().lower()
    if text in ("yes", "no"):
        return (value > 0) == (text == "yes")
    try:
        target = float(gold)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(target):
        return False
    for scale in (1.0, 100.0):
        candidate = target * scale
        tolerance = 0.5 * 10 ** (-GOLD_DECIMALS) * scale + OBSERVATION_REL_SLACK * abs(candidate) + 1e-12
        if abs(value - candidate) <= tolerance or abs(-value - candidate) <= tolerance:
            return True
    return False


# --- failure taxonomy (mutually exclusive, exhaustive, heuristic; see docs/A1_EVALUATION_FRAMEWORK.md) ---
FAILURE_CATEGORIES = (
    "verified_correct",                     # strict-correct answer AND fully verified trajectory
    "correct_answer_unverified_trajectory",  # strict-correct answer, trajectory not verified (e.g. from memory)
    "tool_protocol_failure",                # malformed call, unknown tool, bad arguments or tool error
    "no_final_answer",                      # loop / turn limit without an answer
    "formatting_failure",                   # answer correct but FINAL ANSWER marker missing
    "never_called_calculate",               # answered wrongly without any calculate call
    "retrieval_failure",                    # not every gold operand appeared in the search observations
    "correct_calculation_wrong_final_answer",  # some calculate result equals gold, final answer wrong
    "incorrect_operands",                   # operands were retrieved but the calculate expressions miss gold operands
    "incorrect_formula",                    # right operands, but a different set of operations than the gold program
    "incorrect_calculation",                # right operands and operations, wrong structure/order/grouping
)
_GOLD_OP_SYMBOL = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**", "greater": "-"}
_BIN_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Pow: "**"}


def expression_operators(expression):
    """Set of binary operator symbols used in an arithmetic expression (None if unparseable)."""
    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
    except SyntaxError:
        return None
    return {_BIN_SYMBOL.get(type(node.op), "?") for node in ast.walk(tree) if isinstance(node, ast.BinOp)}


def expression_numbers(expression):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(expression))]


def gold_operators(program):
    """Operator symbols of the gold program, or None for programs with table aggregation ops."""
    try:
        steps = parse_program(program)
    except FinQAExecutionError:
        return None
    symbols = set()
    for operator, _, _ in steps:
        if operator not in _GOLD_OP_SYMBOL:
            return None
        symbols.add(_GOLD_OP_SYMBOL[operator])
    return symbols


def classify_failure(record, calls, status, correct_strict, correct_lenient, trajectory_ok, coverage, calc_hit):
    """One category per question, in strict priority order (so counts always sum to n)."""
    if correct_strict:
        return "verified_correct" if trajectory_ok else "correct_answer_unverified_trajectory"
    if status == "malformed_tool_call" or any(not c["success"] or c["error_type"] in ("unknown_tool", "bad_arguments")
                                              for c in calls):
        return "tool_protocol_failure"
    if status != "answered":
        return "no_final_answer"
    if correct_lenient:
        return "formatting_failure"
    calc_calls = [c for c in calls if c["name"] == "calculate"]
    if not calc_calls:
        return "never_called_calculate"
    if coverage is not None and coverage < 1.0:
        return "retrieval_failure"
    if calc_hit:
        return "correct_calculation_wrong_final_answer"
    used_numbers = [n for c in calc_calls for n in expression_numbers(c["arguments"].get("expression", ""))]
    operands = [abs(x) for x in program_operands(record.get("program"))]
    if operands and not all(number_in(op, used_numbers) for op in operands):
        return "incorrect_operands"
    used_ops = set()
    for c in calc_calls:
        ops = expression_operators(c["arguments"].get("expression", ""))
        if ops:
            used_ops |= ops
    expected_ops = gold_operators(record.get("program"))
    if expected_ops is None or used_ops != expected_ops:
        return "incorrect_formula"
    return "incorrect_calculation"


def score_episode(state, calc_matcher=calc_result_matches_gold):
    record = state["record"]
    gold = record["execution_answer"]
    calls = state["calls"]
    answer, strict = extract_final_answer(state["final_text"]) if state["final_text"] else (None, False)
    answered = state["status"] == "answered"
    correct_lenient = bool(answered and answers_match(answer, gold))
    correct_strict = bool(correct_lenient and strict)

    search_obs = [c["observation"] for c in calls if c["name"] == "search_report" and c["success"]]
    calc_values = [c["raw"].get("result") for c in calls if c["name"] == "calculate" and c["success"]]
    names = [c["name"] for c in calls]
    coverage = operand_coverage(record, search_obs) if search_obs else (0.0 if calls else None)
    calc_hit = any(calc_matcher(v, gold) for v in calc_values)

    trajectory_ok = False
    if answered:
        trajectory_ok = verify_trajectory(record, state["messages"][state.get("trajectory_start", 2):])["accepted"]

    # legacy taxonomy: kept unchanged so the original pilot scores remain exactly reproducible
    if correct_strict:
        category = "correct"
    elif state["status"] == "malformed_tool_call":
        category = "malformed_tool_call"
    elif state["status"] == "max_turns":
        category = "max_turns_no_answer"
    elif not calls:
        category = "no_tool_use"
    elif any(not c["success"] for c in calls):
        category = "tool_execution_error"
    elif correct_lenient:
        category = "answer_correct_but_format_marker_missing"
    elif coverage is not None and coverage < 1.0:
        category = "retrieval_miss"
    elif not calc_hit:
        category = "calculation_wrong"
    else:
        category = "final_answer_mismatch"

    return {
        "id": record["id"],
        "status": state["status"],
        "label_status": label_audit(record)["label_status"],
        "gold": gold,
        "predicted": answer,
        "strict_marker": strict,
        "correct_strict": correct_strict,
        "correct_lenient": correct_lenient,
        "n_calls": len(calls),
        "n_valid_calls": sum(c["valid"] for c in calls),
        "n_successful_calls": sum(c["success"] for c in calls),
        "used_search": "search_report" in names,
        "used_calculate": "calculate" in names,
        "search_first": bool(names) and names[0] == "search_report",
        "tool_selection_ok": "search_report" in names and "calculate" in names,
        "retrieval_operand_coverage": coverage,
        "calc_hit": bool(calc_hit),
        "trajectory_verified": trajectory_ok,
        "malformed_turns": state["malformed_turns"],
        "category": category,
        "failure_category": classify_failure(record, calls, state["status"], correct_strict, correct_lenient,
                                             trajectory_ok, coverage, calc_hit),
    }


def wilson_interval(successes, n, z=1.96):
    if n == 0:
        return (None, None)
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return (round(centre - half, 4), round(centre + half, 4))


def _rate(rows, key):
    return round(sum(bool(r[key]) for r in rows) / len(rows), 4) if rows else None


def aggregate(scores):
    """Accuracy and tool-use success are reported separately, never merged."""
    n = len(scores)
    clean = [s for s in scores if s["label_status"] == "clean"]
    total_calls = sum(s["n_calls"] for s in scores)
    coverages = [s["retrieval_operand_coverage"] for s in scores if s["retrieval_operand_coverage"] is not None]

    def accuracy(rows, key):
        k = sum(bool(r[key]) for r in rows)
        return {"correct": k, "n": len(rows), "accuracy": round(k / len(rows), 4) if rows else None,
                "wilson95": wilson_interval(k, len(rows))}

    return {
        "n_questions": n,
        "accuracy": {
            "all_dev_strict": accuracy(scores, "correct_strict"),
            "all_dev_lenient": accuracy(scores, "correct_lenient"),
            "label_clean_strict": accuracy(clean, "correct_strict"),
            "label_clean_lenient": accuracy(clean, "correct_lenient"),
        },
        "tool_use": {
            "any_tool_call_rate": round(sum(s["n_calls"] > 0 for s in scores) / n, 4) if n else None,
            "tool_selection_ok_rate": _rate(scores, "tool_selection_ok"),
            "search_first_rate": _rate(scores, "search_first"),
            "call_validity_rate": round(sum(s["n_valid_calls"] for s in scores) / total_calls, 4) if total_calls else None,
            "call_execution_success_rate": round(sum(s["n_successful_calls"] for s in scores) / total_calls, 4) if total_calls else None,
            "malformed_episode_rate": round(sum(s["status"] == "malformed_tool_call" for s in scores) / n, 4) if n else None,
            "mean_retrieval_operand_coverage": round(sum(coverages) / len(coverages), 4) if coverages else None,
            "calc_result_matches_gold_rate": _rate(scores, "calc_hit"),
            "fully_verified_trajectory_rate": _rate(scores, "trajectory_verified"),
            "strict_format_marker_rate": _rate(scores, "strict_marker"),
            "answered_rate": round(sum(s["status"] == "answered" for s in scores) / n, 4) if n else None,
            "mean_calls_per_question": round(total_calls / n, 3) if n else None,
        },
        "error_taxonomy": dict(collections.Counter(s["category"] for s in scores).most_common()),
        "failure_taxonomy": {c: sum(s.get("failure_category") == c for s in scores) for c in FAILURE_CATEGORIES},
    }


def state_from_trace(record, trace):
    """Rebuild a scoring state from a saved trace (offline re-scoring; no model, no generation).

    ``trace`` = {"messages": [...], "status": str} as written by ``evaluate_arm``. Tool calls are
    paired with the observation that followed them. ``valid`` / ``error_type`` are recovered from
    the observation text the harness itself produced.
    """
    messages = trace["messages"]
    start = 2 + int(trace.get("prefix_len", 0))   # few-shot demonstrations are not the model's own calls
    calls = []
    for index, message in enumerate(messages):
        if index < start:
            continue
        for call in (message.get("tool_calls") or []):
            function = call["function"]
            observation = _observation_after(messages, index, call)
            try:
                payload = json.loads(observation)
            except (TypeError, ValueError):
                payload = {}
            failed = "error" in payload
            error = str(payload.get("error", ""))
            if not failed:
                error_type = None
            elif error.startswith("Unknown tool"):
                error_type = "unknown_tool"
            elif error.startswith("Invalid arguments"):
                error_type = "bad_arguments"
            else:
                error_type = "execution_error"
            calls.append({
                "name": function["name"], "arguments": function["arguments"],
                "valid": error_type in (None, "execution_error"), "success": not failed,
                "error_type": error_type, "observation": observation,
                "raw": ({"success": True, "result": payload.get("result")} if not failed
                        else {"success": False, "error": error}),
            })
    final = messages[-1] if messages else {}
    answered = trace["status"] == "answered"
    return {
        "record": record, "messages": messages, "calls": calls, "status": trace["status"],
        "trajectory_start": start,
        "final_text": final.get("content") if answered else None,
        "malformed_turns": 1 if trace["status"] == "malformed_tool_call" else 0,
    }


def _observation_after(messages, index, call):
    """Observation (tool message content) answering ``call`` of assistant message ``index``."""
    siblings = messages[index]["tool_calls"]
    position = next(i for i, c in enumerate(siblings) if c is call)
    cursor = index + 1 + position
    return messages[cursor]["content"] if cursor < len(messages) and messages[cursor]["role"] == "tool" else ""


# --------------------------------------------------------------------------
# Hugging Face generation (Kaggle GPU only; imported lazily)
# --------------------------------------------------------------------------
def make_hf_generate_fn(model, tokenizer, max_new_tokens=320, batch_size=8):
    import torch  # lazy: never imported on the CPU-only laptop

    end_ids = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    end_ids = [i for i in end_ids if i is not None]
    tokenizer.padding_side = "left"
    model.eval()

    def generate(prompts):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results = [None] * len(prompts)
        for start in range(0, len(order), batch_size):
            batch_index = order[start:start + batch_size]
            encoded = tokenizer([prompts[i] for i in batch_index], return_tensors="pt",
                                padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                generated = model.generate(
                    **encoded, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                    eos_token_id=end_ids, pad_token_id=tokenizer.pad_token_id)
            new_tokens = generated[:, encoded["input_ids"].shape[1]:]
            for row, index in enumerate(batch_index):
                text = tokenizer.decode(new_tokens[row], skip_special_tokens=False)
                for marker in ("<|im_end|>", "<|endoftext|>"):
                    text = text.split(marker, 1)[0]
                results[index] = text
        return results

    return generate
