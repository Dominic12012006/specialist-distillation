"""Evaluation harness: any model -> same tool loop -> same scoring.

A0 (untrained base) and A1 (base + adapter) are evaluated through exactly this
code: same system prompt, tool schemas, real tool execution, greedy decoding,
turn limit and scoring. ``generate_fn`` is the only model-specific part.
"""

import collections
import math

from a1.finqa_data import label_audit, operand_coverage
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

MAX_CALLS_PER_TURN = 4


def render_prompt_factory(tokenizer):
    def render(messages):
        return tokenizer.apply_chat_template(
            messages, tools=TOOL_SCHEMAS, tokenize=False, add_generation_prompt=True)
    return render


def run_episodes(records, generate_fn, render_prompt, max_turns=6, progress=None):
    """Run the multi-turn tool loop for every record in lock-step batches.

    ``generate_fn(list[str]) -> list[str]`` returns one completion per prompt
    (text up to the end-of-turn token). Returns one state dict per record.
    """
    states = [{
        "record": record,
        "session": ToolSession(record),
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": record["question"]}],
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


def score_episode(state):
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
    calc_hit = any(
        isinstance(v, (int, float)) and (answers_match(str(v), gold) or answers_match(str(-v), gold)
                                         or (str(gold).lower() in ("yes", "no")))
        for v in calc_values)

    trajectory_ok = False
    if answered:
        trajectory_ok = verify_trajectory(record, state["messages"][2:])["accepted"]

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
    }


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
