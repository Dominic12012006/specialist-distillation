"""Independent verification of the B1 (human gold-program) datasets.

B1 is the human-supervised baseline: FinQA expert programs converted to ``calculate()`` trajectories.
It must be a legitimate baseline, so every example is re-checked from scratch against the FinQA records:

* label cleanliness (program executes to ``exe_ans`` and the human answer agrees),
* the trajectory is re-executed with the real tools and passes the SAME verifier used for A1,
* the ``calculate`` expression is exactly the one derived from the gold program, and it evaluates to the gold,
* the search query is the question verbatim (no hidden supervision channel),
* the final answer text equals the human answer string,
* no teacher text: assistant turns before the final answer are empty,
* the question belongs to the clean, unflagged train pool, never dev or test,
* the size-matched file is a prefix of the full file in the same deterministic order.
"""

import collections

from a1.finqa_data import label_audit, program_to_expression
from a1.verify_traj import verify_trajectory
from domain.finqa.tools.calculate import calculate


def verify_b1_example(example, record):
    """Return a list of problems (empty = the example is a valid B1 trajectory)."""
    problems = []
    if example.get("arm") != "B1" or example.get("layer") != "tool_trajectory":
        problems.append("wrong_arm_or_layer")
    if example["verification"].get("status") != "human_gold_program":
        problems.append("wrong_verification_status")
    if label_audit(record)["label_status"] != "clean":
        problems.append("source_label_not_clean")
    trajectory = example["messages"][2:]
    verdict = verify_trajectory(record, trajectory)
    if not verdict["accepted"]:
        problems.append("verifier:" + ",".join(verdict["reasons"]))
    calls = [c["function"] for m in trajectory for c in (m.get("tool_calls") or [])]
    if [c["name"] for c in calls] != ["search_report", "calculate"]:
        problems.append("unexpected_tool_sequence")
        return problems
    if calls[0]["arguments"].get("query") != record["question"]:
        problems.append("search_query_is_not_the_question")
    try:
        expected_expression, yes_no = program_to_expression(record["program"], record["report"]["table"])
    except Exception:  # noqa: BLE001
        problems.append("program_not_convertible")
        return problems
    if calls[1]["arguments"].get("expression") != expected_expression:
        problems.append("expression_differs_from_gold_program")
    result = calculate(expected_expression)
    if not result["success"]:
        problems.append("gold_expression_does_not_execute")
    elif yes_no:
        if ("yes" if result["result"] > 0 else "no") != str(record["execution_answer"]).lower():
            problems.append("gold_expression_disagrees_with_exe_ans")
    elif abs(round(result["result"], 5) - float(record["execution_answer"])) > 1e-4:
        problems.append("gold_expression_disagrees_with_exe_ans")
    final = trajectory[-1]
    if final["content"].strip() != f"FINAL ANSWER: {str(record['gold_answer']).strip()}":
        problems.append("final_answer_text_is_not_the_human_answer")
    if any((m.get("content") or "").strip() for m in trajectory[:-1] if m["role"] == "assistant"):
        problems.append("unexpected_assistant_text_before_final_answer")
    return problems


def verify_b1_dataset(examples, train_by_id, dev_ids, pool_ids, size_matched=None, expected_counts=None):
    """Verify a whole B1 file. Returns a report dict; ``report["ok"]`` is True only if nothing failed."""
    pool = set(pool_ids)
    reasons = collections.Counter()
    failing = []
    for example in examples:
        record = train_by_id.get(example.get("finqa_id"))
        if record is None:
            reasons["source_record_not_in_train"] += 1
            failing.append(example["id"])
            continue
        problems = verify_b1_example(example, record)
        if example["finqa_id"] in dev_ids:
            problems.append("sourced_from_dev")
        if example["finqa_id"] not in pool:
            problems.append("outside_clean_unflagged_pool")
        for problem in problems:
            reasons[problem.split(":")[0]] += 1
        if problems:
            failing.append(example["id"])
    ids = [e["id"] for e in examples]
    report = {
        "records": len(examples), "unique_ids": len(ids) == len(set(ids)), "failing_examples": len(failing),
        "problem_counts": dict(reasons), "failing_ids_sample": failing[:5],
        "unique_questions": len({e["finqa_id"] for e in examples}),
    }
    if size_matched is not None:
        report["size_matched_records"] = len(size_matched)
        report["size_matched_is_prefix_of_full"] = [e["id"] for e in size_matched] == ids[:len(size_matched)]
    if expected_counts is not None:
        report["expected_count_ok"] = len(examples) == expected_counts
    report["ok"] = (not failing and report["unique_ids"] and report.get("size_matched_is_prefix_of_full", True)
                    and report.get("expected_count_ok", True))
    return report
