"""Independent audit of the gated Fino1 FinQA reasoning-path dataset.

Nothing in Fino1 is trusted. A row is accepted only if ALL of the following
hold, each checked without any language model:

  1. schema: the four expected fields exist and are non-empty strings;
  2. provenance: the prompt aligns to exactly ONE official FinQA record by
     question text AND numeric content of the report (question overlap alone
     is never accepted, because FinQA repeats generic questions);
  3. split: that record is in the official TRAIN split (dev and test matches
     are rejected: dev is reserved for model selection, test is sealed);
  4. FinQA's own labels are clean (program executes to exe_ans and agrees with
     the human answer string);
  5. Fino1's ground-truth answer and the final answer in Response/Complex_CoT
     both match the program-executed value;
  6. the CoT cites the gold program's operands (reasoning consistency);
  7. no duplicate of an already accepted FinQA record.
"""

import collections
import re

from a1.finqa_data import (
    extract_numbers,
    label_audit,
    norm_text,
    operand_coverage,
)
from a1.protocol import answers_match, extract_final_answer, labels_consistent

FIELDS = {
    "question": "Open-ended Verifiable Question",
    "answer": "Ground-True Answer",
    "cot": "Complex_CoT",
    "response": "Response",
}
QUESTION_MARKER_RE = re.compile(r"question\s*:", re.IGNORECASE)


ANSWER_TAIL_RE = re.compile(r"\s*\banswer\s*:.*$", re.IGNORECASE | re.DOTALL)


def split_prompt(prompt):
    """Split a Fino1 prompt into (context, question|None) at the last 'Question:' marker.

    Real Fino1 prompts end with ``Question: <question>\nAnswer:``; the diagnostic on the actual dataset
    (audit_results/fino1/fino1_diagnostic.json) showed that EVERY prompt has exactly one 'Question:' marker
    followed by a multi-line tail, so the question must be cut at the trailing 'Answer:' text. The
    pilot's rule kept that tail and therefore matched 0 of 5,499 rows. This change repairs the parsing
    only: alignment still requires an exact question match AND report-number agreement.
    """
    markers = list(QUESTION_MARKER_RE.finditer(prompt))
    if not markers:
        return prompt, None
    last = markers[-1]
    tail = ANSWER_TAIL_RE.sub("", prompt[last.end():]).strip()
    return prompt[: last.start()], tail


def _number_keys(text):
    return {f"{abs(v):.6g}" for v in extract_numbers(text)}


class AlignmentIndex:
    """Index of FinQA records across ALL splits used to locate a Fino1 row's source."""

    def __init__(self, records):
        self.records = records
        self.by_question = collections.defaultdict(list)
        self.numbers = []
        self.question_norms = []
        for position, record in enumerate(records):
            qn = norm_text(record["question"])
            self.question_norms.append(qn)
            self.by_question[qn].append(position)
            rows = " ".join(" ".join(map(str, r)) for r in record["report"].get("table", []) if isinstance(r, list))
            text = " ".join([*record["report"].get("pre_text", []), rows, *record["report"].get("post_text", [])])
            self.numbers.append(_number_keys(text))
        self._distinct_questions = [q for q in self.by_question if len(q) >= 20]

    def align(self, prompt, min_jaccard=0.85, margin=0.02, min_prompt_numbers=8):
        context, question = split_prompt(prompt)
        prompt_numbers = _number_keys(context)
        if len(prompt_numbers) < min_prompt_numbers:
            return {"status": "no_context_in_prompt"}

        if question:
            candidates = list(self.by_question.get(norm_text(question), []))
        else:
            normalized_prompt = norm_text(prompt)
            candidates = [p for q in self._distinct_questions if q in normalized_prompt
                          for p in self.by_question[q]]
        if not candidates:
            return {"status": "no_question_match"}

        scored = []
        for position in candidates:
            record_numbers = self.numbers[position]
            union = record_numbers | prompt_numbers
            scored.append((len(record_numbers & prompt_numbers) / len(union) if union else 0.0, position))
        scored.sort(reverse=True)
        best_score, best_position = scored[0]
        if best_score < min_jaccard:
            return {"status": "context_mismatch", "best_jaccard": round(best_score, 3)}
        if len(scored) > 1 and scored[1][0] >= best_score - margin:
            return {"status": "ambiguous", "best_jaccard": round(best_score, 3)}
        record = self.records[best_position]
        return {"status": "matched", "id": record["id"], "split": record["split"],
                "jaccard": round(best_score, 3)}


def audit_row(row, index, record_by_id, min_operand_coverage=0.75, max_cot_chars=6000):
    """Return dict(accepted, reason, matched_id, ...) for one Fino1 row."""
    out = {"accepted": False, "reason": None, "matched_id": None, "split": None}

    values = {}
    for key, field in FIELDS.items():
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            out["reason"] = f"schema:missing_{key}"
            return out
        values[key] = value.strip()

    alignment = index.align(values["question"])
    if alignment["status"] != "matched":
        out["reason"] = f"alignment:{alignment['status']}"
        return out
    out["matched_id"], out["split"] = alignment["id"], alignment["split"]
    if alignment["split"] != "train":
        out["reason"] = f"split:{alignment['split']}_overlap"
        return out

    record = record_by_id[alignment["id"]]
    labels = label_audit(record)
    if labels["label_status"] != "clean":
        out["reason"] = f"finqa_label_{labels['label_status']}"
        return out
    exe = record["execution_answer"]

    answer_ok = answers_match(values["answer"], exe) or labels_consistent(values["answer"], exe)[0] is True
    if not answer_ok:
        out["reason"] = "fino1_ground_truth_conflicts_with_program"
        return out

    response_answer, _ = extract_final_answer(values["response"])
    if not answers_match(response_answer, exe):
        out["reason"] = "fino1_response_answer_conflicts_with_program"
        return out

    if len(values["cot"]) > max_cot_chars:
        out["reason"] = "cot_too_long"
        return out
    cot_answer, _ = extract_final_answer(values["cot"][-400:])
    if not answers_match(cot_answer, exe):
        out["reason"] = "fino1_cot_conclusion_conflicts_with_program"
        return out
    coverage = operand_coverage(record, [values["cot"]])
    out["operand_coverage"] = coverage
    if coverage is not None and coverage < min_operand_coverage:
        out["reason"] = "cot_does_not_cite_program_operands"
        return out

    out["accepted"] = True
    out["reason"] = "accepted"
    out["fino1"] = values
    return out


def audit_dataset(rows, records, **kwargs):
    """Audit all rows. ``records`` = FinQA records from ALL splits.

    Test records are used only to detect overlap (match -> reject); nothing
    from them is emitted. Returns (accepted_rows, ledger, summary).
    """
    index = AlignmentIndex(records)
    record_by_id = {r["id"]: r for r in records}
    accepted, ledger, seen = [], [], set()
    counts = collections.Counter()
    for position, row in enumerate(rows):
        verdict = audit_row(row, index, record_by_id, **kwargs)
        if verdict["accepted"] and verdict["matched_id"] in seen:
            verdict["accepted"], verdict["reason"] = False, "duplicate_of_accepted_record"
        if verdict["accepted"]:
            seen.add(verdict["matched_id"])
            accepted.append(verdict)
        entry = {k: verdict.get(k) for k in ("matched_id", "split", "reason", "operand_coverage")}
        entry.update(row_index=position, accepted=verdict["accepted"])
        ledger.append(entry)
        counts[verdict["reason"]] += 1
    summary = {"rows_inspected": len(rows), "accepted": len(accepted),
               "outcomes": dict(counts.most_common())}
    return accepted, ledger, summary
