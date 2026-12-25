#!/usr/bin/env python3
"""Aggregate-only analysis: why do Fino1 'Response' answers fail the final-answer check?

    python3 scripts/diagnose_fino1_response_format.py <repo_root> <finqa_processed_dir> <fino1_parquet> <out_json>

Question answered: among rows aligned to a clean FinQA train record whose Ground-True Answer agrees with the
executed program, is the program's answer absent from the Response (a real contradiction) or present but not
the LAST number (an extraction/format issue)? Output: counts and distributions only, no text.
"""
import collections
import json
import os
import re
import sys

REPO, FINQA_DIR, PARQUET, OUT = sys.argv[1:5]
sys.path.insert(0, REPO)
import pandas as pd  # noqa: E402

from a1.fino1_audit import AlignmentIndex  # noqa: E402
from a1.finqa_data import extract_numbers, label_audit, read_jsonl  # noqa: E402
from a1.protocol import answers_match, extract_final_answer, labels_consistent  # noqa: E402

records = read_jsonl(os.path.join(FINQA_DIR, "train.jsonl")) + read_jsonl(os.path.join(FINQA_DIR, "dev.jsonl"))
by_id = {r["id"]: r for r in records}
index = AlignmentIndex(records)
rows = pd.read_parquet(PARQUET).to_dict("records")

CUES = {"answer is": r"answer\s+is", "therefore": r"\btherefore\b", "final answer": r"final answer",
        "so,": r"\bso,", "bold": r"\*\*", "boxed": r"boxed", "equals/=": r"="}
counts = collections.Counter()
pos_from_end = collections.Counter()
lens = []
for row in rows:
    q = row["Open-ended Verifiable Question"]
    a = index.align(q)
    if a["status"] != "matched" or a["split"] != "train":
        continue
    rec = by_id[a["id"]]
    if label_audit(rec)["label_status"] != "clean":
        continue
    exe = rec["execution_answer"]
    gta = str(row["Ground-True Answer"])
    if not (answers_match(gta, exe) or labels_consistent(gta, exe)[0] is True):
        counts["ground_truth_disagrees_with_program"] += 1
        continue
    counts["eligible"] += 1
    resp = str(row["Response"])
    lens.append(len(resp))
    last, _ = extract_final_answer(resp)
    if answers_match(last, exe):
        counts["last_number_matches (accepted by current rule)"] += 1
        continue
    nums = extract_numbers(resp)
    hits = [i for i, n in enumerate(reversed(nums)) if answers_match(str(n), exe)]
    if hits:
        counts["program_answer_present_but_not_last_number"] += 1
        pos_from_end[min(hits[0], 5)] += 1  # 0 = last
        tail = resp[-200:].lower()
        for name, pat in CUES.items():
            if re.search(pat, tail):
                counts[f"  (of these) tail contains cue: {name}"] += 1
    elif answers_match(gta, exe) and gta.strip().lower() in resp.lower():
        counts["ground_truth_string_in_response_but_no_numeric_match"] += 1
    else:
        counts["program_answer_absent_from_response (real contradiction or different units)"] += 1

lens.sort()
out = {"scope": "aggregate only; FinQA train+dev reference; sealed test not read", "counts": dict(counts),
       "position_from_end_of_first_matching_number (0=last, 5=5 or more from end)": dict(sorted(pos_from_end.items())),
       "response_length_chars_p50_p95": [lens[len(lens) // 2], lens[int(.95 * len(lens))]] if lens else None}
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2)
print(json.dumps(out, indent=1))
