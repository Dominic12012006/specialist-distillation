#!/usr/bin/env python3
"""Run the (repaired) Fino1 audit on the real rows and save AGGREGATE counts only.

    python3 scripts/audit_fino1_local.py <repo_root> <finqa_processed_dir> <fino1_parquet> <out_json>

Reads FinQA train + dev only (never the sealed test). Fino1 text is used in memory to evaluate the
audit rules; the output contains only counts and distributions (no questions, contexts, CoT or answers).
Rows that overlap the (unread) test split therefore appear as 'no_question_match' here; the Kaggle
notebook's AlignmentIndex includes label-stripped test records and rejects them explicitly.
"""
import collections
import json
import os
import sys

REPO, FINQA_DIR, PARQUET, OUT = sys.argv[1:5]
sys.path.insert(0, REPO)
import pandas as pd  # noqa: E402

from a1.fino1_audit import AlignmentIndex, audit_dataset  # noqa: E402
from a1.finqa_data import read_jsonl  # noqa: E402

records = read_jsonl(os.path.join(FINQA_DIR, "train.jsonl")) + read_jsonl(os.path.join(FINQA_DIR, "dev.jsonl"))
rows = pd.read_parquet(PARQUET).to_dict("records")
accepted, ledger, summary = audit_dataset(rows, records, min_operand_coverage=0.75, max_cot_chars=6000)

index = AlignmentIndex(records)
splits = collections.Counter()
jaccards = []
for row in rows:
    a = index.align(row["Open-ended Verifiable Question"])
    splits[a.get("split") or a["status"]] += 1
    if "jaccard" in a:
        jaccards.append(a["jaccard"])
jaccards.sort()
coverages = sorted(e["operand_coverage"] for e in ledger if e.get("operand_coverage") is not None)
out = {
    "scope": "FinQA train+dev only; sealed test NOT read; aggregate counts only",
    "rows_inspected": summary["rows_inspected"],
    "accepted": summary["accepted"],
    "outcomes": summary["outcomes"],
    "alignment_by_split_or_status": dict(splits),
    "alignment_jaccard_p05_p50_min": [jaccards[int(.05 * len(jaccards))], jaccards[len(jaccards) // 2], jaccards[0]] if jaccards else None,
    "operand_coverage_of_audited_rows_p05_p50": [coverages[int(.05 * len(coverages))], coverages[len(coverages) // 2]] if coverages else None,
    "distinct_finqa_records_accepted": len({e["matched_id"] for e in accepted}),
}
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2)
print(json.dumps(out, indent=1))
