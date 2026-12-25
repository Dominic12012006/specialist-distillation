#!/usr/bin/env python3
"""Independently verify the B1 datasets (read-only).

    python3 -I scripts/verify_b1_datasets.py <repo_root> <work_dir> <out_json>

Never opens the sealed test split. Uses FinQA train/dev records and the recorded clean-pool ids.
"""
import json
import os
import sys

REPO, WORK, OUT = sys.argv[1:4]
sys.path.insert(0, REPO)

from a1.b1_verify import verify_b1_dataset  # noqa: E402
from a1.finqa_data import read_jsonl  # noqa: E402

P = lambda *a: os.path.join(WORK, *a)  # noqa: E731
train = {r["id"]: r for r in read_jsonl(P("processed", "train.jsonl"))}
dev_ids = {r["id"] for r in read_jsonl(P("processed", "dev.jsonl"))}
pool = json.load(open(P("audit", "train_pool_ids.json")))
full = read_jsonl(P("data", "b1_full.jsonl"))
sized = read_jsonl(P("data", "b1_size_matched.jsonl"))
a1 = read_jsonl(P("data", "a1_train.jsonl")) + read_jsonl(P("data", "a1_val.jsonl"))
a1_questions = {e["finqa_id"] for e in a1 if e.get("finqa_id")}

report = {
    "b1_full": verify_b1_dataset(full, train, dev_ids, pool, size_matched=sized, expected_counts=2699),
    "b1_size_matched": verify_b1_dataset(sized, train, dev_ids, pool, expected_counts=109),
    "a1_vs_b1": {"a1_tool_questions": len({e["finqa_id"] for e in a1 if e["layer"] == "tool_trajectory"}),
                 "size_matched_questions_also_in_a1_tool_layer": len({e["finqa_id"] for e in sized} & a1_questions),
                 "b1_full_questions_also_in_a1_tool_layer": len({e["finqa_id"] for e in full} & a1_questions),
                 "a1_ids_in_dev": sum(e.get("finqa_id") in dev_ids for e in a1),
                 "b1_ids_in_dev": sum(e["finqa_id"] in dev_ids for e in full)},
    "design_notes": {
        "b1_contains_language_core": False,
        "b1_assistant_reasoning_text": "empty before FINAL ANSWER (human programs carry no rationale)",
        "size_matching_rule": "first N examples of the full file in deterministic seeded order, N = number of A1 verified tool trajectories",
    },
}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(report, handle, indent=2)
print(json.dumps(report, indent=1))
