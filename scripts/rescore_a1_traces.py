#!/usr/bin/env python3
"""Offline re-scoring of the saved A0/A1 evaluation traces with the corrected calc metric.

    python3 -I scripts/rescore_a1_traces.py <repo_root> <a1_work_dir> <out_dir>

* No model, no generation, no API: it reads the saved traces (model outputs are untouched).
* Step 1 proves the reconstruction is faithful: re-scoring with the ORIGINAL (legacy) rule must reproduce
  every stored per-question score field exactly. If it does not, the script aborts.
* Step 2 re-scores with the corrected rule (`a1.eval_harness.calc_result_matches_gold`).
* Originals are never modified; ``out_dir`` must be outside the work directory. Never opens ``sealed/``.
"""
import hashlib
import json
import os
import sys

REPO, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO)

from a1.eval_harness import aggregate, score_episode, state_from_trace  # noqa: E402
from a1.finqa_data import read_jsonl  # noqa: E402
from a1.pipeline import paired_comparison, write_json, write_metrics_table  # noqa: E402
from a1.protocol import answers_match  # noqa: E402
from domain.finqa.data.prepare_dataset import write_jsonl  # noqa: E402
from pathlib import Path  # noqa: E402

if os.path.realpath(OUT).startswith(os.path.realpath(WORK) + os.sep):
    raise SystemExit("refusing to write inside the original work directory")
os.makedirs(OUT, exist_ok=True)


def sha(path):
    d = hashlib.sha256()
    with open(path, "rb") as h:
        for c in iter(lambda: h.read(1 << 20), b""):
            d.update(c)
    return d.hexdigest()


def legacy_calc_hit(value, gold):
    """The original rule used in the Kaggle run (kept only to prove reconstruction fidelity)."""
    return isinstance(value, (int, float)) and (
        answers_match(str(value), gold) or answers_match(str(-value), gold) or str(gold).lower() in ("yes", "no"))


dev = {r["id"]: r for r in read_jsonl(os.path.join(WORK, "processed", "dev.jsonl"))}
report = {"arms": {}, "reconstruction_fidelity": {}, "changed_questions": {}, "metric_diffs": {}}
corrected_metrics = {}
corrected_scores = {}
for arm in ("A0", "A1"):
    ev = lambda name: os.path.join(WORK, "eval", f"{arm}_{name}")  # noqa: E731
    traces = {t["id"]: t for t in read_jsonl(ev("traces.jsonl"))}
    stored_scores = read_jsonl(ev("scores.jsonl"))
    stored_metrics = json.load(open(ev("metrics.json"), encoding="utf-8"))
    states = [state_from_trace(dev[s["id"]], traces[s["id"]]) for s in stored_scores]

    # 1. fidelity: legacy rule on reconstructed states must equal the stored scores exactly
    legacy = [score_episode(st, calc_matcher=legacy_calc_hit) for st in states]
    # compare only the fields that exist in the ORIGINAL stored scores (the harness has since gained new fields,
    # e.g. failure_category; those cannot be part of the fidelity proof)
    bad = [(b["id"], [k for k in b if a.get(k) != b[k]]) for a, b in zip(legacy, stored_scores) if any(a.get(k) != b[k] for k in b)]
    legacy_agg = json.loads(json.dumps(aggregate(legacy)))  # (aggregate also yields failure_taxonomy; only original keys are compared)
    metrics_match = all(legacy_agg[k] == stored_metrics[k] for k in ("n_questions", "accuracy", "tool_use", "error_taxonomy"))
    report["reconstruction_fidelity"][arm] = {"questions": len(states), "score_dicts_identical": len(bad) == 0,
                                              "mismatching": bad[:5], "aggregate_metrics_identical": metrics_match}
    if bad or not metrics_match:
        raise SystemExit(f"reconstruction for {arm} does not reproduce the stored scores: {bad[:3]}")

    # 2. corrected scoring
    new = [score_episode(st) for st in states]
    new_agg = json.loads(json.dumps(aggregate(new)))
    new_agg.update(arm=arm, subset_digest=stored_metrics.get("subset_digest"),
                   corrected_from={"original_metrics_file": f"eval/{arm}_metrics.json", "original_metrics_sha256": sha(ev("metrics.json")),
                                   "traces_sha256": sha(ev("traces.jsonl")), "scores_sha256": sha(ev("scores.jsonl")),
                                   "change": "calc_result_matches_gold (docs/A1_METRIC_CORRECTION.md); model outputs unchanged"})
    corrected_metrics[arm], corrected_scores[arm] = new_agg, new
    write_jsonl(Path(OUT) / f"{arm}_scores_corrected.jsonl", new)
    write_json(Path(OUT) / f"{arm}_metrics_corrected.json", new_agg)

    # 3. diffs
    diffs = {}
    for group in ("accuracy", "tool_use"):
        for key, value in new_agg[group].items():
            if value != stored_metrics[group][key]:
                diffs[f"{group}.{key}"] = {"original": stored_metrics[group][key], "corrected": value}
    if new_agg["error_taxonomy"] != stored_metrics["error_taxonomy"]:
        diffs["error_taxonomy"] = {"original": stored_metrics["error_taxonomy"], "corrected": new_agg["error_taxonomy"]}
    report["metric_diffs"][arm] = diffs
    report.setdefault("failure_taxonomy_new", {})[arm] = new_agg["failure_taxonomy"]
    report["changed_questions"][arm] = [
        {"id": a["id"], "calc_hit": [a["calc_hit"], b["calc_hit"]], "category": [a["category"], b["category"]]}
        for a, b in zip(stored_scores, new) if (a["calc_hit"], a["category"]) != (b["calc_hit"], b["category"])]
    fields_other_than = [k for a, b in zip(stored_scores, new) for k in a if k not in ("calc_hit", "category") and a[k] != b.get(k)]
    report["arms"][arm] = {"per_question_fields_changed_other_than_calc_hit_and_category": len(fields_other_than),
                           "n_calc_hit_original": sum(s["calc_hit"] for s in stored_scores),
                           "n_calc_hit_corrected": sum(s["calc_hit"] for s in new)}

paired = [paired_comparison(corrected_scores["A0"], corrected_scores["A1"], k)
          for k in ("correct_strict", "trajectory_verified", "calc_hit")]
original_paired = json.load(open(os.path.join(WORK, "eval", "paired_comparison.json"), encoding="utf-8"))
report["paired_original_metrics_unchanged"] = paired[:2] == original_paired
write_json(Path(OUT) / "paired_comparison_corrected.json", paired)
write_metrics_table(corrected_metrics, str(Path(OUT) / "metrics_dev_corrected.csv"))
write_json(Path(OUT) / "correction_diff.json", report)
print(json.dumps(report, indent=1))
