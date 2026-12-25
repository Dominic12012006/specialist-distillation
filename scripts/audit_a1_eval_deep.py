#!/usr/bin/env python3
"""Deeper read-only evaluation audit: metric-recompute diff, calc_hit defect check, retrieval parity.

    python3 -I scripts/audit_a1_eval_deep.py <repo_root> <a1_work_dir> <results_json>

Does not modify originals. Supplementary (post-hoc) recomputations are labelled as such.
"""
import collections
import json
import os
import sys

REPO, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO)

from a1.eval_harness import aggregate  # noqa: E402
from a1.finqa_data import operand_coverage, read_jsonl  # noqa: E402

P = lambda *a: os.path.join(WORK, *a)  # noqa: E731
dev = {r["id"]: r for r in read_jsonl(P("processed", "dev.jsonl"))}
res = {}

# 1. metric recompute, normalised through JSON (tuples vs lists)
for arm in ("A0", "A1"):
    scores = read_jsonl(P("eval", arm + "_scores.jsonl"))
    stored = json.load(open(P("eval", arm + "_metrics.json")))
    rec = json.loads(json.dumps(aggregate(scores)))
    res[arm + "_metrics_recompute_diffs"] = [k for k in ("n_questions", "accuracy", "tool_use", "error_taxonomy") if rec[k] != stored[k]]

# 2. calc_hit defect check: original rule vs tolerance-based rule on the same traces
def gold_ok_tol(value, gold):
    if str(gold).lower() in ("yes", "no"):
        return True
    g = float(gold)
    return any(abs(value - c) <= 1e-3 * abs(c) + 1e-6 or abs(-value - c) <= 1e-3 * abs(c) + 1e-6 for c in (g, 100 * g))

def calc_values(trace):
    out = []
    msgs = trace["messages"]
    for i, m in enumerate(msgs):
        for c in (m.get("tool_calls") or []):
            if c["function"]["name"] == "calculate":
                obs = msgs[i + 1]["content"] if i + 1 < len(msgs) else "{}"
                try:
                    v = json.loads(obs).get("result")
                except Exception:  # noqa: BLE001
                    v = None
                if isinstance(v, (int, float)):
                    out.append(v)
    return out

defect = {}
for arm in ("A0", "A1"):
    scores = {s["id"]: s for s in read_jsonl(P("eval", arm + "_scores.jsonl"))}
    traces = {t["id"]: t for t in read_jsonl(P("eval", arm + "_traces.jsonl"))}
    orig = tol = both = 0
    flips = []
    cats = collections.Counter()
    for rid, s in scores.items():
        vals = calc_values(traces[rid])
        t_hit = any(gold_ok_tol(v, dev[rid]["execution_answer"]) for v in vals)
        orig += s["calc_hit"]
        tol += t_hit
        if t_hit and not s["calc_hit"]:
            flips.append(rid)
        # post-hoc re-categorisation with the tolerant calc check
        if s["category"] == "correct":
            cats["correct"] += 1
        elif s["category"] == "calculation_wrong" and t_hit:
            cats["calculation_ok_but_final_answer_wrong_or_missing (was calculation_wrong)"] += 1
        else:
            cats[s["category"]] += 1
    defect[arm] = {"calc_hit_original": orig, "calc_hit_tolerant_posthoc": tol, "n": len(scores),
                   "questions_flipped_by_tolerance": len(flips), "posthoc_error_taxonomy": dict(cats)}
res["calc_hit_defect_check"] = defect

# 3. retrieval parity between arms
q = {}
for arm in ("A0", "A1"):
    traces = {t["id"]: t for t in read_jsonl(P("eval", arm + "_traces.jsonl"))}
    cov, first = {}, {}
    for rid, t in traces.items():
        obs = [m["content"] for m in t["messages"] if m["role"] == "tool" and m.get("name") == "search_report"]
        qs = [c["function"]["arguments"].get("query") for m in t["messages"] for c in (m.get("tool_calls") or [])
              if c["function"]["name"] == "search_report"]
        cov[rid] = operand_coverage(dev[rid], obs[:1]) if obs else None
        first[rid] = qs[0] if qs else None
    q[arm] = {"cov": cov, "first": first}
res["retrieval_parity"] = {
    "identical_first_query_count": sum(q["A0"]["first"][r] == q["A1"]["first"][r] for r in q["A0"]["first"]),
    "identical_first_search_coverage_count": sum(q["A0"]["cov"][r] == q["A1"]["cov"][r] for r in q["A0"]["cov"]),
    "n": len(q["A0"]["cov"]),
    "A0_first_query_equals_question": sum(q["A0"]["first"][r] == dev[r]["question"] for r in dev if r in q["A0"]["first"]),
    "A1_first_query_equals_question": sum(q["A1"]["first"][r] == dev[r]["question"] for r in dev if r in q["A1"]["first"]),
    "A0_mean_first_query_words": round(sum(len((v or "").split()) for v in q["A0"]["first"].values()) / 24, 1),
    "A1_mean_first_query_words": round(sum(len((v or "").split()) for v in q["A1"]["first"].values()) / 24, 1),
    "A1_questions_with_more_than_one_search": sum(
        sum(1 for m in t["messages"] for c in (m.get("tool_calls") or []) if c["function"]["name"] == "search_report") > 1
        for t in (json.loads(l) for l in open(P("eval", "A1_traces.jsonl"), encoding="utf-8"))),
}

# 4. final-answer behaviour of A1 on max-turn failures and wrong answers (aggregate)
a1_scores = read_jsonl(P("eval", "A1_scores.jsonl"))
res["a1_wrong_but_answered"] = sum(1 for s in a1_scores if s["status"] == "answered" and not s["correct_strict"])
res["a1_loop_cases_calls"] = [s["n_calls"] for s in a1_scores if s["status"] == "max_turns"]

# 5. train/dev question overlap with dev subset (leak through teacher questions)
dev_subset = json.load(open(P("eval", "dev_subset_ids.json")))["ids"]
teacher_ids = [json.loads(l)["id"] for l in open(P("teacher", "accepted.jsonl"), encoding="utf-8")]
res["dev_subset_ids_in_teacher_ids"] = len(set(dev_subset) & set(teacher_ids))
res["dev_subset_filenames_in_teacher_filenames"] = len(
    {dev[i]["filename"] for i in dev_subset} & {i.rsplit("-", 1)[0] for i in teacher_ids})

with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(res, handle, indent=2, default=str)
print(json.dumps(res, indent=1, default=str))
