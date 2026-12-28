#!/usr/bin/env python3
"""Audit the ablation run (X1-X5) and build the derived tables and figures. CPU only; no model, no API, no dataset.

    python3 scripts/build_ablation_report.py --raw       # re-audit the raw traces first (needs the uncommitted *.jsonl files)
    python3 scripts/build_ablation_report.py             # audit + tables from the committed files only
    python3 scripts/build_ablation_report.py --figures   # also the PNG figures (needs matplotlib)

Inputs (never modified): results/followup/ablations_results/ (Kaggle download), results/followup/, results/B2/.
Outputs: results/followup/ablations/. ABLATION_ANALYSIS.md there is written by hand from these files.

``--raw`` turns the traces into two committed files: raw_audit.json, and per_question_outcomes.csv with one number per question
and run (bit flags, no question text and no gold answers). Every statistic below is computed from that table, so it can be
repeated without the raw data. Per-question scores of A1 and B2 were not downloaded; only the ids of their unanswered questions
are known. Intervals of comparisons that involve their accuracy are therefore checked for plausibility, not recomputed.
"""
import argparse
import collections
import csv
import functools
import importlib.util
import json
import math
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from a1 import experiments as X  # noqa: E402
from a1 import stats as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_followup_report", ROOT / "scripts" / "build_followup_report.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)
R = F.R

RAW = ROOT / "results" / "followup" / "ablations_results"
OUT = ROOT / "results" / "followup" / "ablations"
SEEDS = ("42", "123", "456")
ABLATIONS = ("X1_no_domain", "X2_no_tools", "X3_selection_only", "X3_weighting_only", "X4_unverified", "X5_staged")
LOCAL = ("A0_zeroshot", "A0_fewshot", "B1_size_matched", "B1_full", *ABLATIONS, "L0", "L1", "L2")      # arms with per-question scores here
FAMILIES = ("x3_factorial", "ablations")
ANSWERED, CORRECT, VERIFIED, REPEATED, HAD_RESULT = 1, 2, 4, 8, 16
ACC, VER, ANS = F.ACC, F.VER, F.ANS

# (reference, treatment, outcome). Chosen AFTER the results were seen: exploratory, one Holm correction over all of them.
EXPLORATORY = [("A1", a, "answered") for a in ("X1_no_domain", "X3_selection_only", "X3_weighting_only", "X4_unverified", "X5_staged", "L0", "B2")] + [
    ("L0", "X5_staged", "correct"), ("L0", "X5_staged", "verified"), ("A0_zeroshot", "X2_no_tools", "correct")]
FLAG = {"answered": ANSWERED, "correct": CORRECT, "verified": VERIFIED}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


# ---------------------------------------------------------------- raw traces -> raw_audit.json + per_question_outcomes.csv
def run_label(path):
    return path.parent.name, path.name.replace("seed_", "")


def audit_run(folder, preset="dev883"):
    """Re-derive everything that needs no FinQA report from one run's traces and compare it with the saved scores."""
    from a1.eval_harness import aggregate, calc_result_matches_gold, state_from_trace
    from a1.protocol import answers_match, extract_final_answer
    from domain.finqa.tools.calculate import calculate
    from followup.analysis import diagnose_run, ending_pattern
    arm, seed = run_label(folder)
    scores, traces = read_jsonl(folder / "eval" / preset / "scores.jsonl"), read_jsonl(folder / "eval" / preset / "traces.jsonl")
    metrics = read_json(folder / "eval" / preset / "metrics.json")
    problems, codes, shapes, calculations = [], {}, collections.Counter(), 0
    behaviour = {k: [0, 0] for k in ("repeated", "not_repeated", "operands_found", "operands_missing")}        # [unanswered, all]
    if [s["id"] for s in scores] != [t["id"] for t in traces]:
        problems.append("scores and traces list different questions")
    if {k: metrics[k] for k in aggregate(scores)} != json.loads(json.dumps(aggregate(scores))):
        problems.append("metrics.json does not follow from scores.jsonl")
    for score, trace in zip(scores, traces):
        state = state_from_trace({"id": trace["id"]}, trace)
        answered = trace["status"] == "answered"
        answer, strict = extract_final_answer(state["final_text"]) if state["final_text"] else (None, False)
        correct = bool(answered and strict and answers_match(answer, score["gold"]))
        results = [c["raw"].get("result") for c in state["calls"] if c["name"] == "calculate" and c["success"]]
        hit = any(calc_result_matches_gold(v, score["gold"]) for v in results)
        if (score["status"], score["predicted"], score["correct_strict"], score["calc_hit"], score["n_calls"]) != (trace["status"], answer, correct, hit, len(state["calls"])):
            problems.append(f"{trace['id']}: score differs from its trace")
        for call in state["calls"]:
            if call["name"] == "calculate" and call["success"]:
                calculations += 1
                again, seen = calculate(call["arguments"].get("expression", "")), call["raw"]["result"]
                if not again["success"] or not math.isclose(float(again["result"]), float(seen), rel_tol=1e-8, abs_tol=1e-9):
                    problems.append(f"{trace['id']}: calculate() result is not reproduced")
        calls = [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in state["calls"]]
        repeated = len(set(calls)) < len(calls)
        codes[trace["id"]] = ANSWERED * answered + CORRECT * correct + VERIFIED * score["trajectory_verified"] + REPEATED * repeated + HAD_RESULT * hit
        keys = ["repeated" if repeated else "not_repeated"]
        if score["retrieval_operand_coverage"] is not None:
            keys.append("operands_found" if score["retrieval_operand_coverage"] == 1 else "operands_missing")
        for key in keys:
            behaviour[key][0] += not answered
            behaviour[key][1] += 1
        if not answered:
            shapes[ending_pattern(state)] += 1
    config = None
    if (folder / "config.json").exists():
        config = {"config": read_json(folder / "config.json"), "result": read_json(folder / "train_result.json"), "provenance": read_json(folder / "provenance.json"),
                  "stage": read_json(folder / "state" / "train.json"), "steps": sorted({r["step"] for r in read_jsonl(folder / "train_log.jsonl")})}
    prompts = X.config_hash([[t["id"], t["messages"][0]["content"], next(m["content"] for m in t["messages"][1 + 1 * (t.get("prefix_len") or 0):] if m["role"] == "user")] for t in traces])
    return {"arm": arm, "seed": seed, "problems": problems, "codes": codes, "behaviour": behaviour, "diagnosis": diagnose_run([{"id": s["id"]} for s in scores], scores, traces),
            "calculations": calculations, "training": config, "prompts": prompts, "eval_digest": metrics["eval_digest"], "metrics": metrics}


def audit_probes(folder):
    """SQuAD scores recomputed from the saved replies, plus how long the replies are."""
    from followup.probes import squad_scores
    arm, seed = run_label(folder)
    answers = {r["id"]: r["answers"] for r in read_jsonl(RAW / "work/probes/squad.jsonl")}
    rows, recorded = read_jsonl(folder / "probes/squad.jsonl"), read_json(folder / "probes/metrics.json")
    lines = [r["response"].strip().split("\n")[0] for r in rows]
    again = [squad_scores(line, answers[r["id"]]) for line, r in zip(lines, rows)]
    from followup.probes import normalize_squad
    contains = [any(f" {normalize_squad(a)} " in f" {normalize_squad(line)} " for a in answers[r["id"]]) for line, r in zip(lines, rows)]
    n = len(rows)
    ok = n == recorded["n_squad"] and all(abs(sum(s[k] for s in again) / n - recorded[f"squad_{k}"]) <= 5.1e-5 for k in ("em", "f1"))
    return {"arm": arm, "seed": seed, "ok": ok, "mean_words": round(statistics.mean(len(line.split()) for line in lines), 2), "contains_reference": round(sum(contains) / n, 4),
            "exact_match": recorded["squad_em"]}


def run_raw_audit(workers=4):
    import yaml
    result, cfg, data = read_json(RAW / "followup_results.json"), yaml.safe_load((ROOT / "configs/b2.yaml").read_text()), read_json(RAW / "work/data_report.json")["arms"]
    folders = sorted(p.parents[2] for p in RAW.glob("runs/*/*/eval/dev883/traces.jsonl"))
    probe_folders = sorted(p.parents[1] for p in RAW.glob("runs/*/*/probes/squad.jsonl"))
    with ProcessPoolExecutor(workers) as pool:
        runs, probes = list(pool.map(audit_run, folders)), list(pool.map(audit_probes, probe_folders))
    audit, by = R.Audit(), {(r["arm"], r["seed"]): r for r in runs}
    ids = list(runs[0]["codes"])
    expected = {(a, s) for a in LOCAL for s in (("baseline",) if a.startswith("A0") else SEEDS)}
    audit.add("raw: 35 evaluated runs, every trained arm with seeds 42, 123, 456", set(by) == expected and len(expected) == 35, len(by))
    audit.add("raw: every run scored the same 883 questions in the same order with the same prompt",
              all(list(r["codes"]) == ids for r in runs) and len(ids) == 883 and len({r["prompts"] for r in runs}) == 1)
    problems = [f"{r['arm']} {r['seed']}: {p}" for r in runs for p in r["problems"]]
    audit.add("raw: answers, correctness, calculator hits and call counts re-derived from the traces equal scores.jsonl; metrics.json follows from the scores", not problems, problems[:10])
    audit.add("raw: every successful calculate() call was executed again with the same result", not problems, f"{sum(r['calculations'] for r in runs)} calls")
    arms = result["arms"]["1.5b"]
    problems = [f"{a} {s} {k}" for (a, s), r in by.items() for k, stat in arms[a]["metrics"].items()
                if stat["per_seed"][s] != (lambda g, m: r["metrics"][g][m]["accuracy"] if g == "accuracy" else r["metrics"][g][m])(*k.split("."))]
    audit.add("raw: followup_results.json holds the per-run metrics unchanged", not problems, problems)
    problems = [f"{a} {s}" for (a, s), r in by.items() if a in result["diagnosis"] and r["diagnosis"] != result["diagnosis"][a]["seeds"][s]]
    audit.add("raw: unanswered-question diagnosis recomputed from the traces", not problems, problems)

    problems, training = [], {}
    for (arm, seed), r in by.items():
        t = r["training"]
        if t is None:
            continue
        c, name = t["config"]["config"], f"{arm} {seed}"
        n = t["result"]["n_train"]
        checks = {"recipe": not X.training_parity_diffs(c["training"], X.training_config(cfg, int(seed))) and c["training"]["seed"] == int(seed),
                  "protocol": c["protocol_digest"] == X.protocol_digest(), "digest": len({X.config_hash(c), t["config"]["digest"], t["result"]["digest"], t["provenance"]["config_digest"], t["stage"]["digest"]}) == 1,
                  "completed": t["result"]["status"] == "completed" and t["steps"] == list(range(1, t["result"]["total_steps"] + 1)),
                  "steps": t["result"]["total_steps"] == math.ceil(3 * n / 16),
                  "loss": (c["followup"]["loss"] != "uniform") == (arm == "X3_weighting_only"),
                  "start": (c["followup"]["initial_adapter"] == "X2_no_tools" and c["followup"]["initial_adapter_sha256"] == by[("X2_no_tools", seed)]["training"]["provenance"]["adapter_sha256"])
                  if arm == "X5_staged" else c["followup"]["initial_adapter"] is None,
                  "data": arm not in data or data[arm]["files"]["train"]["sha256"] == c["data"]["train_sha256"],
                  "evaluated adapter and settings": r["eval_digest"] == X.eval_digest(ids, cfg["evaluation"], arm, {"adapter": t["provenance"]["adapter_sha256"], "fewshot": [], "student": cfg["student"]["name"]})}
        problems += [f"{name}: {k}" for k, ok in checks.items() if not ok]
        training.setdefault(arm, {})[seed] = {"train_sha256": c["data"]["train_sha256"], "n_train": n, "steps": t["result"]["total_steps"], "resumed_from_step": t["result"]["start_step"], "loss": c["followup"]["loss"],
                                              "initial_adapter": c["followup"]["initial_adapter"]}
    audit.add("raw: 27 trained runs share A1's recipe and protocol, completed every optimizer step, and were evaluated with the adapter they produced under A1's evaluation settings", not problems and sum(map(len, training.values())) == 27, problems)
    audit.add("raw: the three seeds of an arm trained on byte-identical data", all(len({v["train_sha256"] for v in t.values()}) == 1 for t in training.values()))
    logs = sorted((RAW / "logs").glob("*.log"))
    bad = [p.name for p in logs if "Traceback" in p.read_text(encoding="utf-8", errors="replace")]
    audit.add("raw: no job log contains a traceback", logs and not bad, bad or f"{len(logs)} logs")
    audit.add("raw: SQuAD scores of all 16 probe runs recomputed from the saved replies", len(probes) == 16 and all(p["ok"] for p in probes))
    behaviour = {}
    for r in runs:
        behaviour.setdefault(r["arm"], {})[r["seed"]] = {k: {"unanswered": v[0], "questions": v[1]} for k, v in r["behaviour"].items()}
    OUT.mkdir(parents=True, exist_ok=True)
    X._write_json(OUT / "raw_audit.json", {"ok": all(c["ok"] for c in audit.checks), "checks": audit.checks, "training": training, "x4_data": read_json(RAW / "work/x4_replay.json"),
                                           "arm_data_layers": {a: d["layers"] for a, d in data.items()}, "behaviour": behaviour, "squad_replies": [{k: v for k, v in p.items() if k != "ok"} for p in probes]})
    columns = [(a, s) for a in LOCAL for s in (("baseline",) if a.startswith("A0") else SEEDS)]
    with open(OUT / "per_question_outcomes.csv", "w", newline="") as handle:
        csv.writer(handle, lineterminator="\n").writerows([["id", *[f"{a}:{s}" for a, s in columns]], *[[i, *[int(by[c]["codes"][i]) for c in columns]] for i in sorted(ids)]])
    return audit


# ---------------------------------------------------------------- committed files only
@functools.lru_cache(maxsize=None)
def outcomes():
    """{arm: {seed: {question id: flags}}} from per_question_outcomes.csv."""
    out = {}
    with open(OUT / "per_question_outcomes.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = row.pop("id")
            for column, code in row.items():
                arm, seed = column.split(":")
                out.setdefault(arm, {}).setdefault(seed, {})[qid] = int(code)
    return out


def flags(result, arm, outcome):
    """{seed: {id: bool}}; A1 and B2 only have the ids of their unanswered questions."""
    table = outcomes()
    if arm in table:
        return {s: {i: bool(c & FLAG[outcome]) for i, c in codes.items()} for s, codes in table[arm].items()}
    assert outcome == "answered", f"no per-question scores for {arm}"
    ids = list(table["L0"]["42"])
    return {s: (lambda missing: {i: i not in missing for i in ids})(set(r["unanswered_ids"])) for s, r in result["diagnosis"][arm]["seeds"].items()}


def shared_bootstrap(value_pairs, n_boot):
    """``S.bootstrap_mean_diff`` for many comparisons over the same questions. That function reseeds for every call, so every
    comparison sees the same resamples; drawing them once gives identical numbers in a fraction of the time."""
    ids = sorted(value_pairs[0][0])
    assert all(sorted(v) == ids for pair in value_pairs for v in pair)
    diffs, n, draw = [[b[i] - a[i] for i in ids] for a, b in value_pairs], len(ids), random.Random(0).getrandbits
    bits = n.bit_length()
    boots = [[] for _ in diffs]
    for _ in range(n_boot):
        sample = []                                        # rng.randrange(n), unrolled: draw, reject values >= n
        while len(sample) < n:
            sample += [r for r in map(draw, [bits] * (n - len(sample))) if r < n]
        for d, out in zip(diffs, boots):
            out.append(sum(map(d.__getitem__, sample)) / n)
    for out in boots:
        out.sort()
    return [{"n": n, "mean_diff": round(sum(d) / n, 4), "ci_low": round(out[int(0.025 * n_boot)], 4), "ci_high": round(out[int(0.975 * n_boot) - 1], 4)} for d, out in zip(diffs, boots)]


def compare_all(result, pairs, n_boot=10000):
    sides = [(flags(result, a, m), flags(result, b, m)) for a, b, m in pairs]
    rows = [S.compare_arms(fa, fb, a, b, m, 40, 0, trained_a=not a.startswith("A0"), trained_b=not b.startswith("A0")) for (fa, fb), (a, b, m) in zip(sides, pairs)]
    averaged = [(S.seed_average([fa[s] for s in sorted(fa)]), S.seed_average([fb[s] for s in sorted(fb)])) for fa, fb in sides]
    for row, interval in zip(rows, shared_bootstrap(averaged, n_boot)):
        row["seed_averaged_difference_b_minus_a"] = interval
    return S.apply_family_correction(rows)


def reproduce_language_sweep(result, n_boot=10000):
    """L1-L0 and L2-L0 are the planned comparisons whose per-question scores are here: the bootstrap must come out identical."""
    metric = {"correct_strict": "correct", "trajectory_verified": "verified"}
    recorded = [c for c in result["families"]["language_sweep"]["comparisons"] if c["arm_b"] in ("L1", "L2")]
    again = compare_all(result, [(c["arm_a"], c["arm_b"], metric[c["metric"]]) for c in recorded], n_boot)
    return all(a["seed_averaged_difference_b_minus_a"] == c["seed_averaged_difference_b_minus_a"] and [r["p_sign"] for r in a["per_seed"]] == [r["p_sign"] for r in c["per_seed"]]
               for a, c in zip(again, recorded)) and len(recorded) == 4


def factorial(result):
    """X3 as a 2x2 design: per-seed main effects and interaction, with a t interval over the three seeds (exploratory)."""
    arms, out = result["arms"]["1.5b"], {}
    for name, key in (("accuracy", ACC), ("verified_trajectory", VER)):
        v = {a: arms[a]["metrics"][key]["per_seed"] for a in ("A1", "X3_selection_only", "X3_weighting_only", "B2")}
        effects = {"selection": [((v["X3_selection_only"][s] - v["A1"][s]) + (v["B2"][s] - v["X3_weighting_only"][s])) / 2 for s in SEEDS],
                   "weighting": [((v["X3_weighting_only"][s] - v["A1"][s]) + (v["B2"][s] - v["X3_selection_only"][s])) / 2 for s in SEEDS],
                   "interaction": [(v["B2"][s] - v["X3_weighting_only"][s]) - (v["X3_selection_only"][s] - v["A1"][s]) for s in SEEDS]}
        out[name] = {}
        for effect, x in effects.items():
            half = F.t_critical(2) * statistics.stdev(x) / math.sqrt(3)
            out[name][effect] = {"per_seed": [round(i, 4) for i in x], "mean": round(statistics.mean(x), 4), "seed_t_low": round(statistics.mean(x) - half, 4), "seed_t_high": round(statistics.mean(x) + half, 4)}
    return out


def hard_questions(result):
    """How other arms score on the questions A1 leaves unanswered (mean over A1 seeds x arm seeds)."""
    missing = [set(r["unanswered_ids"]) for r in result["diagnosis"]["A1"]["seeds"].values()]
    out = {}
    for arm in ("B1_full", "B1_size_matched", "L0", "X1_no_domain", "X4_unverified"):
        correct = flags(result, arm, "correct").values()
        inside = statistics.mean(sum(f[i] for i in m) / len(m) for f in correct for m in missing)
        out[arm] = {"on_a1_unanswered": round(inside, 4), "on_all": round(statistics.mean(sum(f.values()) / len(f) for f in correct), 4)}
    share = statistics.mean(len(m) for m in missing) / 883
    out["fallback_gain_if_b1_full_answered_them"] = round(share * out["B1_full"]["on_a1_unanswered"], 4)
    return out


def loop_table(raw):
    """Per arm: how often a question sees a repeated call, and how often the episode then ends without an answer."""
    out = {}
    for arm, runs in raw["behaviour"].items():
        rate = lambda k: round(statistics.mean(r[k]["unanswered"] / r[k]["questions"] for r in runs.values() if r[k]["questions"]), 4) if any(r[k]["questions"] for r in runs.values()) else None     # noqa: E731
        out[arm] = {"repeats_a_call": round(statistics.mean(r["repeated"]["questions"] / 883 for r in runs.values()), 4), "unanswered_if_repeated": rate("repeated"), "unanswered_if_not_repeated": rate("not_repeated"),
                    "unanswered_if_operands_found": rate("operands_found"), "unanswered_if_operands_missing": rate("operands_missing")}
    return out


def run_audit(n_boot=10000):
    result, status, env, raw = read_json(RAW / "followup_results.json"), read_json(RAW / "status.json"), read_json(RAW / "environment.json"), read_json(OUT / "raw_audit.json")
    previous, arms, audit = read_json(F.OUT / "followup_results.json"), result["arms"]["1.5b"], R.Audit()
    audit.checks += raw["checks"]
    audit.add("X1, X2, X3 (both), X4, X5: seeds 42, 123, 456, each on 883 questions", all(sorted(arms[a]["seeds"], key=int) == list(SEEDS) and arms[a]["n_questions"] == [883] for a in ABLATIONS))
    for family in FAMILIES:
        R.audit_block(audit, {"arms": arms, "comparisons": result["families"][family]["comparisons"]}, family, 883)
    audit.add("all six ablations are in the two planned families, nothing skipped", {c["arm_b"] for f in FAMILIES for c in result["families"][f]["comparisons"]} == {*ABLATIONS, "B2"} and not any(result["families"][f]["not_run"] for f in FAMILIES))
    audit.add("A0, A1, B1, B2, L0-L2 values, comparisons and probes are identical to the earlier follow-up download",
              all(arms[a] == previous["arms"]["1.5b"][a] for a in previous["arms"]["1.5b"]) and previous["probes"] == result["probes"] and all(result["families"][f] == previous["families"][f] for f in ("gate_1.5b", "language_sweep")))
    problems = [f"{a} {s} {k}" for a in LOCAL for s, codes in outcomes()[a].items() for k, bit in ((ACC, CORRECT), (VER, VERIFIED), (ANS, ANSWERED))
                if abs(sum(bool(c & bit) for c in codes.values()) / 883 - arms[a]["metrics"][k]["per_seed"][s]) > 5.1e-5]
    audit.add("per_question_outcomes.csv reproduces accuracy, verified and answered rates of every run", not problems, problems)
    audit.add("bootstrap intervals and sign tests of L1-L0 and L2-L0 reproduced exactly from per-question scores", reproduce_language_sweep(result, n_boot))
    wanted = {f"{kind}-1.5b-{a}-seed{s}{'-dev883' if kind == 'eval' else ''}" for a in ABLATIONS for s in SEEDS for kind in ("train", "eval")}
    audit.add("status.json: all 36 jobs finished, none failed", set(status) <= {"finished", "already done"} and {j for v in status.values() for j in v} == wanted)
    sealed = env["sealed_test_access"]
    audit.add("sealed test: no evaluation read, no violation, file unchanged", sealed["final_evaluation_reads"] == 0 and not sealed["violations"] and sealed["file_hash_stable"], sealed["by_purpose"])
    return {"ok": all(c["ok"] for c in audit.checks), "n_checks": len(audit.checks), "checks": audit.checks,
            "post_hoc_seed_spread": [F.seed_spread(c) for f in FAMILIES for c in result["families"][f]["comparisons"]],
            "exploratory": {"x3_factorial": factorial(result), "loops": loop_table(raw), "a1_unanswered_questions": hard_questions(result)},
            "not_verifiable_here": ["bootstrap intervals of comparisons with A1 or B2 (their per-question scores are not here)", "retrieval coverage and verified-trajectory flags (need the FinQA reports)", "content of the training files"]}


def write_tables(n_boot=10000):
    result = read_json(RAW / "followup_results.json")
    arms = result["arms"]["1.5b"]

    def write(name, header, rows):
        with open(OUT / name, "w", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows([header, *rows])

    order = lambda c: [next(r["p_holm_family"] for r in c["per_seed"] if r["seed_b"] == s) for s in SEEDS]        # noqa: E731
    write("ablation_summary.csv", ["arm", "train_examples", "optimizer_steps", "metric", "mean", "sample_std", *[f"seed_{s}" for s in SEEDS]],
          [[a, arms[a]["training_cost"]["n_train_examples"], int(arms[a]["training_cost"]["optimizer_steps_mean"]), m, arms[a]["metrics"][m]["mean"], arms[a]["metrics"][m]["std"], *[arms[a]["metrics"][m]["per_seed"][s] for s in SEEDS]]
           for a in ("A1", "B2", *ABLATIONS) for m in (ACC, "accuracy.label_clean_strict", VER, ANS, "tool_use.any_tool_call_rate", "tool_use.mean_retrieval_operand_coverage", "tool_use.mean_calls_per_question")])
    columns = ["reference", "arm", "metric", "difference", "ci_low", "ci_high", "p_holm_42", "p_holm_123", "p_holm_456", "evidence"]
    row = lambda c: [c["arm_a"], c["arm_b"], c["metric"], *[c["seed_averaged_difference_b_minus_a"][k] for k in ("mean_diff", "ci_low", "ci_high")], *order(c), c["evidence"]["label"]]      # noqa: E731
    write("ablation_comparisons.csv", ["family", *columns], [[f, *row(c)] for f in FAMILIES for c in result["families"][f]["comparisons"]])
    write("exploratory_comparisons.csv", columns, [row(c) for c in compare_all(result, EXPLORATORY, n_boot)])


# ---------------------------------------------------------------- figures
NAMES = {"A1": "A1 (reference)", "B2": "B2 (selection + weighting)", "X1_no_domain": "X1 no domain layer", "X2_no_tools": "X2 no tool layer", "X3_selection_only": "X3 selection only",
         "X3_weighting_only": "X3 weighting only", "X4_unverified": "X4 unverified trajectories", "X5_staged": "X5 staged training", "L0": "L0 no language layer", "B1_full": "B1 full (human)"}


def build_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED, GRID, GREY = F.BLUE, F.ORANGE, F.INK, F.MUTED, F.GRID, F.GREY
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    result = read_json(RAW / "followup_results.json")
    arms, loops = result["arms"]["1.5b"], read_json(OUT / "ablation_audit.json")["exploratory"]["loops"]
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(OUT / "figures" / name, metadata={"Software": None}, facecolor="white")
        plt.close(fig)

    order = ["A1", "B2", "X3_weighting_only", "X3_selection_only", "X1_no_domain", "X5_staged", "X4_unverified", "X2_no_tools"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, (key, title, limit) in zip(axes, ((ACC, "Strict accuracy, %", 60), (ANS, "Questions answered, %", 118))):
        for y, arm in enumerate(order):
            stat = arms[arm]["metrics"][key]
            values = [100 * v for v in stat["per_seed"].values()]
            ax.barh(y, 100 * stat["mean"], height=0.55, color=GREY if arm in ("A1", "B2") else BLUE)
            ax.scatter(values, [y] * 3, s=13, color=INK, zorder=3)
            ax.text(max(values) + 0.02 * limit, y, f"{100 * stat['mean']:.1f}", va="center", color=MUTED, fontsize=9)
        ax.axvline(100 * arms["A1"]["metrics"][key]["mean"], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
        ax.set_xlim(0, limit)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("883 dev questions; bar = mean, dots = seeds")
    axes[1].set_xticks(range(0, 101, 20))
    axes[0].set_yticks(range(len(order)), [NAMES[a] for a in order])
    axes[0].invert_yaxis()
    fig.suptitle("Only removing the tool layer changes accuracy detectably (dashed line = A1)", x=0.01, ha="left", fontsize=11)
    save(fig, "ablation_arms.png")

    metric_names = (("correct_strict", "strict accuracy"), ("trajectory_verified", "verified trajectory"))
    rows = [("X1_no_domain", "A1"), ("X4_unverified", "A1"), ("X5_staged", "A1"), ("X3_selection_only", "A1"), ("X3_weighting_only", "A1"), ("B2", "X3_weighting_only"), ("B2", "X3_selection_only")]
    labels = ["X1 − A1: remove domain layer", "X4 − A1: skip verification", "X5 − A1: staged training", "X3 sel. − A1: add selection", "X3 wt. − A1: add weighting", "B2 − X3 wt.: add selection", "B2 − X3 sel.: add weighting"]
    found = {(c["arm_b"], c["arm_a"], c["metric"]): c["seed_averaged_difference_b_minus_a"] for f in FAMILIES for c in result["families"][f]["comparisons"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, sharex=True)
    for ax, (metric, title) in zip(axes, metric_names):
        for y, pair in enumerate(rows):
            d = {k: 100 * v for k, v in found[(*pair, metric)].items() if k != "n"}
            ax.plot([d["ci_low"], d["ci_high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(d["mean_diff"], y, "o", ms=7, color=BLUE, mfc="white", mew=2)
            ax.annotate(f"{d['mean_diff']:+.1f}", (d["mean_diff"], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("difference, points (95% bootstrap interval)")
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].set_ylim(len(rows) - 0.5, -0.7)
    fig.suptitle("None of these seven changes meets the evidence rule (X2 − A1 = −41.4 points does; not shown)", x=0.01, ha="left", fontsize=11)
    save(fig, "ablation_effects.png")

    order = ["B1_full", "X2_no_tools", "X3_selection_only", "X1_no_domain", "X3_weighting_only", "X5_staged", "L0", "X4_unverified"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True, gridspec_kw={"width_ratios": [1, 1.15]})
    for y, arm in enumerate(order):
        value = 100 * loops[arm]["repeats_a_call"]
        axes[0].barh(y, value, height=0.55, color=BLUE)
        axes[0].text(value + 0.5, y, f"{value:.1f}", va="center", color=MUTED, fontsize=9)
        if arm in ("B1_full", "X2_no_tools"):
            axes[1].text(1, y, "almost no loops: nothing to compare", va="center", color=MUTED, fontsize=9)
            continue
        low, high = 100 * loops[arm]["unanswered_if_operands_found"], 100 * loops[arm]["unanswered_if_operands_missing"]
        axes[1].plot([low, high], [y, y], color=GRID, lw=3, zorder=1)
        axes[1].scatter([low], [y], s=48, color=BLUE, zorder=2, label="search found the operands" if arm == "L0" else None)
        axes[1].scatter([high], [y], s=48, color=ORANGE, zorder=2, label="operands not found" if arm == "L0" else None)
        for x, side, shift in ((low, "right", -1.6), (high, "left", 1.6)):
            axes[1].text(x + shift, y, f"{x:.0f}", va="center", ha=side, color=MUTED, fontsize=9)
    axes[0].set_yticks(range(len(order)), [NAMES[a] for a in order])
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 23)
    axes[0].set_title("Questions with a repeated identical call, %", loc="left", fontsize=10)
    axes[1].set_xlim(0, 60)
    axes[1].set_title("Unanswered questions, %", loc="left", fontsize=10)
    axes[1].legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Loops persist without the domain or language layer, and are more common when retrieval fails", x=0.01, ha="left", fontsize=11)
    save(fig, "loops.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", action="store_true", help="re-audit the raw traces first")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    if args.raw:
        run_raw_audit()
        outcomes.cache_clear()
    audit = run_audit()
    X._write_json(OUT / "ablation_audit.json", audit)
    write_tables()
    if args.figures:
        build_figures()
    print(f"audit: {sum(c['ok'] for c in audit['checks'])}/{audit['n_checks']} checks pass")
    for c in audit["checks"]:
        if not c["ok"]:
            print("FAIL", c["check"], c["detail"])
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
