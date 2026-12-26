"""Diagnosis of missing answers, pre-specified comparisons, report and figures. CPU only; measured files in, text out."""

import collections
import json
import statistics
import time
from pathlib import Path

from a1 import experiments as X
from a1.b2_flow import analyze_family, restrict_results
from a1.eval_harness import state_from_trace
from a1.finqa_data import read_jsonl
from followup.arms import SPECS

# (reference, treatment). One Holm correction inside each family (comparisons x metrics x seeds). Fixed before any result existed.
FAMILIES = {
    "gate_1.5b": ("1.5b", "Does distillation beat human supervision? (all 883 questions)",
                  (("B1_size_matched", "A1"), ("B1_full", "A1"), ("B1_size_matched", "B2"), ("B1_full", "B2"))),
    "gate_3b": ("3b", "The same gate (M9) with the planned 3B student", (("B1_size_matched", "A1"), ("B1_full", "A1"), ("A0_fewshot", "A1"))),
    "x3_factorial": ("1.5b", "X3: what selection and weighting do separately",
                     (("A1", "X3_selection_only"), ("A1", "X3_weighting_only"), ("X3_weighting_only", "B2"), ("X3_selection_only", "B2"))),
    "ablations": ("1.5b", "X1, X2, X4, X5: one change to A1 each",
                  (("A1", "X1_no_domain"), ("A1", "X2_no_tools"), ("A1", "X4_unverified"), ("A1", "X5_staged"))),
    "language_sweep": ("1.5b", "RQ3: amount of language core, compared with none", (("L0", "L1"), ("L0", "L2"), ("L0", "L3"), ("L0", "L4"), ("L0", "A1"))),
    "composition": ("1.5b", "C1-C3: one language subset against the same number of mixed examples", (("L2", "C1"), ("L2", "C2"), ("L2", "C3"))),
    "double_steps": ("1.5b", "A6: A1 with twice the steps", (("A1", "A6_double_steps"),)),
    "quantization": ("1.5b", "Q1, Q2: quantized A1 against A1", (("A1", "A1_Q8_0"), ("A1", "A1_Q4_K_M"))),
}


# ---------------------------------------------------------------- missing answers
def ending_pattern(state):
    """Why an episode ended without an answer (first matching rule)."""
    if state["status"] == "malformed_tool_call":
        return "malformed tool call"
    calls = [(c["name"], json.dumps(c["arguments"], sort_keys=True)) for c in state["calls"]]
    if len(calls) >= 2 and calls[-1] == calls[-2]:
        return "repeats the same call"
    if len(set(calls)) < len(calls):
        return "returns to an earlier call"
    names = [name for name, _ in calls]
    if "calculate" not in names:
        return "searches only"
    return "keeps calculating" if names[-1] == "calculate" else "searches again after calculating"


def diagnose_run(records, scores, traces):
    """Counts for one run. ``had_correct_result``: a calculate() result already equalled the gold answer, but no answer was given."""
    by_id, by_score = {r["id"]: r for r in records}, {s["id"]: s for s in scores}
    missing = [t for t in traces if t["status"] != "answered"]
    patterns = collections.Counter(ending_pattern(state_from_trace(by_id[t["id"]], t)) for t in missing)
    hits = sum(bool(by_score[t["id"]]["calc_hit"]) for t in missing)
    correct = sum(bool(s["correct_strict"]) for s in scores)
    return {"n": len(scores), "unanswered": len(missing), "patterns": dict(patterns.most_common()), "had_correct_result": hits,
            "accuracy": round(correct / len(scores), 4), "accuracy_if_those_were_answered": round((correct + hits) / len(scores), 4),
            "unanswered_ids": sorted(t["id"] for t in missing)}


def diagnose(ctx, arms, seeds, preset="dev883"):
    """{arm: {"seeds": {...}, "always_unanswered": n}} for every run whose traces exist."""
    records, out = ctx.records(preset), {}
    for arm in arms:
        runs = {}
        for seed in seeds:
            folder = ctx.eval_dir(arm, seed, "1.5b", preset)
            if (folder / "traces.jsonl").exists() and (folder / "scores.jsonl").exists():
                runs[str(seed)] = diagnose_run(records, read_jsonl(folder / "scores.jsonl"), read_jsonl(folder / "traces.jsonl"))
        if runs:
            always = set.intersection(*[set(r["unanswered_ids"]) for r in runs.values()])
            out[arm] = {"seeds": runs, "unanswered_in_every_seed": len(always)}
    return out


# ---------------------------------------------------------------- collection
def collect(ctx, student, preset):
    results = X.collect_results(ctx.runs(student), preset)
    if student == "1.5b" and preset == "dev883":
        inherited = X.collect_results(Path(ctx.b2_root) / "runs", preset, arms=("A1", "B2"))
        results = {**results, **inherited}
    expected = {r["id"] for r in ctx.records(preset)}
    for arm, runs in results.items():
        for label, run in runs.items():
            if {s["id"] for s in run["scores"]} != expected:
                raise AssertionError(f"{arm} {label}: evaluated on different questions than {preset}")
    return results


def analyse(ctx, n_boot=10000):
    results = {student: collect(ctx, student, "dev883") for student in ("1.5b", "3b")}
    out = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "arms": {}, "families": {}}
    for student, found in results.items():
        if found:
            out["arms"][student] = X.analyze(found, comparisons=((next(iter(found)),) * 2,), metrics=(), n_boot=10)["arms"]
    for name, (student, title, pairs) in FAMILIES.items():
        analysis = analyze_family(results[student], pairs, n_boot=n_boot) if any(a in results[student] and b in results[student] for a, b in pairs) else None
        out["families"][name] = {"title": title, "student": student, "comparisons": analysis["comparisons"] if analysis else [],
                                 "not_run": [list(p) for p in pairs if p[0] not in results[student] or p[1] not in results[student]]}
    typo = collect(ctx, "1.5b", "dev200_typo")
    ids = [r["id"] for r in ctx.records("dev200")]
    clean = restrict_results({a: r for a, r in results["1.5b"].items() if a in typo}, ids)
    accuracy = lambda run: run["metrics"]["accuracy"]["all_dev_strict"]["accuracy"]        # noqa: E731
    out["robustness"] = {arm: {label: {"clean": accuracy(clean[arm][label]), "typo": accuracy(run)}
                               for label, run in runs.items() if label in clean.get(arm, {})} for arm, runs in typo.items()}
    for kind, key in (("probes", "probes"), ("calibration", "calibration")):
        out[key] = {}
        for student in ("1.5b", "3b"):
            for path in sorted(ctx.runs(student).glob(f"*/*/{kind}/metrics.json")):
                arm, run = path.parts[-4], path.parts[-3].replace("seed_", "")
                out[key].setdefault(f"{arm}{' (3B)' if student == '3b' else ''}", {})[run] = json.loads(path.read_text())
    out["quantization"] = {f"{p.parts[-3]}/{p.parts[-2]}": json.loads(p.read_text()) for p in sorted(ctx.runs("1.5b").glob("*/*/quantization.json"))}
    out["diagnosis"] = diagnose(ctx, ("A1", "B2", "B1_full", "B1_size_matched", *SPECS), ctx.cfg["experiment"]["training_seeds"])
    return out


# ---------------------------------------------------------------- report
def _table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)] + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def _spread(values):
    values = [100 * v for v in values if v is not None]
    if not values:
        return "n/a"
    return f"{statistics.mean(values):.1f}" + (f" ± {statistics.stdev(values):.1f}" if len(values) > 1 else "")


def gate_text(family):
    """The project's gate M9: A1 must beat BOTH human-supervision arms on strict accuracy, and both must be supported."""
    rows = [c for c in family["comparisons"] if c["metric"] == "correct_strict" and c["arm_b"] == "A1" and c["arm_a"].startswith("B1")]
    if len(rows) < 2:
        return "Gate not decided: not every run is finished."
    return "**Gate passed.**" if all(c["evidence"]["label"] == "supported (second arm better)" for c in rows) else "**Gate not passed.**"


def render_report(result, queue_status=None):
    lines = ["# Follow-up experiments (no teacher API): results", "",
             f"Generated {result['generated_utc']} from measured files only. FinQA **development** questions; the sealed test was not evaluated.",
             "\"Supported\" = three seeds, every per-seed test below 0.05 after correction within the family, and a 95% interval that excludes zero.",
             "There are several families and many arms, so treat a single supported result as a lead to confirm, not as proof.", ""]
    if queue_status:
        open_jobs = {k: v for k, v in queue_status.items() if k not in ("finished", "already done")}
        lines += ["## Not finished", "", *([f"- **{k}** ({len(v)}): {', '.join(v)}" for k, v in open_jobs.items()] or ["Every requested job is finished."]), ""]
    if result["diagnosis"]:
        lines += ["## Questions without an answer", ""]
        rows = []
        for arm, d in result["diagnosis"].items():
            runs = list(d["seeds"].values())
            patterns = collections.Counter()
            for r in runs:
                patterns.update(r["patterns"])
            total = sum(patterns.values())
            rows.append([arm, len(runs), _spread([r["unanswered"] / r["n"] for r in runs]), _spread([r["had_correct_result"] / r["unanswered"] for r in runs if r["unanswered"]]),
                         _spread([r["accuracy"] for r in runs]), _spread([r["accuracy_if_those_were_answered"] for r in runs]), d["unanswered_in_every_seed"],
                         "; ".join(f"{k} {100 * v / total:.0f}%" for k, v in patterns.most_common(3)) if total else "–"])
        lines += _table(["arm", "seeds", "unanswered %", "of these, had the correct result %", "accuracy %", "accuracy % if those were answered", "unanswered in every seed", "main patterns"], rows)
        lines += ["\"Accuracy if those were answered\" uses the gold answer, so it is an upper bound for a stopping fix, not a result.", ""]
    for student, arms in result["arms"].items():
        lines += [f"## All arms, {student.upper()} student, 883 questions (%, mean ± sample std over seeds)", ""]
        value = lambda e, key: _spread(list(e["metrics"][key]["per_seed"].values()))       # noqa: E731
        lines += _table(["arm", "what it is", "seeds", "strict accuracy", "verified trajectory", "answered"],
                        [[a, X.ARMS[a]["description"], len(e["seeds"]), value(e, "accuracy.all_dev_strict"), value(e, "tool_use.fully_verified_trajectory_rate"),
                          value(e, "tool_use.answered_rate")] for a, e in arms.items()])
    for name, family in result["families"].items():
        if not family["comparisons"]:
            continue
        lines += [f"## {family['title']}", ""]
        rows = []
        for c in family["comparisons"]:
            d = c["seed_averaged_difference_b_minus_a"]
            rows.append([f"{c['arm_b']} − {c['arm_a']}", {"correct_strict": "accuracy", "trajectory_verified": "verified trajectory"}[c["metric"]],
                         f"{100 * d['mean_diff']:+.1f}", f"{100 * d['ci_low']:+.1f} to {100 * d['ci_high']:+.1f}",
                         ", ".join(f"{r['p_holm_family']:.3g}" for r in c["per_seed"]), c["evidence"]["label"]])
        lines += _table(["comparison", "metric", "difference (points)", "95% CI", "corrected p per seed", "evidence"], rows)
        if name.startswith("gate"):
            lines += [gate_text(family), ""]
        if family["not_run"]:
            lines += ["Not run yet: " + "; ".join(f"{b} vs {a}" for a, b in family["not_run"]) + ".", ""]
    if result["probes"]:
        lines += ["## Language probes (%)", ""] + _table(
            ["arm", "runs", "IFEval prompts fully followed", "IFEval instructions", "SQuAD exact match", "SQuAD F1"],
            [[a, len(r)] + [_spread([m[k] for m in r.values()]) for k in ("ifeval_prompt_strict", "ifeval_instruction_strict", "squad_em", "squad_f1")] for a, r in result["probes"].items()])
        lines += ["IFEval answers are cut at 512 tokens: compare the arms with each other, not with published scores.", ""]
    if result["robustness"]:
        lines += ["## Typos in the question (200 questions, strict accuracy %)", ""] + _table(
            ["arm", "clean", "with typos", "drop"], [[a, _spread([v["clean"] for v in r.values()]), _spread([v["typo"] for v in r.values()]),
                                                     _spread([v["clean"] - v["typo"] for v in r.values()])] for a, r in result["robustness"].items() if r])
    if result["calibration"]:
        lines += ["## Confidence", ""] + _table(
            ["arm", "calibration error (ECE)", "Brier score", "accuracy % on the most confident 20%", "50%", "100%"],
            [[a] + [f"{statistics.mean(m[k] for m in r.values()):.3f}" for k in ("ece", "brier")]
             + [_spread([m["accuracy_at_coverage"][c] for m in r.values()]) for c in ("0.2", "0.5", "1.0")] for a, r in result["calibration"].items()])
        lines += ["Confidence is exp(mean token log-probability) of the final message. ECE and Brier cover answered questions; unanswered questions count as wrong and least confident in the last three columns.", ""]
    if result["quantization"]:
        lines += ["## Quantized files", ""] + _table(["run", "size (GB)", "size vs 16-bit", "tokens/s per slot, Kaggle GPU"],
            [[k, f"{q['file_bytes'] / 1e9:.2f}", f"{100 * q['file_bytes'] / q['f16_bytes']:.0f}%", q["generated_tokens_per_second_per_slot"]] for k, q in result["quantization"].items()])
        lines += ["Laptop speed and memory still have to be measured on the laptop with the files in `gguf/`.", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- figures (static; every point is labelled and the report holds the table)
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9"


def draw_figures(result, folder):
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False})
    written = []

    def save(fig, name):
        fig.savefig(folder / name, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        written.append(name)

    effects = [(f"{c['arm_b']} − {c['arm_a']}", c["seed_averaged_difference_b_minus_a"], c["evidence"]["label"].startswith("supported"))
               for name in ("x3_factorial", "ablations", "gate_1.5b") for c in result["families"][name]["comparisons"] if c["metric"] == "correct_strict"]
    if effects:
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(effects) + 1.4))
        for y, (_, d, supported) in enumerate(effects):
            ax.plot([100 * d["ci_low"], 100 * d["ci_high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(100 * d["mean_diff"], y, "o", ms=8, color=BLUE, mfc=BLUE if supported else "white", mew=2)
            ax.annotate(f"{100 * d['mean_diff']:+.1f}", (100 * d["mean_diff"], y), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=9)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(range(len(effects)), [e[0] for e in effects])
        ax.set_ylim(len(effects) - 0.4, -0.8)
        ax.set_xlabel("difference in strict accuracy, points (95% interval)")
        ax.set_title("Effect of each change, 883 dev questions\nfilled = supported, open = not supported", loc="left", fontsize=11)
        save(fig, "effects.png")

    arms = result["arms"].get("1.5b", {})
    levels = [(name, n) for name, n in (("L0", 0), ("L1", 250), ("L2", 1000), ("L3", 5000), ("L4", 20000)) if name in arms]
    if len(levels) >= 2:
        panels = [("strict accuracy, %", lambda a: list(arms[a]["metrics"]["accuracy.all_dev_strict"]["per_seed"].values())),
                  ("answered, %", lambda a: list(arms[a]["metrics"]["tool_use.answered_rate"]["per_seed"].values()))]
        if all(name in result["probes"] for name, _ in levels):
            panels.append(("IFEval prompts followed, %", lambda a: [m["ifeval_prompt_strict"] for m in result["probes"][a].values()]))
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.2))
        for ax, (title, get) in zip(axes, panels):
            means = [100 * statistics.mean(get(a)) for a, _ in levels]
            ax.plot(range(len(levels)), means, color=BLUE, lw=2, marker="o", ms=8)
            for x, (a, _) in enumerate(levels):
                ax.plot([x] * len(get(a)), [100 * v for v in get(a)], "o", ms=4, color=MUTED, alpha=0.6, lw=0)
                ax.annotate(f"{means[x]:.1f}", (x, means[x]), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(range(len(levels)), [f"{n:,}" for _, n in levels])
            ax.margins(x=0.18, y=0.25)
            ax.yaxis.grid(True, color=GRID)
            ax.set_axisbelow(True)
            ax.set_title(title, loc="left", fontsize=10)
            ax.set_xlabel("language-core examples")
        fig.suptitle("Language-core sweep (blue = mean, grey = seeds; axes do not start at zero)", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        save(fig, "language_sweep.png")

    curves = [(a, result["calibration"][a]) for a in ("A1", "B1_full") if a in result["calibration"]]
    if curves:
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for (arm, runs), color in zip(curves, (BLUE, ORANGE)):
            mean = [100 * statistics.mean(values) for values in zip(*[m["risk_curve"] for m in runs.values()])]
            ax.plot(range(2, 101, 2), mean, color=color, lw=2, label=arm)
        ax.set_xlabel("questions answered, % (most confident first)")
        ax.set_ylabel("wrong, %")
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color=GRID)
        ax.legend(frameon=False)
        ax.set_title("Error rate when the model may abstain (mean over seeds)", loc="left", fontsize=11)
        save(fig, "risk_coverage.png")
    return written
