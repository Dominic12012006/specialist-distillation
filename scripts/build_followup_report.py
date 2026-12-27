#!/usr/bin/env python3
"""Audit the downloaded follow-up results and build the derived tables and figures. CPU only; no model, no API, no dataset.

    python3 scripts/build_followup_report.py             # audit + tables
    python3 scripts/build_followup_report.py --figures   # also the PNG figures (needs matplotlib)

Inputs (never modified): the files downloaded from Kaggle in results/followup/, plus results/A1 and results/B2.
Outputs: results/followup/{followup_audit.json, followup_summary.csv, followup_comparisons.csv, language_probes.csv,
probe_contrasts_exploratory.csv, figures/*.png}. FOLLOWUP_ANALYSIS.md is written by hand from these.

Per-question scores and probe answers were not downloaded. Bootstrap intervals can therefore only be checked for
plausibility, and probe contrasts can only use the per-seed scores. Those contrasts were not planned: they are exploratory.
"""
import argparse
import csv
import functools
import importlib.util
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from a1 import experiments as X  # noqa: E402
from a1 import stats as S  # noqa: E402

_spec = importlib.util.spec_from_file_location("build_b2_report", ROOT / "scripts" / "build_b2_report.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

OUT = ROOT / "results" / "followup"
SEEDS = ["123", "42", "456"]
SWEEP = {"L0": 0, "L1": 250, "L2": 1000}
PROBES = ("ifeval_prompt_strict", "ifeval_instruction_strict", "squad_em", "squad_f1")
ACC, VER, ANS = "accuracy.all_dev_strict", "tool_use.fully_verified_trajectory_rate", "tool_use.answered_rate"
RETENTION = 0.95                         # epsilon = 0.05, the value HANDOFF.md section 11.3 gives as its example
# (reference, treatment); chosen after the results were seen
CONTRASTS = [("L0", "L1"), ("L0", "L2"), ("L0", "A1"), ("L1", "L2"), ("L1", "A1"), ("A1", "B1_full"),
             *(("A0_zeroshot", a) for a in ("L0", "L1", "L2", "A1", "B1_full"))]


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------- Student t without scipy
def t_two_sided_p(t, df):
    """P(|T| > |t|), by Simpson integration of the density over atan-transformed values."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    lo, hi, n = math.atan(abs(t)), math.pi / 2, 400
    f = lambda a: c * (1 + math.tan(a) ** 2 / df) ** (-(df + 1) / 2) / math.cos(a) ** 2 if a < hi - 1e-9 else (c if df == 1 else 0.0)   # noqa: E731
    h = (hi - lo) / n
    return min(1.0, 2 * h / 3 * (f(lo) + f(hi) + 4 * sum(f(lo + i * h) for i in range(1, n, 2)) + 2 * sum(f(lo + i * h) for i in range(2, n, 2))))


@functools.lru_cache(maxsize=None)
def t_critical(df, alpha=0.05):
    lo, hi = 0.0, 50.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided_p(mid, df) > alpha else (lo, mid)
    return (lo + hi) / 2


def seed_contrast(a, b):
    """Welch interval for mean(b) - mean(a) over training seeds; a one-sample t interval when ``a`` is one fixed run."""
    diff, vb = statistics.mean(b) - statistics.mean(a), statistics.variance(b) / len(b)
    if len(a) == 1:
        se, df = math.sqrt(vb), len(b) - 1
    else:
        va = statistics.variance(a) / len(a)
        se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = t_critical(df) * se
    return {"diff": round(diff, 4), "ci_low": round(diff - half, 4), "ci_high": round(diff + half, 4), "df": round(df, 2), "p": round(t_two_sided_p(diff / se, df), 6)}


def probe_contrasts(probes):
    rows = [{"reference": a, "arm": b, "metric": m, **seed_contrast([r[m] for r in probes[a].values()], [r[m] for r in probes[b].values()])}
            for m in ("ifeval_prompt_strict", "squad_em", "squad_f1") for a, b in CONTRASTS]
    adjusted = S.holm_adjust({i: r["p"] for i, r in enumerate(rows)})
    for i, r in enumerate(rows):
        r["p_holm"] = round(adjusted[i], 6)
    return rows


def seed_spread(comparison):
    """Post hoc: t interval over the three per-seed differences, and the difference detectable with 80% power."""
    diffs = [(r["only_b"] - r["only_a"]) / r["n"] for r in comparison["per_seed"]]
    half = t_critical(len(diffs) - 1) * statistics.stdev(diffs) / math.sqrt(len(diffs))
    d, mean = comparison["seed_averaged_difference_b_minus_a"], statistics.mean(diffs)
    return {"comparison": f"{comparison['arm_b']} - {comparison['arm_a']}", "metric": comparison["metric"], "per_seed": [round(x, 4) for x in diffs],
            "seed_t_low": round(mean - half, 4), "seed_t_high": round(mean + half, 4),
            "detectable_80pct": round((1.96 + 0.8416) * (d["ci_high"] - d["ci_low"]) / (2 * 1.96), 4)}


def retention(result):
    """HANDOFF 11.3: which sweep sizes keep 95% of the best sweep score (domain, tools) and of the base model's probe score."""
    arms, probes = result["arms"]["1.5b"], result["probes"]
    out = {}
    for name, key in (("accuracy", ACC), ("verified_trajectory", VER)):
        means = {a: arms[a]["metrics"][key]["mean"] for a in SWEEP}
        out[name] = {"threshold": round(RETENTION * max(means.values()), 4), "means": means}
    for key in PROBES:
        out[key] = {"threshold": round(RETENTION * probes["A0_zeroshot"]["baseline"][key], 4), "means": {a: round(statistics.mean(r[key] for r in probes[a].values()), 4) for a in SWEEP}}
    for block in out.values():
        block["kept"] = [a for a, v in block["means"].items() if v >= block["threshold"]]
    return out


def run_audit():
    result, diagnosis, status, env = load("followup_results.json"), load("diagnosis_a1_b2.json"), load("status.json"), load("environment.json")
    b2, arms, probes, audit = R.load("b2_results.json"), result["arms"]["1.5b"], result["probes"], R.Audit()
    trained = [a for a in arms if not a.startswith("A0")]
    audit.add("every trained arm has seeds 42, 123, 456; every arm scored 883 questions",
              all(sorted(arms[a]["seeds"]) == SEEDS for a in trained) and all(e["n_questions"] == [883] for e in arms.values()), sorted(arms))
    for family in ("gate_1.5b", "language_sweep"):
        R.audit_block(audit, {"arms": arms, "comparisons": result["families"][family]["comparisons"]}, family, 883)
    audit.add("A1 and B2 values are identical to results/B2/b2_results.json (dev883)",
              all(arms[a][k] == b2["dev883"]["arms"][a][k] for a in ("A1", "B2") for k in ("metrics", "failure_taxonomy_mean")))
    problems = []
    for arm in ("A0_zeroshot", "A0_fewshot", "B1_size_matched", "B1_full", "A1", "B2"):
        for seed, value in b2["dev200_secondary"]["arms"][arm]["metrics"][ACC]["per_seed"].items():
            small, large = round(value * 200), round(arms[arm]["metrics"][ACC]["per_seed"][seed] * 883)
            if not small <= large <= small + 683:
                problems.append(f"{arm} {seed}: {small}/200 vs {large}/883")
    audit.add("correct counts on dev883 are possible given the recorded dev200 counts (dev200 is a subset)", not problems, problems)
    problems = []
    for arm, entry in result["diagnosis"].items():
        sets = []
        for seed, run in entry["seeds"].items():
            metrics = {k: arms[arm]["metrics"][k]["per_seed"][seed] for k in (ACC, ANS)}
            ids = set(run["unanswered_ids"])
            sets.append(ids)
            if not (len(ids) == run["unanswered"] == sum(run["patterns"].values()) and abs(1 - run["unanswered"] / 883 - metrics[ANS]) <= 5.1e-5 and run["accuracy"] == metrics[ACC]
                    and abs(run["accuracy_if_those_were_answered"] - (round(run["accuracy"] * 883) + run["had_correct_result"]) / 883) <= 5.1e-5):
                problems.append(f"{arm} {seed}")
        if len(set.intersection(*sets)) != entry["unanswered_in_every_seed"]:
            problems.append(f"{arm}: unanswered in every seed")
    audit.add("unanswered-question diagnosis: ids, patterns and counts agree with the answered rates and accuracies", not problems, problems)
    audit.add("diagnosis_a1_b2.json equals the A1 and B2 entries of the results file", all(diagnosis[a] == result["diagnosis"][a] for a in diagnosis))
    problems = [f"{a} {s} {k}" for a, runs in probes.items() for s, r in runs.items() for k, n in (("ifeval_prompt_strict", 541), ("squad_em", 500))
                if r["n_ifeval"] != 541 or r["n_squad"] != 500 or r["max_new_tokens"] != 512 or R.per_seed_count(r[k], n) is None or r["squad_em"] > r["squad_f1"]]
    audit.add("probes: 541 IFEval prompts and 500 SQuAD questions per run, same token limit, possible counts, EM <= F1", not problems, problems)
    audit.add("probes: three seeds for every trained arm, one run for the base model", all(sorted(r) == (["baseline"] if a == "A0_zeroshot" else SEEDS) for a, r in probes.items()))
    done = {j for k in ("finished", "already done") for j in status.get(k, [])}
    wanted = {f"{kind}-1.5b-{a}-seed{s}{'-dev883' if kind == 'eval' else ''}" for a in SWEEP for s in SEEDS for kind in ("train", "eval", "probe")}
    audit.add("status.json: all 27 L0-L2 jobs and 7 reference probes are finished, none failed", wanted <= done and len(done) == 34 and set(status) <= {"finished", "already done"})
    sealed = env["sealed_test_access"]
    audit.add("sealed test: no evaluation read, no violation, file unchanged", sealed["final_evaluation_reads"] == 0 and not sealed["violations"] and sealed["file_hash_stable"], sealed["by_purpose"])
    planned = [c for f in ("gate_1.5b", "language_sweep") for c in result["families"][f]["comparisons"]]
    return {"ok": all(c["ok"] for c in audit.checks), "n_checks": len(audit.checks), "checks": audit.checks,
            "not_run": {name: [f"{b} vs {a}" for a, b in f["not_run"]] for name, f in result["families"].items() if f["not_run"]},
            "post_hoc_seed_spread": [seed_spread(c) for c in planned], "retention_95pct": retention(result),
            "not_verifiable_here": ["bootstrap intervals (no per-question scores)", "IFEval and SQuAD scores (no answers)", "training logs and data of L0-L2"]}


def write_tables():
    result = load("followup_results.json")
    arms, probes = result["arms"]["1.5b"], result["probes"]

    def write(name, header, rows):
        with open(OUT / name, "w", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows([header, *rows])

    write("followup_summary.csv", ["arm", "seeds", "n_questions", "metric", "mean", "sample_std", "seed_42", "seed_123", "seed_456"],
          [[a, len(e["seeds"]), 883, m, e["metrics"][m]["mean"], e["metrics"][m]["std"], *[e["metrics"][m]["per_seed"].get(s, "") for s in ("42", "123", "456")]]
           for a, e in arms.items() for m in (ACC, "accuracy.label_clean_strict", VER, ANS)])
    write("followup_comparisons.csv", ["family", "reference", "arm", "metric", "difference", "ci_low", "ci_high", "p_holm_42", "p_holm_123", "p_holm_456", "evidence"],
          [[f, c["arm_a"], c["arm_b"], c["metric"], *[c["seed_averaged_difference_b_minus_a"][k] for k in ("mean_diff", "ci_low", "ci_high")],
            *[next(r["p_holm_family"] for r in c["per_seed"] if r["seed_b"] == s) for s in ("42", "123", "456")], c["evidence"]["label"]]
           for f in ("gate_1.5b", "language_sweep") for c in result["families"][f]["comparisons"]])
    write("language_probes.csv", ["arm", "run", *PROBES], [[a, s, *[r[k] for k in PROBES]] for a, runs in probes.items() for s, r in runs.items()])
    rows = probe_contrasts(probes)
    write("probe_contrasts_exploratory.csv", list(rows[0]), [list(r.values()) for r in rows])


# ---------------------------------------------------------------- figures
BLUE, ORANGE, INK, MUTED, GRID, GREY = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e1e0d9", "#b9b8b2"


def build_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})
    result = load("followup_results.json")
    arms, probes = result["arms"]["1.5b"], result["probes"]
    (OUT / "figures").mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(OUT / "figures" / name, metadata={"Software": None}, facecolor="white")
        plt.close(fig)

    names = {"A0_zeroshot": "A0 zero-shot", "A0_fewshot": "A0 few-shot", "B1_size_matched": "B1 size-matched (human)", "B1_full": "B1 full (human)", "L0": "L0 (A1, no language core)",
             "L1": "L1 (A1, 250 language)", "L2": "L2 (A1, 1,000 language)", "A1": "A1 (1,136 language)", "B2": "B2"}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for y, arm in enumerate(names):
        stat = arms[arm]["metrics"][ACC]
        values = [100 * v for v in stat["per_seed"].values()]
        ax.barh(y, 100 * stat["mean"], height=0.55, color=GREY if arm.startswith("A0") else ORANGE if arm.startswith("B1") else BLUE)
        ax.scatter(values, [y] * len(values), s=14, color=INK, zorder=3)
        ax.text(max(values) + 0.8, y, f"{100 * stat['mean']:.1f}", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(names)), list(names.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 50)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("strict accuracy, % of 883 dev questions (dots = seeds)")
    ax.set_title("Arms trained on teacher data cluster near 42%", loc="left", fontsize=11)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GREY, ORANGE, BLUE)], labels=["untrained", "human programs", "teacher data"], frameon=False,
              loc="upper center", bbox_to_anchor=(0.4, -0.16), ncols=3)
    save(fig, "all_arms_dev883.png")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    panels = [("FinQA strict accuracy, %", lambda a: [100 * v for v in arms[a]["metrics"][ACC]["per_seed"].values()], (0, 60)),
              ("IFEval prompts fully followed, %", lambda a: [100 * r["ifeval_prompt_strict"] for r in probes[a].values()], (0, 60)),
              ("SQuAD F1, %", lambda a: [100 * r["squad_f1"] for r in probes[a].values()], (0, 100))]
    for ax, (title, get, limits) in zip(axes, panels):
        means = [statistics.mean(get(a)) for a in SWEEP]
        base = get("A0_zeroshot")[0]
        ax.axhline(base, color=MUTED, lw=1.2, ls=(0, (4, 3)))
        ax.text(-0.35, base + 0.015 * limits[1], f"untrained {base:.1f}", ha="left", va="bottom", color=MUTED, fontsize=9)
        ax.plot(range(3), means, color=BLUE, lw=2, marker="o", ms=8)
        for x, arm in enumerate(SWEEP):
            ax.plot([x] * 3, get(arm), "o", ms=3.5, color=INK, alpha=0.6)
            below = title.startswith("SQuAD")                          # the dashed line sits just above these points
            ax.text(x, min(get(arm)) - 0.03 * limits[1] if below else max(get(arm)) + 0.03 * limits[1], f"{means[x]:.1f}", ha="center", va="top" if below else "bottom", fontsize=9)
        ax.set_xticks(range(3), [f"{n:,}" for n in SWEEP.values()])
        ax.set_xlim(-0.4, 2.45)
        ax.set_ylim(*limits)
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("language-core examples")
    fig.suptitle("Language core: no detectable effect on FinQA, a clear one on instruction following (dots = seeds)", x=0.01, ha="left", fontsize=11)
    save(fig, "language_core.png")

    groups = [("correct", ("verified_correct", "correct_answer_unverified_trajectory"), BLUE), ("no final answer", ("no_final_answer",), ORANGE), ("retrieval failure", ("retrieval_failure",), "#7a7974")]
    order = ["B1_size_matched", "B1_full", "L0", "A1", "B2"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for y, arm in enumerate(order):
        taxonomy, left = arms[arm]["failure_taxonomy_mean"], 0
        parts = [(label, sum(taxonomy[k] for k in keys), color) for label, keys, color in groups]
        for label, value, color in [*parts, ("other error", 883 - sum(p[1] for p in parts), "#d6d5cf")]:
            ax.barh(y, value, left=left, height=0.6, color=color, edgecolor="white", linewidth=1.5, label=label if y == 0 else None)
            if value > 20:
                ax.text(left + value / 2, y, f"{value:.0f}", ha="center", va="center", fontsize=9, color=INK if color in ("#d6d5cf", ORANGE) else "white")
            left += value
    ax.set_yticks(range(len(order)), [names[a] for a in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 883)
    ax.set_xlabel("questions, mean over three seeds (of 883)")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.4, -0.2))
    ax.set_title("Human-trained arms almost always answer, but fail retrieval more often", loc="left", fontsize=11)
    save(fig, "outcomes.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    audit = run_audit()
    X._write_json(OUT / "followup_audit.json", audit)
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
