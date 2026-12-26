#!/usr/bin/env python3
"""Audit the measured B2 results and (re)build every derived B2 report, table and figure. CPU only; no model, no API.

    python3 scripts/build_b2_report.py             # audit + report + tables
    python3 scripts/build_b2_report.py --figures   # also the PNG figures (needs matplotlib)

Inputs (never modified): the six files downloaded from Kaggle in results/B2/ and results/A1/final_results.json.
Outputs: results/B2/{b2_audit.json, B2_FINAL_REPORT.md, b2_summary.csv, b2_comparisons.csv, figures/*.png}.

What the audit can and cannot do: per-question scores were not downloaded, so accuracies, taxonomy counts, paired tables,
exact tests, Holm corrections and evidence labels are recomputed from the recorded counts, but the bootstrap intervals can
only be checked for plausibility.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from a1 import b2_flow as B  # noqa: E402
from a1 import experiments as X  # noqa: E402
from a1 import stats as S  # noqa: E402

B2_DIR, A1_JSON = ROOT / "results" / "B2", ROOT / "results" / "A1" / "final_results.json"
N_A1_TRAIN, N_A1_VAL = 1801, 93          # examples before the length filter; printed by the B2 notebook's validation cell
ENVIRONMENT = {"python": "3.13.16", "gpu": "Tesla T4", "vram_gb": 14.6, "transformers": "4.57.6", "peft": "0.18.1", "torch": "2.11.0+cu130",
               "source": "candidate-sampling session (executed notebook); the training/evaluation session's env.json was not downloaded"}


def load(name):
    return json.loads((B2_DIR / name).read_text(encoding="utf-8"))


class Audit:
    def __init__(self):
        self.checks = []

    def add(self, name, ok, detail=""):
        self.checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})


def per_seed_count(value, n):
    """Correct-question count behind a rate rounded to 4 decimals, or None if no integer fits."""
    count = round(value * n)
    return count if abs(count / n - value) <= 5.1e-5 else None


def audit_block(audit, block, label, n):
    arms = block["arms"]
    problems = []
    for arm, e in arms.items():
        if e["n_questions"] != [n]:
            problems.append(f"{arm}: n_questions {e['n_questions']}")
        for metric, stat in e["metrics"].items():
            mean, std = S.mean_std(list(stat["per_seed"].values()))
            if abs(mean - stat["mean"]) > 1.01e-4 or (std is not None and abs(std - stat["std"]) > 1.01e-4):
                problems.append(f"{arm} {metric}: mean/std")
        accuracy = {s: per_seed_count(v, n) for s, v in e["metrics"]["accuracy.all_dev_strict"]["per_seed"].items()}
        if None in accuracy.values():
            problems.append(f"{arm}: a per-seed accuracy is not k/{n}")
            continue
        taxonomy = e["failure_taxonomy_mean"]
        if abs(sum(taxonomy.values()) - n) > 0.01:
            problems.append(f"{arm}: taxonomy sums to {sum(taxonomy.values())}")
        correct = taxonomy["verified_correct"] + taxonomy["correct_answer_unverified_trajectory"]
        if abs(correct - sum(accuracy.values()) / len(accuracy)) > 0.01:
            problems.append(f"{arm}: taxonomy correct {correct} != accuracy")
    audit.add(f"{label}: means, sample stds, integer counts, failure categories sum to {n} and agree with accuracy", not problems, problems)

    rate = {"correct_strict": "accuracy.all_dev_strict", "trajectory_verified": "tool_use.fully_verified_trajectory_rate"}
    problems = []
    for c in block["comparisons"]:
        name = f"{c['arm_a']}->{c['arm_b']} {c['metric']}"
        nets, independent, correlated = [], 0.0, 0.0
        for r in c["per_seed"]:
            if r["n"] != n or r["both"] + r["only_a"] + r["only_b"] + r["neither"] != n:
                problems.append(f"{name}: table does not sum to {n}")
            for arm, seed, count in ((c["arm_a"], r["seed_a"], r["both"] + r["only_a"]), (c["arm_b"], r["seed_b"], r["both"] + r["only_b"])):
                recorded = arms[arm]["metrics"][rate[c["metric"]]]["per_seed"][seed]
                if abs(count / n - recorded) > 5.1e-5:
                    problems.append(f"{name}: {arm} seed {seed} marginal {count}/{n} != {recorded}")
            if round(S.exact_sign_test(r["only_a"], r["only_b"]), 6) != r["p_sign"]:
                problems.append(f"{name}: sign test")
            net = (r["only_b"] - r["only_a"]) / n
            nets.append(net)
            sd = math.sqrt(((r["only_a"] + r["only_b"]) / n - net ** 2) / n)
            independent, correlated = independent + sd ** 2, correlated + sd
        d, k = c["seed_averaged_difference_b_minus_a"], len(nets)
        if d["n"] != n or abs(sum(nets) / k - d["mean_diff"]) > 5.1e-5 + 1e-12:
            problems.append(f"{name}: seed-averaged difference")
        implied_se = (d["ci_high"] - d["ci_low"]) / (2 * 1.96)
        low, high = 0.9 * math.sqrt(independent) / k, 1.1 * correlated / k
        if not (d["ci_low"] <= d["mean_diff"] <= d["ci_high"] and low <= implied_se <= high):
            problems.append(f"{name}: implausible bootstrap CI (SE {implied_se:.4f} outside [{low:.4f}, {high:.4f}])")
    audit.add(f"{label}: every paired 2x2 table sums to {n}, reproduces both arms' per-seed rates and the exact sign tests", not problems, problems)
    recomputed = S.apply_family_correction(json.loads(json.dumps(block["comparisons"])))
    same = all(abs(a["p_holm_family"] - b["p_holm_family"]) <= 1e-5 for x, y in zip(recomputed, block["comparisons"])
               for a, b in zip(x["per_seed"], y["per_seed"])) and all(x["evidence"] == y["evidence"] for x, y in zip(recomputed, block["comparisons"]))
    audit.add(f"{label}: whole-family Holm p-values and evidence labels recomputed", same)


def explain_299(results, selection, preflight, candidates):
    """What the counts prove about the missing 300th tool trajectory."""
    pool = sum(int(k) * v for k, v in candidates["candidates_per_question_distribution"].items())
    scored = sum(int(k) * v for k, v in selection["scored_candidates_per_question"].items())
    arms = results["dev883"]["arms"]
    a1_dropped = N_A1_TRAIN - arms["A1"]["training_cost"]["n_train_examples"]
    # b2_train lost the question iff it sat in the training split; the preflight's single too-long example is non-tool (every
    # selected tool trajectory was scored under the same length limit) and is therefore also one of A1's drops.
    question_in_train = N_A1_TRAIN - 1 - preflight["dropped_too_long"] == arms["B2"]["training_cost"]["n_train_examples"]
    return {"pooled_candidates": pool, "scored_candidates": scored, "unscored_candidates": pool - scored,
            "dropped_question_in_training_split": question_in_train,
            "a1_training_examples_dropped_as_too_long": a1_dropped, "of_which_tool_trajectories": a1_dropped - preflight["dropped_too_long"],
            "proven": "One question had no candidate that could be scored, and it sat in A1's training split. Selection skips a candidate only if it exceeds "
                      "the 3,072-token window or its score is not finite. A1's own length filter had dropped two tool trajectories from the same split.",
            "most_likely": "All of that question's candidates, A1's included, were longer than the window. Neither arm would then have trained on it, and a "
                           "second question whose A1 trajectory was too long gained a usable one, which matches B2's one extra trained example (1,799 vs 1,798).",
            "not_recoverable": "The question id and the recorded reason (they need work/selection/selection.jsonl and nll_scores.jsonl from the Kaggle output)."}


def run_audit():
    results, selection, candidates = load("b2_results.json"), load("selection_summary.json"), load("candidate_stats.json")
    cache, preflight, a1 = load("cache_audit.json"), load("b2_tokenization_preflight.json"), json.loads(A1_JSON.read_text())
    audit = Audit()
    dev883, dev200 = results["dev883"], results["dev200_secondary"]
    audit.add("A1 and B2 each completed seeds 42, 123, 456 on 883 questions", all(sorted(dev883["arms"][a]["seeds"], key=int) == ["42", "123", "456"] and dev883["arms"][a]["n_questions"] == [883] for a in ("A1", "B2")))
    audit.add("identical question ids: each arm scored 883 and each paired table (an id intersection) also has 883",
              all(r["n"] == 883 and r["seed_a"] == r["seed_b"] for c in dev883["comparisons"] for r in c["per_seed"]))
    audit_block(audit, dev883, "dev883", 883)
    audit_block(audit, dev200, "dev200", 200)
    a1_arms = a1.get("analysis", a1)["arms"]
    audit.add("dev200: A0, A1 and B1 values are identical to results/A1/final_results.json",
              all(dev200["arms"][a]["metrics"] == a1_arms[a]["metrics"] for a in a1_arms), sorted(a1_arms))
    audit.add("re-evaluated A1 adapters reproduce the original dev200 outcome on 200/200 questions for every seed",
              len(results["consistency"]) == 3 and all(c["agreement"] == 1.0 and c["n_common"] == 200 for c in results["consistency"].values()))
    with open(B2_DIR / "b2_results.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = X.flatten_for_csv(dev883)
    audit.add("b2_results.csv equals the dev883 block of b2_results.json", len(rows) == len(expected) and all(
        r["arm"] == e["arm"] and r["metric"] == e["metric"] and float(r["mean"]) == e["mean"] for r, e in zip(rows, expected)))
    audit.add("selection and candidate summaries embedded in b2_results.json equal the standalone files",
              results["selection"] == selection and results["candidates"] == candidates and candidates["cache_audit"] == cache)
    new = sum(candidates["verified_per_k"].values())
    dist = candidates["candidates_per_question_distribution"]
    audit.add("2,700 new attempts finished; verified new + 300 reused = pooled candidates", sum(candidates["finished_per_k"].values()) == 2700
              and candidates["completeness"]["complete"] and sum(dist.values()) == 300 and new + 300 == sum(int(k) * v for k, v in dist.items()), f"{new} + 300 = {new + 300}")
    rejected = sum(int(v) for v in candidates["rejection_reasons"].values())
    audit.add("every rejected attempt has a recorded reason", rejected >= 2700 - new, f"{rejected} reasons for {2700 - new} rejected attempts")
    raw = cache["raw_cache_integrity"]
    audit.add("teacher cache: no corruption; endpoint and provider counts sum to all entries", not (raw["unparseable_lines"] or raw["key_mismatches"] or raw["malformed_responses"])
              and sum(raw["endpoints"].values()) == sum(raw["served_by"].values()) == raw["entries"], raw["endpoints"])
    audit.add("all pooled candidates passed independent re-verification (as recorded on Kaggle)", cache["candidate_failures"] == [] and cache["recorded_pool_validated"])
    audit.add("selection: 299 selected + 1 dropped = 300; replaced + kept = 299", selection["selected"] + selection["dropped_no_scorable_candidate"] == 300
              and selection["questions_where_a1_trajectory_was_replaced"] + selection["questions_where_a1_trajectory_was_kept"] == 299 == sum(selection["selected_k_distribution"].values()))
    audit.add("tokenization preflight covers A1's examples minus the dropped question", preflight["examples"] == N_A1_TRAIN + N_A1_VAL - 1)
    missing = explain_299(results, selection, preflight, candidates)
    audit.add("training-example counts are consistent with the dropped question", missing["dropped_question_in_training_split"])

    primary = dev883["comparisons"][0]["seed_averaged_difference_b_minus_a"]
    se = (primary["ci_high"] - primary["ci_low"]) / (2 * 1.96)
    nets = [(r["only_b"] - r["only_a"]) / 883 for r in dev883["comparisons"][0]["per_seed"]]
    mean = sum(nets) / 3
    seed_se = math.sqrt(sum((x - mean) ** 2 for x in nets) / 2) / math.sqrt(3)
    segments, w = preflight["tool_segments"], {"reason": 1.0, "action": 1.5, "final": 2.0}
    tool, tool_w = sum(segments.values()), sum(segments[s] * w[s] for s in w)
    other = preflight["supervised_tokens"] - tool
    post_hoc = {
        "note": "Descriptive, computed after the results were known. Not part of the pre-specified tests.",
        "per_seed_accuracy_difference": {r["seed_a"]: round(x, 4) for r, x in zip(dev883["comparisons"][0]["per_seed"], nets)},
        "seed_level_t_interval_95": [round(mean - 4.303 * seed_se, 4), round(mean + 4.303 * seed_se, 4)],
        "minimum_detectable_difference_80pct_power": round(2.8 * se, 4),
        "accuracy_among_answered": {a: round(e["metrics"]["accuracy.all_dev_strict"]["mean"] / e["metrics"]["tool_use.answered_rate"]["mean"], 4) for a, e in dev883["arms"].items()},
        "tool_layer_share_of_supervised_tokens": round(tool / preflight["supervised_tokens"], 4),
        "tool_layer_share_of_weighted_loss_mass": round(tool_w / (tool_w + other), 4),
        "final_share_within_tool_layer": {"uniform": round(segments["final"] / tool, 4), "weighted": round(segments["final"] * 2.0 / tool_w, 4)}}
    not_verifiable = ["bootstrap intervals (need per-question scores; only bounded for plausibility)", "adapter hashes, training logs and validation losses",
                      "the generated text behind any score", "the exact notebook version that ran the training and evaluation phases"]
    return {"ok": all(c["ok"] for c in audit.checks), "n_checks": len(audit.checks), "checks": audit.checks, "missing_300th_trajectory": missing,
            "post_hoc": post_hoc, "not_verifiable_from_the_downloaded_files": not_verifiable}


# ------------------------------------------------------------------ report and tables
def build_report(audit):
    results, selection, candidates = load("b2_results.json"), load("selection_summary.json"), load("candidate_stats.json")
    provenance = candidates["request_provenance"]
    post = audit["post_hoc"]
    context = {
        "preset": "dev883", "seeds_requested": [42, 123, 456], "k": 10, "a1_temperature": 0.6,
        "design_facts": {"teacher": "openai/gpt-oss-120b", "tool trajectories": "299 selected (A1 has 300; see Section 11)",
                         "empty segment": "the selected tool trajectories contain 0 reason tokens, so the reason weight never applied and the effective scheme was action 1.5 / final 2"},
        "selection": {**{k: v for k, v in selection.items() if k != "scored_candidates_per_question"},
                      "verified attempts per k (new samples)": candidates["verified_per_k"],
                      "verified candidates per question": candidates["candidates_per_question_distribution"],
                      "teacher endpoints": provenance["endpoints"], "teacher request provenance (served_by)": provenance["served_by"]},
        "consistency": results["consistency"],
        "extra_limitations": ["The reason segment was empty, so SmartAD's three-way weighting was not exercised as designed.",
                              "Weighting also raised the tool layer's share of the loss relative to the other layers "
                              f"({post['tool_layer_share_of_supervised_tokens']:.1%} of supervised tokens, {post['tool_layer_share_of_weighted_loss_mass']:.1%} of the weighted loss).",
                              "Teacher sampling mixed two endpoints and more than ten upstream providers; the request cache has 15 duplicate keys, 12 with differing responses.",
                              "Per-question scores, traces, training logs and adapters' hashes were not downloaded; see Section 12."],
        "reproducibility": {"protocol digest": X.protocol_digest()[:16], "environment": json.dumps(ENVIRONMENT)}}
    text = B.render_b2_report(results["dev883"], results["dev200_secondary"], context)
    lines = text.split("\n")
    lines[2] = ("Built offline by `scripts/build_b2_report.py` from the measured Kaggle files in this directory; the Kaggle session itself did not leave a report. "
                "Nothing was re-run. Interpretation: `B2_ANALYSIS.md`.")
    text = "\n".join(lines).rstrip() + "\n"
    cost = [[a, c["n_train_examples"], c["supervised_tokens"], c["total_tokens"], c["optimizer_steps_mean"], c["wall_seconds_mean"]]
            for a, c in ((a, e["training_cost"]) for a, e in results["dev200_secondary"]["arms"].items() if e.get("training_cost"))]
    m = audit["missing_300th_trajectory"]
    text += "\n## 10. Training cost\n\n" + B._table(["arm", "train examples", "supervised tokens", "total tokens", "optimizer steps", "wall s (mean per seed)"], cost)
    text += "\n\nB2 additionally needed 9,395 recorded teacher requests and one scoring pass of the untrained student over the candidate pool.\n"
    text += f"\n## 11. Why 299 tool trajectories\n\nProven from the counts: {m['proven']} In total {m['unscored_candidates']} of {m['pooled_candidates']:,} pooled candidates were not scorable.\n\nMost likely (inference): {m['most_likely']}\n\nNot recoverable here: {m['not_recoverable']}\n"
    text += (f"\n## 12. Audit of these files\n\n{sum(c['ok'] for c in audit['checks'])} of {audit['n_checks']} checks pass (`b2_audit.json`).\n\n"
             + "\n".join(f"- {'PASS' if c['ok'] else 'FAIL'}: {c['check']}" for c in audit["checks"])
             + "\n\nNot verifiable from the downloaded files:\n\n" + "\n".join(f"- {x}" for x in audit["not_verifiable_from_the_downloaded_files"]) + "\n")
    text += "\n## 13. Sealed test\n\nThe sealed test split was NOT opened: no B2 code path reads it.\n"
    return text


def write_tables():
    results = load("b2_results.json")
    with open(B2_DIR / "b2_summary.csv", "w", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["question_set", "arm", "n_seeds", *[key for key, _ in B.ROWS for key in (key, key + ".std")]])
        for label, block in (("dev883", results["dev883"]), ("dev200", results["dev200_secondary"])):
            for arm, e in block["arms"].items():
                out.writerow([label, arm, len(e["seeds"]), *[e["metrics"][key][f] for key, _ in B.ROWS for f in ("mean", "std")]])
    with open(B2_DIR / "b2_comparisons.csv", "w", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(["question_set", "metric", "reference", "treatment", "difference", "ci_low", "ci_high", "seed_reference", "seed_treatment",
                      "only_reference", "only_treatment", "p_sign", "p_holm_family", "evidence"])
        for label, block in (("dev883", results["dev883"]), ("dev200", results["dev200_secondary"])):
            for c in block["comparisons"]:
                d = c["seed_averaged_difference_b_minus_a"]
                for r in c["per_seed"]:
                    out.writerow([label, c["metric"], c["arm_a"], c["arm_b"], d["mean_diff"], d["ci_low"], d["ci_high"], r["seed_a"], r["seed_b"],
                                  r["only_a"], r["only_b"], r["p_sign"], r["p_holm_family"], c["evidence"]["label"]])


# ------------------------------------------------------------------ figures
COLORS = {"A1": "#00b894", "B2": "#6a4ce2"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def build_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "ytick.left": False, "savefig.dpi": 150})
    out = B2_DIR / "figures"
    out.mkdir(exist_ok=True)
    results = load("b2_results.json")
    dev883, dev200 = results["dev883"], results["dev200_secondary"]

    def finish(fig, ax, title, name, axis="x"):
        ax.grid(True, axis=axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(out / name, metadata={"Software": None})
        plt.close(fig)

    # 1. paired accuracy per seed
    fig, ax = plt.subplots(figsize=(7, 2.9))
    seeds = ["42", "123", "456"]
    for y, seed in enumerate(seeds):
        a, b = (100 * dev883["arms"][arm]["metrics"]["accuracy.all_dev_strict"]["per_seed"][seed] for arm in ("A1", "B2"))
        ax.plot([a, b], [y, y], color="#bdbdbd", linewidth=2, zorder=1)
        for arm, v in (("A1", a), ("B2", b)):
            ax.scatter(v, y, s=80, color=COLORS[arm], edgecolor="white", linewidth=2, zorder=3, label=arm if y == 0 else None)
        ax.text(max(a, b) + 0.12, y, f"{b - a:+.1f} points", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(3), [f"seed {s}" for s in seeds])
    ax.set_ylim(2.5, -0.5)
    ax.set_xlim(40.5, 45)
    ax.set_xlabel("strict accuracy on the 883 dev questions (%), axis truncated")
    ax.legend(frameon=False, loc="upper right", ncols=2)
    finish(fig, ax, "B2 beats A1 in two seeds and loses in one", "a1_vs_b2_per_seed.png")

    # 2. forest plot
    entries = [("dev883", c) for c in dev883["comparisons"] if c["metric"] == "correct_strict"] + [("dev200", c) for c in dev200["comparisons"] if c["metric"] == "correct_strict"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.axvline(0, color=MUTED, linewidth=1)
    for y, (label, c) in enumerate(entries):
        d, supported = c["seed_averaged_difference_b_minus_a"], c["evidence"]["label"].startswith("supported")
        ax.plot([100 * d["ci_low"], 100 * d["ci_high"]], [y, y], color=COLORS["B2"], linewidth=2)
        ax.scatter(100 * d["mean_diff"], y, s=70, color=COLORS["B2"] if supported else "white", edgecolor=COLORS["B2"], linewidth=2, zorder=3)
        ax.text(100 * d["ci_high"] + 1, y, f"{100 * d['mean_diff']:+.1f}  {'supported' if supported else 'not supported'}", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(entries)), [f"B2 vs {c['arm_a']} ({label})" for label, c in entries])
    ax.set_ylim(len(entries) - 0.5, -0.5)
    ax.set_xlim(-7, 58)
    ax.set_xlabel("difference in strict accuracy, points (95% paired bootstrap CI over questions)")
    finish(fig, ax, "Only the gains over the untrained model are supported", "b2_effects.png")

    # 3. failure categories
    cats = [c for c, v in dev883["arms"]["A1"]["failure_taxonomy_mean"].items() if c not in ("verified_correct", "formatting_failure", "never_called_calculate")]
    cats.sort(key=lambda c: -dev883["arms"]["A1"]["failure_taxonomy_mean"][c])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, arm in enumerate(("A1", "B2")):
        values = [dev883["arms"][arm]["failure_taxonomy_mean"][c] for c in cats]
        ax.barh([y + (i - 0.5) * 0.36 for y in range(len(cats))], values, height=0.32, color=COLORS[arm], label=arm)
        for y, v in enumerate(values):
            ax.text(v + 1.5, y + (i - 0.5) * 0.36, f"{v:.0f}", va="center", fontsize=8.5, color=MUTED)
    ax.set_yticks(range(len(cats)), [c.replace("_", " ") for c in cats])
    ax.invert_yaxis()
    ax.set_xlabel("mean questions per seed, of 883 (other categories are 0 or below 1)")
    ax.legend(frameon=False, loc="lower right")
    finish(fig, ax, "Fewer unanswered questions, more retrieval and operand errors", "failure_categories.png")

    # 4. all arms, dev200
    order = ["A0_zeroshot", "A0_fewshot", "B1_size_matched", "B1_full", "A1", "B2"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for y, arm in enumerate(order):
        stat = dev200["arms"][arm]["metrics"]["accuracy.all_dev_strict"]
        ax.barh(y, 100 * stat["mean"], height=0.5, color=COLORS.get(arm, "#bdbdbd"))
        ax.scatter([100 * v for v in stat["per_seed"].values()], [y] * len(stat["per_seed"]), s=14, color=INK, zorder=3)
        ax.text(100 * max(stat["per_seed"].values()) + 0.8, y, f"{100 * stat['mean']:.1f}", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlim(0, 47)
    ax.set_xlabel("strict accuracy on the 200 shared dev questions (%); dots are seeds")
    finish(fig, ax, "All arms on dev200 (secondary comparison)", "all_arms_dev200.png")

    # 5. which attempt was selected
    chosen = results["selection"]["selected_k_distribution"]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(10), [chosen[str(k)] for k in range(10)], width=0.6, color=[COLORS["A1"]] + [COLORS["B2"]] * 9)
    for k in range(10):
        ax.text(k, chosen[str(k)] + 0.6, chosen[str(k)], ha="center", color=MUTED, fontsize=9)
    ax.set_xticks(range(10), ["0\n(A1's own)"] + [str(k) for k in range(1, 10)])
    ax.set_xlabel("teacher attempt k")
    ax.set_ylabel("questions")
    ax.set_ylim(0, 41)
    finish(fig, ax, "Selection replaced A1's trajectory for 263 of 299 questions", "selected_attempt.png", axis="y")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    audit = run_audit()
    X._write_json(B2_DIR / "b2_audit.json", audit)
    (B2_DIR / "B2_FINAL_REPORT.md").write_text(build_report(audit), encoding="utf-8")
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
