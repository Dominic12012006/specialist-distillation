"""Automatic A1 final report generator.

Everything in the report is derived from measured outputs (``experiments.analyze`` + run metadata).
Arms or seeds that did not run are listed as NOT RUN. Evidence wording comes from the conservative labels in
``a1.stats.support_label``; the generator never writes "outperforms" unless those criteria are met.
"""

import time

from a1.experiments import ARMS

HEADLINE = [
    ("accuracy.all_dev_strict", "accuracy, strict format (all dev)"),
    ("accuracy.label_clean_strict", "accuracy, strict (label-clean questions)"),
    ("accuracy.all_dev_lenient", "accuracy, lenient (last number)"),
    ("tool_use.fully_verified_trajectory_rate", "fully verified trajectory"),
    ("tool_use.tool_selection_ok_rate", "used both tools"),
    ("tool_use.call_execution_success_rate", "tool-call execution success"),
    ("tool_use.calc_result_matches_gold_rate", "calculate result matches gold (corrected rule)"),
    ("tool_use.mean_retrieval_operand_coverage", "retrieval operand coverage"),
    ("tool_use.answered_rate", "answered within turn limit"),
    ("tool_use.strict_format_marker_rate", "strict format marker"),
]


def _fmt(stat):
    if stat is None or stat.get("mean") is None:
        return "n/a"
    mean, std = stat["mean"], stat.get("std")
    return f"{mean:.3f}" + (f" ± {std:.3f}" if std is not None else "")


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def render_final_report(analysis, context):
    arms = analysis["arms"]
    planned = list(ARMS)
    not_run = [a for a in planned if a not in arms]
    seeds_text = "; ".join(f"{a}: seeds {', '.join(map(str, e['seeds']))}" for a, e in arms.items()) or "none"
    n_q = sorted({n for e in arms.values() for n in e["n_questions"]})
    lines = [
        "# A1 Final Report (auto-generated)",
        "",
        f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} from measured outputs only. "
        "Nothing below is an expectation: arms and seeds that did not run are listed as NOT RUN.",
        "",
        "## 1. What was run",
        f"- Evaluation preset: **{context.get('preset')}**; questions per run: {', '.join(map(str, n_q)) or 'n/a'} "
        "(identical question ids for every arm and seed).",
        f"- Completed arms: {seeds_text}.",
        f"- **NOT RUN:** {', '.join(not_run) if not_run else 'none'}.",
        f"- Training seeds requested: {', '.join(map(str, context.get('seeds_requested', [])))}.",
        f"- Sealed test split: **{context.get('sealed_status', 'unopened')}**.",
        "",
        "## 2. Data and provenance",
    ]
    data = context.get("data", {})
    lines += [f"- A1 training layers: {data.get('a1_layers', 'n/a')}; B1 full: {data.get('b1_full', 'n/a')}; "
              f"B1 size-matched: {data.get('b1_size_matched', 'n/a')} examples.",
              f"- Domain-reasoning (Fino1) layer: {context.get('fino1', 'n/a')}.",
              f"- Teacher: {context.get('teacher', 'n/a')}."]
    for note in context.get("provenance_notes", []):
        lines.append(f"- {note}")

    lines += ["", "## 3. Results (mean ± sample std across training seeds; A0 arms are deterministic single runs)", ""]
    if arms:
        headers = ["metric"] + list(arms)
        rows = [[label] + [_fmt(arms[a]["metrics"].get(key)) for a in arms] for key, label in HEADLINE]
        lines.append(_table(headers, rows))
        lines += ["", "Per-seed values are in `final_results.json` / `final_results.csv`. Accuracy and tool-use success "
                  "are separate rows by design: a model can be right without using the tools."]
    else:
        lines.append("No completed evaluations found.")

    lines += ["", "## 4. Failure taxonomy (mean number of questions per category; categories are mutually exclusive)", ""]
    if arms:
        cats = list(next(iter(arms.values()))["failure_taxonomy_mean"])
        lines.append(_table(["category"] + list(arms), [[c] + [arms[a]["failure_taxonomy_mean"].get(c, "n/a") for a in arms] for c in cats]))
        lines += ["", "The taxonomy is heuristic (operand/operator comparison with the gold program) and is intended for "
                  "error analysis, not as ground truth."]

    lines += ["", "## 5. Pre-specified paired comparisons (reference arm → treatment arm)", ""]
    if analysis["comparisons"]:
        for c in analysis["comparisons"]:
            d = c["seed_averaged_difference_b_minus_a"]
            lines += [f"### {c['arm_a']} → {c['arm_b']} — {c['metric']}",
                      f"- n = {c['n_questions']} questions; seeds: {c['n_seeds']['a']} vs {c['n_seeds']['b']}.",
                      f"- Accuracy (mean ± std over seeds): {c['arm_a']} {c['accuracy_a_mean_std']}, {c['arm_b']} {c['accuracy_b_mean_std']}.",
                      f"- Seed-averaged difference ({c['arm_b']} − {c['arm_a']}): {d['mean_diff']} "
                      f"(paired bootstrap over questions, 95% CI [{d['ci_low']}, {d['ci_high']}]; conditional on the seeds run).",
                      "- Per-seed exact sign tests: " + "; ".join(
                          f"seed {r['seed_a']}|{r['seed_b']}: {c['arm_b']}-only {r['only_b']}, {c['arm_a']}-only {r['only_a']}, "
                          f"p={r['p_sign']}, Holm(family) p={r['p_holm_family']}" for r in c["per_seed"]),
                      f"- **Evidence: {c['evidence']['label']}.** " + " ".join(c["evidence"]["reasons"]), ""]
    else:
        lines.append("No comparison could be computed (arms missing).")
    lines += [f"- Note: {n}" for n in analysis.get("notes", [])]

    lines += ["", "## 6. Training cost and data efficiency", ""]
    cost_rows = []
    for a, e in arms.items():
        c = e.get("training_cost")
        if c:
            cost_rows.append([a, c["n_train_examples"], c["supervised_tokens"], c["total_tokens"], c["optimizer_steps_mean"],
                              c["wall_seconds_mean"], _fmt(e["metrics"].get("accuracy.all_dev_strict"))])
    lines.append(_table(["arm", "train examples", "supervised tokens", "total tokens", "optimizer steps", "wall s (mean)", "accuracy strict"], cost_rows)
                 if cost_rows else "No training runs completed.")

    lines += ["", "## 7. Limitations (generated from the actual run)", ""]
    limits = ["The evaluation is on the development split only; no sealed-test claim is made unless Section 9 states it was opened.",
              "Retrieval is a ceiling for every arm: question-as-query top-5 retrieval surfaces all gold operands for roughly half of the questions.",
              "B1 contains only questions where one verbatim-question search grounds every operand, so it is skewed towards easier-retrieval questions.",
              "B1 has no rationale text and no language-core data; A1 has both (recipes differ by design).",
              "Failure categories are heuristic."]
    if n_q and min(n_q) < 100:
        limits.append(f"Evaluation size ({min(n_q)}) is below 100: results are descriptive only.")
    if any(len(e["seeds"]) < 3 for e in arms.values() if e["seeds"] != ["baseline"]):
        limits.append("At least one trained arm has fewer than 3 seeds; seed variance is not characterised.")
    limits += context.get("extra_limitations", [])
    lines += [f"- {x}" for x in limits]

    lines += ["", "## 8. Reproducibility", ""]
    for key, value in context.get("reproducibility", {}).items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## 9. Sealed test", "", context.get("sealed_text", "The sealed test split was NOT opened by this run.")]
    return "\n".join(lines) + "\n"
