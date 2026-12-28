#!/usr/bin/env python3
"""Audit the confidence, typo and quantization run and build its tables and figures. CPU only; no model, no API, no dataset.

    python3 scripts/build_reliability_report.py --raw       # re-audit the raw traces first (needs the uncommitted *.jsonl files)
    python3 scripts/build_reliability_report.py             # audit + tables from the committed files only
    python3 scripts/build_reliability_report.py --figures   # also the PNG figures (needs matplotlib)

Input (never modified): "results/followup/quant,robust,conf/" (Kaggle download). Outputs: results/followup/reliability/.
RELIABILITY_ANALYSIS.md there is written by hand from these files.

The confidence files hold A1's and B2's per-question correctness on the 883 questions, so the accuracy intervals of every
earlier comparison with A1 or B2 are recomputed here too. Their verified-trajectory flags are still not available.
"""
import argparse
import csv
import functools
import importlib.util
import random
import re
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("build_ablation_report", ROOT / "scripts" / "build_ablation_report.py")
A = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, A)          # worker processes import it by name
_spec.loader.exec_module(A)
F, R, S, X = A.F, A.R, A.S, A.X
read_json, read_jsonl = A.read_json, A.read_jsonl

RAW = ROOT / "results" / "followup" / "quant,robust,conf"
OUT = ROOT / "results" / "followup" / "reliability"
SEEDS = A.SEEDS
QUANT = ("A1_Q8_0", "A1_Q4_K_M")
CONF = ("A1", "B2", "B1_full", "B1_size_matched")
TYPO = ("A0_fewshot", *CONF)
ACC, VER, ANS = A.ACC, A.VER, A.ANS
runs_of = lambda arm: ("baseline",) if arm.startswith("A0") else SEEDS          # noqa: E731


def folder(arm, seed):
    return RAW / "runs" / arm / (seed if seed == "baseline" else f"seed_{seed}")


def question(trace):
    return next(m["content"] for m in trace["messages"][1 + (trace.get("prefix_len") or 0):] if m["role"] == "user")


# ---------------------------------------------------------------- raw files -> raw_audit.json + per_question.csv
def copies_question(path):
    """Share of questions whose first search query is the question itself (case, spaces and question marks ignored)."""
    from a1.eval_harness import state_from_trace
    plain, same, n = lambda text: " ".join(text.lower().replace("?", " ").split()), 0, 0          # noqa: E731
    for trace in read_jsonl(path):
        search = [c for c in state_from_trace({"id": trace["id"]}, trace)["calls"] if c["name"] != "calculate"]
        if search:
            n += 1
            same += plain(str(search[0]["arguments"].get("query", ""))) == plain(question(trace))
    return round(same / n, 4)


def run_raw_audit(workers=4):
    from followup.probes import add_typos
    audit, old = R.Audit(), A.RAW
    shared = [p.relative_to(old) for p in old.rglob("*") if p.is_file()]
    changed = sorted(str(p) for p in shared if not (RAW / p).exists() or (RAW / p).read_bytes() != (old / p).read_bytes())
    summary = ["FOLLOWUP_REPORT.md", "environment.json", "followup_results.json", "run_log.txt", "status.json", "work/data_report.json"]
    audit.add("raw: every earlier run file is byte-identical in the new download; only the session summaries differ", changed == summary, f"{len(shared) - len(changed)} identical files")
    jobs = [(a, s, "dev883") for a in QUANT for s in SEEDS] + [(a, s, "dev200_typo") for a in TYPO for s in runs_of(a)]
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(A.audit_run, [folder(a, s) for a, s, _ in jobs], [p for *_, p in jobs]))
        paths = [folder(a, s) / "eval" / p / "traces.jsonl" for a, s, p in jobs] + [folder(a, s) / "eval/dev883/traces.jsonl" for a in ("B1_full", "B1_size_matched") for s in SEEDS]
        copied = {f"{p.parts[-5]}:{p.parts[-4].replace('seed_', '')}:{p.parts[-2]}": v for p, v in zip(paths, pool.map(copies_question, paths))}
    by = dict(zip(jobs, found))
    problems = [f"{j}: {p}" for j, r in by.items() for p in r["problems"]]
    audit.add("raw: 6 quantized and 13 typo runs: answers, correctness, calculator hits and results re-derived from the traces; metrics.json follows from the scores", len(by) == 19 and not problems, problems[:10] or f"{sum(r['calculations'] for r in found)} calculate() calls")
    clean = {t["id"]: t for t in read_jsonl(folder("B1_full", "42") / "eval/dev883/traces.jsonl")}
    same_prompt = {a: {r["prompts"] for (b, _, p), r in by.items() if (b == a)} for a in (*QUANT, *TYPO)}
    audit.add("raw: quantized runs saw the same 883 questions and prompt as every other arm; typo runs share one set of 200",
              all(len(r["codes"]) == (883 if j[2] == "dev883" else 200) for j, r in by.items()) and same_prompt["A1_Q8_0"] == same_prompt["A1_Q4_K_M"] == {A.audit_run(folder("B1_full", "42"))["prompts"]}
              and len(set.union(*[same_prompt[a] for a in TYPO])) == 1)
    typo = read_jsonl(folder("A1", "42") / "eval/dev200_typo/traces.jsonl")
    edits = [question(t) != question(clean[t["id"]]) for t in typo]
    audit.add("raw: the typo questions are the clean ones passed through the pinned typo function", all(question(t) == add_typos(question(clean[t["id"]]), 0.2, 42, t["id"]) for t in typo), f"{sum(edits)} of 200 questions changed")
    confidence = {(a, s): read_jsonl(folder(a, s) / "calibration/confidence.jsonl") for a in CONF for s in SEEDS}
    scores = {(a, s): {r["id"]: r for r in read_jsonl(folder(a, s) / "eval/dev883/scores.jsonl")} for a in CONF[2:] for s in SEEDS}
    audit.add("raw: correctness in the confidence files equals the scores of both B1 arms", all((r["correct"], r["answered"]) == (scores[k][r["id"]]["correct_strict"], scores[k][r["id"]]["status"] == "answered") for k in scores for r in confidence[k]))
    logs = sorted((RAW / "logs").glob("*.log"))
    texts = {p.name: p.read_text(encoding="utf-8", errors="replace") for p in logs}
    bad = [n for n, text in texts.items() if "Traceback" in text or (n.startswith("server") and "truncated = 1" in text)]
    audit.add("raw: no job log contains a traceback; llama.cpp never truncated a prompt or an answer to fit its context", logs and not bad, bad or f"{len(logs)} logs")
    OUT.mkdir(parents=True, exist_ok=True)
    X._write_json(OUT / "raw_audit.json", {"ok": all(c["ok"] for c in audit.checks), "checks": audit.checks, "typo_questions_changed": sum(edits), "first_query_copies_question": copied,
                                           "quantized_missing_answers": {f"{a}:{s}": by[a, s, "dev883"]["diagnosis"]["patterns"] for a in QUANT for s in SEEDS},
                                           "quantized_repeats_a_call": {f"{a}:{s}": round(by[a, s, "dev883"]["behaviour"]["repeated"][1] / 883, 4) for a in QUANT for s in SEEDS}})
    header = ["id", *[f"flags:{a}:{s}" for a in QUANT for s in SEEDS], *[f"typo:{a}:{s}" for a in TYPO for s in runs_of(a)], *[f"{k}:{a}:{s}" for a in CONF for s in SEEDS for k in ("correct", "confidence")]]
    rows = {k: {r["id"]: r for r in v} for k, v in confidence.items()}
    with open(OUT / "per_question.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for i in sorted(clean):
            writer.writerow([i, *[int(by[a, s, "dev883"]["codes"][i]) for a in QUANT for s in SEEDS], *[(lambda c: "" if c is None else int(c))(by[a, s, "dev200_typo"]["codes"].get(i)) for a in TYPO for s in runs_of(a)],
                             *[v for a in CONF for s in SEEDS for r in [rows[a, s][i]] for v in (int(r["correct"]), "" if r["confidence"] is None else repr(r["confidence"]))]])


# ---------------------------------------------------------------- committed files only
@functools.lru_cache(maxsize=None)
def table():
    """{(kind, arm, seed): {question id: text}}; empty cells are left out. An empty confidence means no answer."""
    out = {}
    with open(OUT / "per_question.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            qid = row.pop("id")
            for column, value in row.items():
                if value != "":
                    out.setdefault(tuple(column.split(":")), {})[qid] = value
    return out


def confidence_rows(arm, seed):
    known = table()["confidence", arm, seed]
    return [{"id": i, "answered": i in known, "correct": c == "1", "confidence": float(known[i]) if i in known else None} for i, c in table()["correct", arm, seed].items()]


def flags(arm, outcome="correct", typo=False):
    """{seed: {question id: bool}} on the 883 questions, or on the 200 with typos."""
    kind = "typo" if typo else "flags"
    if (kind, arm, runs_of(arm)[0]) in table():
        return {s: {i: bool(int(c) & A.FLAG[outcome]) for i, c in table()[kind, arm, s].items()} for s in runs_of(arm)}
    if arm in ("A1", "B2"):
        return {s: {r["id"]: r[outcome] for r in confidence_rows(arm, s)} for s in SEEDS}
    return {s: {i: bool(c & A.FLAG[outcome]) for i, c in codes.items()} for s, codes in A.outcomes()[arm].items()}


def compare(pairs, n_boot):
    """[(name_a, flags_a, name_b, flags_b, metric)] -> project comparisons, one Holm correction over all of them."""
    rows = [S.compare_arms(fa, fb, a, b, m, 40, 0, trained_a=not a.startswith("A0"), trained_b=not b.startswith("A0")) for a, fa, b, fb, m in pairs]
    averaged = [(S.seed_average([fa[s] for s in sorted(fa)]), S.seed_average([fb[s] for s in sorted(fb)])) for _, fa, _, fb, _ in pairs]
    for row, interval in zip(rows, A.shared_bootstrap(averaged, n_boot)):
        row["seed_averaged_difference_b_minus_a"] = interval
    return S.apply_family_correction(rows)


def recompute_accuracy(result, n_boot):
    """Every planned accuracy comparison that has per-question scores: interval and sign tests must equal the Kaggle values."""
    planned = [c for f in result["families"].values() for c in f["comparisons"] if c["metric"] == "correct_strict"]
    again = compare([(c["arm_a"], flags(c["arm_a"]), c["arm_b"], flags(c["arm_b"]), c["metric"]) for c in planned], n_boot)
    different = [f"{c['arm_b']} - {c['arm_a']}" for c, d in zip(planned, again) if c["seed_averaged_difference_b_minus_a"] != d["seed_averaged_difference_b_minus_a"]
                 or [(r["only_a"], r["only_b"], r["p_sign"]) for r in c["per_seed"]] != [(r["only_a"], r["only_b"], r["p_sign"]) for r in d["per_seed"]]]
    return len(planned), different


def typo_analysis(n_boot):
    """Typos against clean on the same 200 questions. Exploratory: no such test was planned."""
    ids = set(table()["typo", "A1", "42"])
    clean = {a: {s: {i: v for i, v in f.items() if i in ids} for s, f in flags(a).items()} for a in TYPO}
    dirty = {a: flags(a, typo=True) for a in TYPO}
    pairs = [(f"{a} clean", clean[a], f"{a} typo", dirty[a], "correct_strict") for a in CONF] + [("B1_full typo", dirty["B1_full"], "A1 typo", dirty["A1"], "correct_strict"), ("B1_size_matched typo", dirty["B1_size_matched"], "A1 typo", dirty["A1"], "correct_strict")]
    average = lambda f: S.seed_average([f[s] for s in sorted(f)])          # noqa: E731
    change = {a: (lambda c, d: {i: d[i] - c[i] for i in ids})(average(clean[a]), average(dirty[a])) for a in CONF}
    others = CONF[1:]
    extra = A.shared_bootstrap([(change[a], change["A1"]) for a in others], n_boot)
    return compare(pairs, n_boot), dict(zip(others, extra)), {a: {s: round(sum(f.values()) / len(f), 4) for s, f in clean[a].items()} for a in TYPO}


def quantization_extra(n_boot):
    rows = compare([("A1_Q8_0", flags("A1_Q8_0"), "A1_Q4_K_M", flags("A1_Q4_K_M"), "correct_strict"), ("A1", flags("A1", "answered"), "A1_Q8_0", flags("A1_Q8_0", "answered"), "answered"),
                    ("A1", flags("A1", "answered"), "A1_Q4_K_M", flags("A1_Q4_K_M", "answered"), "answered")], n_boot)
    differ = lambda f, g: sum(f[i] != g[i] for i in f)          # noqa: E731
    a1 = flags("A1")
    return rows, {"A1 seed vs A1 seed": [differ(a1[s], a1[t]) for s, t in (("42", "123"), ("42", "456"), ("123", "456"))], **{f"{q} vs A1, same seed": [differ(a1[s], flags(q)[s]) for s in SEEDS] for q in QUANT}}


def selective(n_boot=2000, levels=(0.2, 0.5)):
    """AUROC among answered questions, and accuracy at fixed coverage with a paired bootstrap over questions (exploratory)."""
    import math
    out, ranked, ids = {}, {}, sorted(table()["correct", "A1", "42"])
    place = {i: k for k, i in enumerate(ids)}
    for arm in CONF:
        areas = []
        for s in SEEDS:
            rows = confidence_rows(arm, s)
            right, wrong = [[r["confidence"] for r in rows if r["answered"] and r["correct"] == c] for c in (True, False)]
            areas.append(round(sum((p > q) + 0.5 * (p == q) for p in right for q in wrong) / len(right) / len(wrong), 4))
            ranked[arm, s] = [(place[r["id"]], r["correct"]) for r in sorted(rows, key=lambda r: -(r["confidence"] if r["answered"] else -1.0))]
        out[arm] = {"auroc_answered": dict(zip(SEEDS, areas)), "mean_confidence_answered": round(statistics.mean(r["confidence"] for s in SEEDS for r in confidence_rows(arm, s) if r["answered"]), 4),
                    "accuracy_answered": round(statistics.mean(statistics.mean(r["correct"] for r in confidence_rows(arm, s) if r["answered"]) for s in SEEDS), 4)}

    def accuracy_at(order, counts):
        limits, seen, right, k, found = [math.ceil(c * len(ids)) for c in levels], 0, 0, 0, []
        for i, correct in order:
            take = counts[i]
            while k < len(limits) and seen + take >= limits[k]:
                found.append((right + correct * (limits[k] - seen)) / limits[k])
                k += 1
            if k == len(limits):
                break
            seen, right = seen + take, right + correct * take
        return found

    def values(counts):
        return {a: [statistics.fmean(v) for v in zip(*[accuracy_at(ranked[a, s], counts) for s in SEEDS])] for a in CONF}
    point, rng, boots = values([1] * len(ids)), random.Random(0), {}
    for _ in range(n_boot):
        counts = [0] * len(ids)
        for i in rng.choices(range(len(ids)), k=len(ids)):
            counts[i] += 1
        v = values(counts)
        for other in CONF[1:]:
            for k, level in enumerate(levels):
                boots.setdefault((other, level), []).append(v["A1"][k] - v[other][k])
    out["a1_minus_other"] = {}
    for (other, level), b in boots.items():
        b.sort()
        out["a1_minus_other"].setdefault(other, {})[str(level)] = {"difference": round(point["A1"][levels.index(level)] - point[other][levels.index(level)], 4), "ci_low": round(b[int(0.025 * n_boot)], 4), "ci_high": round(b[int(0.975 * n_boot) - 1], 4)}
    return out


def run_audit(n_boot=10000):
    from followup.probes import calibration_metrics
    result, status, env, raw = read_json(RAW / "followup_results.json"), read_json(RAW / "status.json"), read_json(RAW / "environment.json"), read_json(OUT / "raw_audit.json")
    previous, arms, audit = read_json(A.RAW / "followup_results.json"), result["arms"]["1.5b"], R.Audit()
    audit.checks += raw["checks"]
    audit.add("Q8 and Q4: seeds 42, 123, 456, each on 883 questions", all(sorted(arms[a]["seeds"], key=int) == list(SEEDS) and arms[a]["n_questions"] == [883] for a in QUANT))
    R.audit_block(audit, {"arms": arms, "comparisons": result["families"]["quantization"]["comparisons"]}, "quantization", 883)
    audit.add("all arms, comparisons, probes and the diagnosis of the ablation download are unchanged",
              all(arms[a] == v for a, v in previous["arms"]["1.5b"].items()) and all(result[k] == previous[k] for k in ("probes", "diagnosis")) and all(result["families"][f] == v for f, v in previous["families"].items() if f != "quantization"))
    rate = lambda f: round(sum(f.values()) / len(f), 4)          # noqa: E731
    audit.add("per_question.csv reproduces accuracy, verified and answered rates of the quantized runs, and accuracy and answered rates of A1 and B2",
              all(rate(flags(a, o)[s]) == arms[a]["metrics"][k]["per_seed"][s] for a in (*QUANT, "A1", "B2") for o, k in (("correct", ACC), ("answered", ANS), ("verified", VER)) if a in QUANT or o != "verified" for s in SEEDS))
    audit.add("unanswered questions of A1 and B2 in the confidence files are the ones in the diagnosis", all({i for i, v in flags(a, "answered")[s].items() if not v} == set(result["diagnosis"][a]["seeds"][s]["unanswered_ids"]) for a in ("A1", "B2") for s in SEEDS))
    n, different = recompute_accuracy(result, n_boot)
    audit.add("every planned accuracy comparison recomputed from per-question scores: bootstrap intervals and sign tests identical, including those with A1 and B2", n == 17 and not different, different or f"{n} comparisons")
    audit.add("calibration metrics of all 12 runs recomputed from the per-question confidence", all(calibration_metrics(confidence_rows(a, s)) == result["calibration"][a][s] == read_json(folder(a, s) / "calibration/metrics.json") for a in CONF for s in SEEDS))
    typo, versus, clean = typo_analysis(n_boot)
    audit.add("clean and typo accuracy of all 13 runs recomputed", all(result["robustness"][a][s] == {"clean": clean[a][s], "typo": rate(flags(a, typo=True)[s])} for a in TYPO for s in runs_of(a)))
    sizes = result["quantization"]
    audit.add("quantized files: six distinct files, same size for the same type", len({v["sha256"] for v in sizes.values()}) == 6 and len({(v["type"], v["file_bytes"]) for v in sizes.values()}) == 2)
    wanted = {f"quant-1.5b-A1-seed{s}-dev883" for s in SEEDS} | {f"calibrate-1.5b-{a}-seed{s}" for a in CONF for s in SEEDS} | {f"eval-1.5b-{a}-{s if s == 'baseline' else 'seed' + s}-dev200_typo" for a in TYPO for s in runs_of(a)}
    wanted |= {"eval-1.5b-A0_fewshot-baseline-dev883"} | {f"eval-1.5b-{a}-seed{s}-dev883" for a in CONF[2:] for s in SEEDS}
    audit.add("status.json: all 35 jobs finished, none failed", set(status) <= {"finished", "already done"} and {j for v in status.values() for j in v} == wanted)
    sealed = env["sealed_test_access"]
    audit.add("sealed test: no evaluation read, no violation, file unchanged", sealed["final_evaluation_reads"] == 0 and not sealed["violations"] and sealed["file_hash_stable"], sealed["by_purpose"])
    extra, disagreement = quantization_extra(n_boot)
    return {"ok": all(c["ok"] for c in audit.checks), "n_checks": len(audit.checks), "checks": audit.checks,
            "exploratory": {"typo": typo, "typo_change_a1_minus_other": versus, "quantization": extra, "questions_with_different_correctness": disagreement, "selective_answering": selective(min(n_boot, 2000))},
            "not_verifiable_here": ["verified-trajectory intervals with A1 or B2 (those flags are not here)", "that the quantized and typo runs used A1's and B2's released adapters (their hashes are on Kaggle)", "the confidence values themselves (they need the models)"]}


def write_tables(audit):
    result = read_json(RAW / "followup_results.json")
    arms, seeds = result["arms"]["1.5b"], lambda values: [values.get(s, "") for s in SEEDS]          # noqa: E731

    def write(name, rows):
        with open(OUT / name, "w", newline="") as handle:
            csv.writer(handle, lineterminator="\n").writerows(rows)

    row = lambda c: [c["arm_a"], c["arm_b"], c["metric"], *[c["seed_averaged_difference_b_minus_a"][k] for k in ("mean_diff", "ci_low", "ci_high")],          # noqa: E731
                     *[next(r["p_holm_family"] for r in c["per_seed"] if r["seed_b"] == s) for s in SEEDS], c["evidence"]["label"]]
    e = audit["exploratory"]
    write("reliability_comparisons.csv", [["family", "reference", "arm", "metric", "difference", "ci_low", "ci_high", "p_holm_42", "p_holm_123", "p_holm_456", "evidence"],
                                          *[["quantization (planned)", *row(c)] for c in result["families"]["quantization"]["comparisons"]], *[["quantization (exploratory)", *row(c)] for c in e["quantization"]], *[["typos (exploratory)", *row(c)] for c in e["typo"]]])
    lines = [["experiment", "arm", "metric", "mean", *[f"seed_{s}" for s in SEEDS]]]
    add = lambda kind, arm, metric, v: lines.append([kind, arm, metric, round(statistics.mean(v.values()), 4), *seeds(v)])          # noqa: E731
    for a in ("A1", *QUANT):
        for m in (ACC, VER, ANS, "tool_use.mean_calls_per_question", "tool_use.mean_retrieval_operand_coverage"):
            add("quantization", a, m, arms[a]["metrics"][m]["per_seed"])
    for a in TYPO:
        for m in ("clean", "typo"):
            add("typos", a, f"accuracy_{m}", {s: v[m] for s, v in result["robustness"][a].items()})
    for a in CONF:
        c = result["calibration"][a]
        for m in ("ece", "brier", "aurc"):
            add("confidence", a, m, {s: v[m] for s, v in c.items()})
        for level in ("0.2", "0.5", "0.8", "1.0"):
            add("confidence", a, f"accuracy_at_{level}", {s: v["accuracy_at_coverage"][level] for s, v in c.items()})
        add("confidence", a, "auroc_answered", e["selective_answering"][a]["auroc_answered"])
    write("reliability_summary.csv", lines)


def redact_log():
    text = (RAW / "run_log.txt").read_text(encoding="utf-8")
    (OUT / "run_log_redacted.txt").write_text(re.sub(r"(/kaggle/input/notebooks/)[^/]+/", r"\1<account>/", text), encoding="utf-8")


# ---------------------------------------------------------------- figures
def build_figures(audit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED, GRID, GREY = F.BLUE, F.ORANGE, F.INK, F.MUTED, F.GRID, F.GREY
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
    result = read_json(RAW / "followup_results.json")
    arms, names = result["arms"]["1.5b"], {"A1": "A1", "B2": "B2", "B1_full": "B1 full (human)", "B1_size_matched": "B1 size-matched (human)", "A0_fewshot": "A0 few-shot", "A1_Q8_0": "8-bit (Q8_0)", "A1_Q4_K_M": "4-bit (Q4_K_M)"}
    (OUT / "figures").mkdir(parents=True, exist_ok=True)

    def save(fig, name, title):
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / name, metadata={"Software": None}, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = [2 * k for k in range(1, 51)]
    for arm, color, style in (("A1", BLUE, "-"), ("B2", BLUE, (0, (4, 2))), ("B1_full", ORANGE, "-"), ("B1_size_matched", ORANGE, (0, (4, 2)))):
        curves = [r["risk_curve"] for r in result["calibration"][arm].values()]
        ax.plot(x, [100 * (1 - statistics.mean(v)) for v in zip(*curves)], color=color, ls=style, lw=2, label=names[arm])
    ax.set(xlim=(0, 100), ylim=(0, 85), xlabel="questions kept, most confident first, % of 883", ylabel="accuracy on them, % (mean of 3 seeds)")
    ax.legend(frameon=False, ncols=2, loc="lower left")
    save(fig, "risk_coverage.png", "Confidence separates right from wrong for A1 and B2, hardly for the human-data arms")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    for y, arm in enumerate(TYPO):
        clean, dirty = [[100 * v[k] for v in result["robustness"][arm].values()] for k in ("clean", "typo")]
        a, b = statistics.mean(clean), statistics.mean(dirty)
        ax.plot([a, b], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([a], [y], s=48, color=GREY, zorder=2, label="clean" if not y else None)
        ax.scatter([b], [y], s=48, color=BLUE, zorder=3, label="with typos" if not y else None)
        ax.text(max(a, b) + 1, y, f"{b - a:+.1f}", va="center", color=MUTED, fontsize=9)
    ax.set_yticks(range(len(TYPO)), [names[a] for a in TYPO])
    ax.invert_yaxis()
    ax.set(xlim=(0, 48), xlabel="strict accuracy, % of 200 questions (mean of seeds)")
    ax.legend(frameon=False, loc="lower left")
    save(fig, "typos.png", "Typos cost the human-data arms more than A1 (exploratory)")

    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), sharey=True)
    for ax, (key, title) in zip(axes, ((ACC, "Strict accuracy, %"), (ANS, "Questions answered, %"))):
        for y, arm in enumerate(("A1", *QUANT)):
            stat = arms[arm]["metrics"][key]
            values = [100 * v for v in stat["per_seed"].values()]
            ax.barh(y, 100 * stat["mean"], height=0.55, color=GREY if arm == "A1" else BLUE)
            ax.scatter(values, [y] * 3, s=13, color=INK, zorder=3)
            ax.text(max(values) + 1, y, f"{statistics.mean(values):.1f}", va="center", color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("883 dev questions; bar = mean, dots = seeds")
    axes[0].set_xlim(0, 55)
    axes[1].set_xlim(0, 110)
    axes[0].set_yticks(range(3), ["A1, 16-bit (Transformers)", *[f"{names[q]}, llama.cpp" for q in QUANT]])
    axes[0].invert_yaxis()
    save(fig, "quantization.png", "Quantized A1 scores lower; the software also changed, so the cause is not isolated")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", action="store_true", help="re-audit the raw traces first")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    if args.raw:
        run_raw_audit()
        redact_log()
        table.cache_clear()
    audit = run_audit()
    X._write_json(OUT / "reliability_audit.json", audit)
    write_tables(audit)
    if args.figures:
        build_figures(audit)
    print(f"audit: {sum(c['ok'] for c in audit['checks'])}/{audit['n_checks']} checks pass")
    for c in audit["checks"]:
        if not c["ok"]:
            print("FAIL", c["check"], c["detail"])
    return 0 if audit["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
