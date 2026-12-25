"""B2 orchestration: arm registration, training/evaluation runners, resume, analysis and report.

Nothing here modifies the A1 modules. ``register_b2_arm`` adds "B2" to the runtime arm registry so the A1 run-directory,
parity-audit, collection and statistics helpers work unchanged for B2.
"""

import functools
import json
import os
import shutil
import time
from pathlib import Path

from a1 import experiments as X
from a1 import stats as S
from a1.assemble import config_hash
from a1.eval_harness import aggregate
from a1.finqa_data import read_jsonl

B2_ARM = {"trained": True, "train": "b2_train", "val": "b2_val",
          "description": "A1 + SmartAD-style student-aware trajectory selection (min untrained-student NLL of K) + segment-weighted loss (1:1.5:2)"}
PRIMARY_COMPARISON = ("A1", "B2")
DEV200_COMPARISONS = (("A1", "B2"), ("A0_zeroshot", "B2"), ("A0_fewshot", "B2"), ("B1_size_matched", "B2"), ("B1_full", "B2"))
METRICS = ("correct_strict", "trajectory_verified")


def register_b2_arm():
    X.ARMS["B2"] = dict(B2_ARM)
    return X.ARMS["B2"]




def write_json(path, payload):
    X._write_json(path, payload)


def loss_config(cfg):
    b2 = cfg["b2"]
    return {"weights": dict(b2["segment_weights"]), "weighted_layers": list(b2["weight_layers"])}


# ------------------------------------------------------------------ training
def run_train_b2(cfg, seed, runs_root, data_dir, train_fn=None, hf_token=None, log=print, keep_checkpoints=False, extra_provenance=None):
    """Train (or resume) one B2 run in its own directory. Never overwrites a run made with a different configuration."""
    register_b2_arm()
    spec = X.ARMS["B2"]
    train_path, val_path = Path(data_dir) / f"{spec['train']}.jsonl", Path(data_dir) / f"{spec['val']}.jsonl"
    train_examples, val_examples = read_jsonl(train_path), read_jsonl(val_path)
    stale = X.check_protocol_consistency(train_examples + val_examples)
    if stale:
        raise AssertionError(f"B2: {len(stale)} examples were built under a different prompt/tool protocol")
    config = X.build_run_config(cfg, "B2", seed, train_path, val_path, len(train_examples), len(val_examples))
    config["b2"] = {"k": cfg["b2"]["k"], "loss": loss_config(cfg), "loss_normalisation": cfg["b2"]["loss_normalisation"],
                    "reuse_a1_trajectory_as_candidate": cfg["b2"]["reuse_a1_trajectory_as_candidate"]}
    path = X.claim_run(runs_root, "B2", seed, config)
    digest = config_hash(config)
    result_path = path / "train_result.json"
    if X.stage_done(path, "train", digest) and (path / "adapter_final").exists() and result_path.exists():
        log(f"[B2 seed {seed}] already trained for this configuration; skipping")
        return json.loads(result_path.read_text())
    if train_fn is None:
        from a1.b2_train import train_b2
        train_fn = functools.partial(train_b2, loss_cfg=loss_config(cfg))
    log(f"[B2 seed {seed}] training: {len(train_examples)} train / {len(val_examples)} val examples; loss weights {loss_config(cfg)['weights']}")
    result = train_fn(config["training"], train_examples, val_examples, str(path), digest, hf_token, log)
    if result["status"] != "completed":
        return result
    result["digest"] = digest
    write_json(result_path, result)
    X.mark_stage(path, "train", digest, {"n_train": result["n_train"], "total_steps": result["total_steps"]})
    adapter = path / "adapter_final" / "adapter_model.safetensors"
    write_json(path / "provenance.json", {
        "arm": "B2", "seed": seed, "student": cfg["student"]["name"], "config_digest": digest, "protocol_digest": X.protocol_digest(),
        "adapter_sha256": X.sha256_file(adapter) if adapter.exists() else None,
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra_provenance or {})})
    if not keep_checkpoints:
        shutil.rmtree(path / "checkpoints", ignore_errors=True)
    return result


# ------------------------------------------------------------------ evaluation (identical code path for A1 and B2)
def run_eval_adapter(cfg, arm, seed, runs_root, preset, dev_records, adapter_dir, load_model_fn=None, generate_factory=None,
                     render_factory=None, hf_token=None, log=print, release_fn=None):
    """Evaluate the adapter at ``adapter_dir`` (it may live in a read-only Kaggle input) on ``dev_records``.

    Used for BOTH B2 (its own adapter) and A1 (the original A1 adapter from the input), so the two arms go through exactly
    the same chunked, resumable, scored-from-traces code as the A1 notebook's evaluation. Results go to this run's directory.
    """
    register_b2_arm()
    adapter_file = Path(adapter_dir) / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"{arm} seed {seed}: no adapter at {adapter_dir}")
    path = X.run_dir(runs_root, arm, seed)
    adapter_sha = X.sha256_file(adapter_file)
    digest = X.eval_digest([r["id"] for r in dev_records], cfg["evaluation"], arm,
                           {"adapter": adapter_sha, "fewshot": [], "student": cfg["student"]["name"]})
    out_dir = path / "eval" / preset
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and json.loads(metrics_path.read_text()).get("eval_digest") == digest:
        log(f"[{arm} seed {seed}] evaluation '{preset}' already complete; loading")
        scores = [json.loads(line) for line in open(out_dir / "scores.jsonl", encoding="utf-8") if line.strip()]
        return json.loads(metrics_path.read_text()), scores
    if load_model_fn is None:
        from a1.train import load_for_eval as load_model_fn
    if generate_factory is None:
        from a1.eval_harness import make_hf_generate_fn as generate_factory
    if render_factory is None:
        from a1.eval_harness import render_prompt_factory as render_factory
    model, tokenizer = load_model_fn(cfg["student"]["name"], str(adapter_dir), hf_token)
    try:
        generate = generate_factory(model, tokenizer, cfg["evaluation"]["max_new_tokens"], cfg["evaluation"]["batch_size"])
        label = f"{arm}/seed_{seed}"
        metrics, scores = X.evaluate_chunked(
            label, generate, render_factory(tokenizer), dev_records, cfg["evaluation"], out_dir, digest,
            chunk_size=cfg["evaluation"]["chunk_size"], prefix_messages=None,
            progress=lambda done, total: log(f"  [{label}] {done}/{total} questions"))
    finally:
        del model
        if release_fn:
            release_fn()
    X.mark_stage(path, f"eval_{preset}", digest, {"n_questions": len(dev_records), "adapter_sha256": adapter_sha})
    return metrics, scores


def mirror_a1_records(a1_root, runs_root, seeds):
    """Copy the small A1 run records (config, train result, provenance, log) into the B2 output so it is self-contained.

    The adapters are NOT copied (they stay in the read-only input). Existing files are never overwritten.
    """
    copied = []
    for seed in seeds:
        source = Path(a1_root) / "runs" / "A1" / f"seed_{seed}"
        target = X.run_dir(runs_root, "A1", seed)
        target.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "train_result.json", "provenance.json", "train_log.jsonl"):
            if (source / name).exists() and not (target / name).exists():
                shutil.copy2(source / name, target / name)
                copied.append(str(target / name))
    return copied


# ------------------------------------------------------------------ resume across sessions
def restore_prior_b2(prior_roots, out_root):
    """Copy files from earlier B2 sessions' outputs (attached as inputs) into this session's output (never overwrites)."""
    restored = []
    for root in prior_roots:
        for dirpath, _, files in os.walk(root):
            for name in files:
                src = os.path.join(dirpath, name)
                dst = os.path.join(out_root, os.path.relpath(src, root))
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(src, dst)
                    restored.append(dst)
    return restored


# ------------------------------------------------------------------ analysis
def restrict_results(results, ids):
    """Restrict every run's scores to ``ids`` and recompute its aggregate metrics (same harness aggregation)."""
    ids = set(ids)
    out = {}
    for arm, runs in results.items():
        out[arm] = {}
        for label, run in runs.items():
            scores = [s for s in run["scores"] if s["id"] in ids]
            if not scores:
                continue
            metrics = json.loads(json.dumps(aggregate(scores)))
            metrics["arm"] = arm
            out[arm][label] = {**run, "scores": scores, "metrics": metrics}
        if not out[arm]:
            del out[arm]
    return out


def analyze_family(results, comparisons, metrics=METRICS, n_boot=10000, seed=0):
    """Arm summaries plus paired comparisons, with ONE Holm correction across the whole family (comparisons x metrics)."""
    register_b2_arm()
    present = [c for c in comparisons if c[0] in results and c[1] in results]
    base = X.analyze(results, comparisons=tuple(present) if present else ((next(iter(results)), next(iter(results))),), n_boot=10, seed=seed)
    family = []
    for metric in metrics:
        for a, b in present:
            family.append(S.compare_arms({k: {s["id"]: bool(s[metric]) for s in v["scores"]} for k, v in results[a].items()},
                                         {k: {s["id"]: bool(s[metric]) for s in v["scores"]} for k, v in results[b].items()},
                                         a, b, metric, n_boot, seed, trained_a=X.ARMS[a]["trained"], trained_b=X.ARMS[b]["trained"]))
    base["comparisons"] = S.apply_family_correction(family)
    base["notes"] = [f"comparison skipped (arm missing): {c}" for c in comparisons if c not in present]
    base["family_correction"] = f"Holm across all {sum(len(c['per_seed']) for c in family)} per-seed tests of {len(family)} comparisons x metrics"
    return base


def score_agreement(scores_a, scores_b, metric="correct_strict"):
    """Fraction of common questions on which two evaluations of the same adapter agree (determinism / harness check)."""
    a, b = {s["id"]: bool(s[metric]) for s in scores_a}, {s["id"]: bool(s[metric]) for s in scores_b}
    common = sorted(set(a) & set(b))
    return {"n_common": len(common), "agreement": round(sum(a[i] == b[i] for i in common) / len(common), 4) if common else None,
            "only_first_correct": sum(a[i] and not b[i] for i in common), "only_second_correct": sum(b[i] and not a[i] for i in common)}


# ------------------------------------------------------------------ report
def _fmt(stat):
    if stat is None or stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.3f}" + (f" ± {stat['std']:.3f}" if stat.get("std") is not None else "")


def _table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


ROWS = [("accuracy.all_dev_strict", "accuracy, strict (all questions)"), ("accuracy.label_clean_strict", "accuracy, strict (label-clean)"),
        ("tool_use.fully_verified_trajectory_rate", "fully verified trajectory"), ("tool_use.tool_selection_ok_rate", "used both tools"),
        ("tool_use.answered_rate", "answered within turn limit"), ("tool_use.calc_result_matches_gold_rate", "calculate result matches gold"),
        ("tool_use.mean_retrieval_operand_coverage", "retrieval operand coverage"), ("tool_use.mean_calls_per_question", "mean tool calls per question")]


def _comparison_block(c):
    d = c["seed_averaged_difference_b_minus_a"]
    lines = [f"### {c['arm_a']} → {c['arm_b']} — {c['metric']}",
             f"- n = {c['n_questions']} questions; seeds {c['n_seeds']['a']} vs {c['n_seeds']['b']}; accuracy (mean ± std over seeds): "
             f"{c['arm_a']} {c['accuracy_a_mean_std']}, {c['arm_b']} {c['accuracy_b_mean_std']}.",
             f"- Seed-averaged difference ({c['arm_b']} − {c['arm_a']}): **{d['mean_diff']}** (paired bootstrap over questions, 95% CI [{d['ci_low']}, {d['ci_high']}]; conditional on the seeds run).",
             "- Per-seed exact sign tests: " + "; ".join(
                 f"seed {r['seed_a']}|{r['seed_b']}: {c['arm_b']}-only {r['only_b']}, {c['arm_a']}-only {r['only_a']}, "
                 f"p={'<1e-6' if r['p_sign'] < 1e-6 else r['p_sign']}, Holm p={'<1e-6' if r['p_holm_family'] < 1e-6 else r['p_holm_family']}"
                 for r in c["per_seed"]),
             f"- **Evidence: {c['evidence']['label']}.** " + "; ".join(c["evidence"]["reasons"]) + ".", ""]
    return lines


def render_b2_report(analysis883, analysis200, context):
    arms = analysis883["arms"]
    lines = ["# B2 (SmartAD-style) Report (auto-generated)", "",
             f"Generated {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} from measured outputs only. Arms/seeds that did not run are listed as NOT RUN.", "",
             "## 1. What was run",
             f"- Evaluation: **{context.get('preset', 'dev883')}** (identical question ids for A1 and B2; A1 re-evaluated from its original adapters with the same harness).",
             "- Completed on this preset: " + ("; ".join(f"{a}: seeds {', '.join(e['seeds'])}" for a, e in arms.items()) or "nothing") + ".",
             f"- Seeds requested: {', '.join(map(str, context.get('seeds_requested', [])))}. Sealed test split: **unopened**.", "",
             "## 2. B2 design implemented",
             f"- K = {context.get('k')} teacher attempts per question: attempt 0 = A1's verified trajectory (reused, temperature {context.get('a1_temperature')}), attempts 1..K-1 new at temperature 1.0 with per-sample seeds.",
             "- Selection: lowest macro-averaged per-turn mean token NLL under the UNTRAINED student among verified candidates (ties: smaller k).",
             "- Loss: weights reason 1 / action 1.5 / final 2 on tool trajectories only (final = whole last assistant message); A1's batch token-weighted averaging; all other data and the recipe identical to A1.", ""]
    for key, text in context.get("design_facts", {}).items():
        lines.append(f"- {key}: {text}")
    lines += ["", "## 3. Candidate sampling and selection", ""]
    for key, value in context.get("selection", {}).items():
        lines.append(f"- {key}: {value}")
    lines += ["", f"## 4. Results on {context.get('preset', 'dev883')} (mean ± sample std across training seeds)", ""]
    if arms:
        lines.append(_table(["metric"] + list(arms), [[label] + [_fmt(arms[a]["metrics"].get(key)) for a in arms] for key, label in ROWS]))
        lines += ["", "Accuracy and tool-use success are separate rows by design. Per-seed values are in `b2_results.json`.", "",
                  "### Failure taxonomy (mean questions per category; mutually exclusive)", ""]
        cats = list(next(iter(arms.values()))["failure_taxonomy_mean"])
        lines.append(_table(["category"] + list(arms), [[c] + [arms[a]["failure_taxonomy_mean"].get(c, "n/a") for a in arms] for c in cats]))
    else:
        lines.append("No completed evaluations.")
    lines += ["", "## 5. Paired comparisons", "", f"Multiple-testing correction: {analysis883.get('family_correction', 'n/a')}.", ""]
    for c in analysis883["comparisons"]:
        lines += _comparison_block(c)
    if not analysis883["comparisons"]:
        lines.append("No comparison could be computed.")
    lines += [f"- Note: {n}" for n in analysis883.get("notes", [])]
    if analysis200 and analysis200["arms"]:
        lines += ["", "## 6. Secondary: the 200-question subset (all arms, existing A1-run scores reused)", "",
                  "B2 is restricted to the same 200 dev questions A1/A0/B1 were evaluated on; A0 and B1 scores are the original ones from the A1 notebook output.", ""]
        arms200 = analysis200["arms"]
        lines.append(_table(["metric"] + list(arms200), [[label] + [_fmt(arms200[a]["metrics"].get(key)) for a in arms200] for key, label in ROWS[:5]]))
        lines.append("")
        for c in analysis200["comparisons"]:
            lines += _comparison_block(c)
    lines += ["", "## 7. Consistency checks", ""]
    for key, value in context.get("consistency", {}).items():
        lines.append(f"- {key}: {value}")
    lines += ["", "## 8. Limitations", ""]
    limits = ["Questions with a single verified candidate (only A1's) are unchanged by selection; the effect of selection is bounded by how many questions have several candidates.",
              "The 300 questions are those where A1's attempt verified, so the new attempts are drawn on a favourable subset of questions.",
              "Candidate 0 was sampled at temperature 0.6, candidates 1..K-1 at 1.0 (documented departure from SmartAD's uniform temperature).",
              "Selection and weighting are tested together (as B2 is defined); their separate contributions are the planned X3 ablation.",
              "Evaluation is on the development split only; the sealed test was not opened.",
              "SmartAD's reported effects are about 1-2 points; the confidence intervals above show what this experiment could and could not resolve."]
    limits += context.get("extra_limitations", [])
    lines += [f"- {x}" for x in limits]
    lines += ["", "## 9. Reproducibility", ""]
    for key, value in context.get("reproducibility", {}).items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def collect_runs(root, preset):
    register_b2_arm()
    return X.collect_results(root, preset)
