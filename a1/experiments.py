"""Experiment-matrix orchestration: isolated runs, resume, chunked evaluation, aggregation.

Matrix: A0_zeroshot, A0_fewshot (no training, deterministic), A1, B1_size_matched, B1_full
(each trained with the SAME recipe for seeds 42, 123, 456). Every (arm, seed) owns its own directory:

    <root>/<arm>/baseline/                (untrained arms)
    <root>/<arm>/seed_<n>/                (trained arms)
        config.json  provenance.json  checkpoints/  train_log.jsonl  adapter_final/  train_result.json
        eval/<preset>/chunks/*.jsonl  scores.jsonl  traces.jsonl  metrics.json  failures.md
        state/<stage>.json            (stage completion markers with digests)

Nothing here imports torch: GPU work is injected (``generate_fn``) so the logic is unit-tested on CPU.
"""

import hashlib
import json
import os
import time
from pathlib import Path

from a1 import stats as S
from a1.assemble import config_hash
from a1.eval_harness import aggregate, score_episode, state_from_trace
from a1.protocol import SYSTEM_PROMPT, TOOL_SCHEMAS
from domain.finqa.data.prepare_dataset import write_jsonl

DEFAULT_SEEDS = (42, 123, 456)

ARMS = {
    "A0_zeroshot": {"trained": False, "fewshot": False, "description": "untrained base model, zero-shot, same tool protocol"},
    "A0_fewshot": {"trained": False, "fewshot": True, "description": "untrained base model with 2 tool-executed demonstrations in the prompt"},
    "A1": {"trained": True, "train": "a1_train", "val": "a1_val",
           "description": "LoRA on language core + teacher-generated verified tool trajectories (+ audited domain layer if any)"},
    "B1_size_matched": {"trained": True, "train": "b1_size_matched_train", "val": "b1_size_matched_val",
                        "description": "LoRA on human gold-program trajectories, same number of questions as A1's tool layer"},
    "B1_full": {"trained": True, "train": "b1_full_train", "val": "b1_full_val",
                "description": "LoRA on all verified human gold-program trajectories"},
}

# pre-specified comparison family (first arm = reference, second = treatment)
COMPARISONS = (("A0_zeroshot", "A1"), ("A0_fewshot", "A1"), ("B1_size_matched", "A1"), ("B1_full", "A1"))
ANALYSIS_METRICS = ("correct_strict", "trajectory_verified")


class RunConflict(RuntimeError):
    """A run directory already exists with a different configuration (never overwritten)."""


def protocol_digest():
    blob = json.dumps({"system": SYSTEM_PROMPT, "tools": TOOL_SCHEMAS}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_dir(root, arm, seed=None):
    if arm not in ARMS:
        raise KeyError(arm)
    leaf = "baseline" if seed is None else f"seed_{int(seed)}"
    if ARMS[arm]["trained"] and seed is None:
        raise ValueError(f"{arm} is trained: a seed is required")
    return Path(root) / arm / leaf


def training_config(cfg, seed):
    """Hyper-parameters for one run. Identical for every trained arm except the seed."""
    return {**cfg["training"], "student": cfg["student"]["name"], "seed": int(seed),
            "max_seq_len": cfg["student"]["max_seq_len"]}


def training_parity_diffs(config_a, config_b):
    """Keys whose values differ between two training configs (the seed is allowed to differ)."""
    keys = (set(config_a) | set(config_b)) - {"seed"}
    return sorted(k for k in keys if config_a.get(k) != config_b.get(k))


def build_run_config(cfg, arm, seed, train_path, val_path, n_train, n_val):
    """The full, hashed configuration of one trained run (stored as config.json)."""
    spec = ARMS[arm]
    return {
        "arm": arm, "seed": int(seed), "recipe": spec["description"],
        "training": training_config(cfg, seed),
        "data": {"train_file": os.path.basename(str(train_path)), "val_file": os.path.basename(str(val_path)),
                 "train_sha256": sha256_file(train_path), "val_sha256": sha256_file(val_path),
                 "n_train_examples": n_train, "n_val_examples": n_val},
        "protocol_digest": protocol_digest(),
    }


def audit_parity(root):
    """Verify from the RECORDED run configs that every trained run used the same recipe and protocol.

    Only the seed and the data may differ. Returns {"ok": bool, "problems": [...], "runs": n}.
    """
    problems, reference, runs = [], None, 0
    for arm, spec in ARMS.items():
        if not spec["trained"] or not (Path(root) / arm).exists():
            continue
        for run in sorted(p for p in (Path(root) / arm).iterdir() if p.is_dir()):
            cfg_path = run / "config.json"
            if not cfg_path.exists():
                continue
            recorded = _read_json(cfg_path)["config"]
            runs += 1
            if reference is None:
                reference = (f"{arm}/{run.name}", recorded)
                continue
            diffs = training_parity_diffs(reference[1]["training"], recorded["training"])
            if diffs:
                problems.append(f"{arm}/{run.name} differs from {reference[0]} in training keys {diffs}")
            if recorded["protocol_digest"] != reference[1]["protocol_digest"]:
                problems.append(f"{arm}/{run.name} used a different prompt/tool protocol than {reference[0]}")
    return {"ok": not problems, "problems": problems, "runs": runs}


def check_protocol_consistency(examples):
    """Every tool-using training example must carry exactly the current system prompt and tool schemas."""
    bad = []
    for example in examples:
        if example["layer"] != "tool_trajectory":
            continue
        if example["tools"] != TOOL_SCHEMAS or example["messages"][0] != {"role": "system", "content": SYSTEM_PROMPT}:
            bad.append(example["id"])
    return bad


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def _read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def claim_run(root, arm, seed, config):
    """Create (or resume) a run directory. Never overwrites a run made with a different configuration."""
    path = run_dir(root, arm, seed)
    digest = config_hash(config)
    cfg_path = path / "config.json"
    if path.exists():
        if not cfg_path.exists():
            if any(path.iterdir()):
                raise RunConflict(f"{path} exists without config.json; refusing to reuse it")
        else:
            existing = _read_json(cfg_path)
            if existing.get("digest") != digest:
                raise RunConflict(
                    f"{path} was created with a different configuration/dataset "
                    f"({existing.get('digest', '')[:12]} != {digest[:12]}). Use a new run root or restore the original config.")
    path.mkdir(parents=True, exist_ok=True)
    _write_json(cfg_path, {"digest": digest, "arm": arm, "seed": seed, "config": config})
    return path


def mark_stage(run_path, stage, digest, payload=None):
    _write_json(Path(run_path) / "state" / f"{stage}.json",
                {"stage": stage, "digest": digest, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 **(payload or {})})


def stage_done(run_path, stage, digest):
    path = Path(run_path) / "state" / f"{stage}.json"
    return path.exists() and _read_json(path).get("digest") == digest


# ---------------------------------------------------------------- evaluation (resumable, scored from traces)
def eval_digest(question_ids, eval_cfg, arm, extra=None):
    return config_hash({"ids": list(question_ids), "eval": eval_cfg, "arm": arm, "protocol": protocol_digest(), **(extra or {})})


def _save_chunk(path, items):
    write_jsonl(Path(path), items)


def _load_chunk(path, ids):
    if not os.path.exists(path):
        return None
    try:
        items = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    except json.JSONDecodeError:
        return None
    return items if [i["id"] for i in items] == list(ids) else None


def evaluate_chunked(label, generate_fn, render_prompt, records, eval_cfg, out_dir, digest, chunk_size=50,
                     prefix_messages=None, progress=None):
    """Run (or resume) an evaluation in fixed-size chunks; score everything from the saved traces.

    Interrupted runs resume at the first missing chunk. Scoring is a pure function of the traces, so a
    resumed evaluation yields exactly the same scores as an uninterrupted one.
    Returns (metrics, scores).
    """
    from a1.eval_harness import run_episodes  # local import keeps module import light

    out_dir = Path(out_dir)
    metrics_path = out_dir / "metrics.json"
    if metrics_path.exists() and _read_json(metrics_path).get("eval_digest") == digest:
        scores = [json.loads(line) for line in open(out_dir / "scores.jsonl", encoding="utf-8") if line.strip()]
        return _read_json(metrics_path), scores

    prefix = list(prefix_messages or [])
    traces = []
    for index in range(0, len(records), chunk_size):
        chunk = records[index:index + chunk_size]
        chunk_path = out_dir / "chunks" / f"chunk_{index // chunk_size:04d}.jsonl"
        loaded = _load_chunk(chunk_path, [r["id"] for r in chunk])
        if loaded is None:
            states = run_episodes(chunk, generate_fn, render_prompt, max_turns=eval_cfg["max_turns"],
                                  prefix_messages=prefix)
            loaded = [{"id": s["record"]["id"], "messages": s["messages"], "status": s["status"],
                       "prefix_len": len(prefix)} for s in states]
            _save_chunk(chunk_path, loaded)
        traces.extend(loaded)
        if progress:
            progress(min(index + chunk_size, len(records)), len(records))

    by_id = {r["id"]: r for r in records}
    scores = [score_episode(state_from_trace(by_id[t["id"]], t)) for t in traces]
    metrics = aggregate(scores)
    metrics.update(arm=label, eval_digest=digest, n_traces=len(traces))
    write_jsonl(out_dir / "scores.jsonl", scores)
    write_jsonl(out_dir / "traces.jsonl", traces)
    _write_json(metrics_path, metrics)
    return metrics, scores


# ---------------------------------------------------------------- result collection and analysis
def collect_results(root, preset, arms=None):
    """{arm: {seed_label: {"metrics":..., "scores":[...], "train_result":...|None}}} for completed evals."""
    results = {}
    for arm in (arms or ARMS):
        arm_dir = Path(root) / arm
        if not arm_dir.exists():
            continue
        for run in sorted(p for p in arm_dir.iterdir() if p.is_dir()):
            metrics_path = run / "eval" / preset / "metrics.json"
            if not metrics_path.exists():
                continue
            label = run.name.replace("seed_", "") if run.name != "baseline" else "baseline"
            scores = [json.loads(line) for line in open(run / "eval" / preset / "scores.jsonl", encoding="utf-8") if line.strip()]
            train_path = run / "train_result.json"
            results.setdefault(arm, {})[label] = {
                "metrics": _read_json(metrics_path), "scores": scores,
                "train_result": _read_json(train_path) if train_path.exists() else None,
                "config": _read_json(run / "config.json") if (run / "config.json").exists() else None}
    return results


def _flags(scores, metric):
    return {s["id"]: bool(s[metric]) for s in scores}


def analyze(results, comparisons=COMPARISONS, metrics=ANALYSIS_METRICS, n_boot=10000, seed=0):
    """Aggregate across seeds and run the pre-specified paired comparisons."""
    out = {"arms": {}, "comparisons": [], "notes": []}
    for arm, runs in results.items():
        n_q = {r["metrics"]["n_questions"] for r in runs.values()}
        entry = {"seeds": sorted(runs, key=str), "n_questions": sorted(n_q), "metrics": {}, "failure_taxonomy_mean": {}}
        sample = next(iter(runs.values()))["metrics"]
        for group in ("accuracy", "tool_use"):
            for name, value in sample[group].items():
                vals = [(r["metrics"][group][name]["accuracy"] if isinstance(value, dict) else r["metrics"][group][name])
                        for r in runs.values()]
                mean, std = S.mean_std(vals)
                entry["metrics"][f"{group}.{name}"] = {"mean": mean, "std": std, "per_seed": dict(zip(sorted(runs, key=str), vals))}
        for cat in sample.get("failure_taxonomy", {}):
            vals = [r["metrics"]["failure_taxonomy"][cat] for r in runs.values()]
            entry["failure_taxonomy_mean"][cat] = S.mean_std(vals)[0]
        cost = [r["train_result"] for r in runs.values() if r["train_result"]]
        if cost:
            entry["training_cost"] = {
                "optimizer_steps_mean": S.mean_std([c["total_steps"] for c in cost])[0],
                "wall_seconds_mean": S.mean_std([c.get("elapsed_s") for c in cost])[0],
                "n_train_examples": cost[0]["n_train"],
                "supervised_tokens": cost[0].get("supervised_tokens"),
                "total_tokens": cost[0].get("total_tokens")}
        out["arms"][arm] = entry
    for metric in metrics:
        group = []
        for a, b in comparisons:
            if a in results and b in results:
                group.append(S.compare_arms({k: _flags(v["scores"], metric) for k, v in results[a].items()},
                                            {k: _flags(v["scores"], metric) for k, v in results[b].items()},
                                            a, b, metric, n_boot, seed,
                                            trained_a=ARMS[a]["trained"], trained_b=ARMS[b]["trained"]))
        out["comparisons"].extend(S.apply_family_correction(group))
    missing = [a for a, _ in comparisons if a not in results] + ([comparisons[0][1]] if comparisons[0][1] not in results else [])
    if missing:
        out["notes"].append(f"comparisons skipped because these arms have no completed results: {sorted(set(missing))}")
    return out


def flatten_for_csv(analysis):
    rows = []
    for arm, entry in analysis["arms"].items():
        for name, stat in entry["metrics"].items():
            rows.append({"arm": arm, "metric": name, "mean": stat["mean"], "std": stat["std"],
                         "n_seeds": len(stat["per_seed"]), "per_seed": json.dumps(stat["per_seed"])})
        for cat, value in entry["failure_taxonomy_mean"].items():
            rows.append({"arm": arm, "metric": f"failure_taxonomy.{cat}", "mean": value, "std": None,
                         "n_seeds": len(entry["seeds"]), "per_seed": ""})
    return rows
