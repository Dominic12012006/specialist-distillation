"""Run one (arm, seed): train or evaluate, with isolation, resume and provenance.

Heavy dependencies are injected or imported lazily so the control flow (resume, overwrite protection,
provenance, cleanup, session budgeting) is unit-tested on a CPU-only machine.
"""

import json
import shutil
import time
from pathlib import Path

from a1 import experiments as X
from a1.assemble import config_hash
from a1.finqa_data import read_jsonl


class SessionClock:
    """Tracks how much of the Kaggle session has been used, to avoid starting runs that cannot finish."""

    def __init__(self, budget_hours, margin_hours=0.75, now=time.time):
        self._now = now
        self.started = now()
        self.budget_s = (budget_hours - margin_hours) * 3600.0

    def elapsed_s(self):
        return self._now() - self.started

    def remaining_s(self):
        return self.budget_s - self.elapsed_s()

    def can_start(self, estimated_seconds):
        return estimated_seconds <= self.remaining_s()


def estimate_train_seconds(total_tokens, epochs, tokens_per_second):
    """Rough wall time; ``tokens_per_second`` is an estimate from the pilot until measured in-session."""
    return epochs * total_tokens / max(tokens_per_second, 1.0)


def _write_json(path, payload):
    X._write_json(path, payload)


def write_provenance(run_path, extra):
    _write_json(Path(run_path) / "provenance.json",
                {"written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra})


def cleanup_checkpoints(run_path):
    """Remove optimizer-bearing checkpoints of a COMPLETED run (the final adapter is kept)."""
    shutil.rmtree(Path(run_path) / "checkpoints", ignore_errors=True)


def run_train(cfg, arm, seed, runs_root, data_dir, train_fn=None, hf_token=None, log=print, keep_checkpoints=False,
              extra_provenance=None):
    """Train (or resume) one run. Returns the training result dict (``status`` = completed | paused_time_budget)."""
    spec = X.ARMS[arm]
    if not spec["trained"]:
        raise ValueError(f"{arm} is not a trained arm")
    train_path = Path(data_dir) / f"{spec['train']}.jsonl"
    val_path = Path(data_dir) / f"{spec['val']}.jsonl"
    train_examples, val_examples = read_jsonl(train_path), read_jsonl(val_path)
    stale = X.check_protocol_consistency(train_examples + val_examples)
    if stale:
        raise AssertionError(f"{arm}: {len(stale)} examples were built under a different prompt/tool protocol")
    config = X.build_run_config(cfg, arm, seed, train_path, val_path, len(train_examples), len(val_examples))
    path = X.claim_run(runs_root, arm, seed, config)          # raises RunConflict instead of overwriting
    digest = config_hash(config)
    result_path = path / "train_result.json"
    if X.stage_done(path, "train", digest) and (path / "adapter_final").exists() and result_path.exists():
        log(f"[{arm} seed {seed}] already trained for this configuration; skipping")
        return json.loads(result_path.read_text())
    if train_fn is None:
        from a1.train import train as train_fn  # lazy: torch only on the GPU machine
    log(f"[{arm} seed {seed}] training: {len(train_examples)} train / {len(val_examples)} val examples")
    result = train_fn(config["training"], train_examples, val_examples, str(path), digest, hf_token, log)
    if result["status"] != "completed":
        return result
    result["digest"] = digest
    _write_json(result_path, result)
    X.mark_stage(path, "train", digest, {"n_train": result["n_train"], "total_steps": result["total_steps"]})
    adapter_sha = X.sha256_file(path / "adapter_final" / "adapter_model.safetensors") \
        if (path / "adapter_final" / "adapter_model.safetensors").exists() else None
    write_provenance(path, {"arm": arm, "seed": seed, "student": cfg["student"]["name"], "adapter_sha256": adapter_sha,
                            "config_digest": digest, "protocol_digest": X.protocol_digest(), **(extra_provenance or {})})
    if not keep_checkpoints:
        cleanup_checkpoints(path)
    return result


def run_eval(cfg, arm, seed, runs_root, preset, dev_records, load_model_fn=None, generate_factory=None,
             render_factory=None, prefix_messages=None, fewshot_ids=None, hf_token=None, log=print, release_fn=None):
    """Evaluate one run on ``dev_records`` (already the preset's question set). Resumable by chunk."""
    spec = X.ARMS[arm]
    path = X.run_dir(runs_root, arm, None if not spec["trained"] else seed)
    adapter = path / "adapter_final" if spec["trained"] else None
    if spec["trained"] and not adapter.exists():
        raise FileNotFoundError(f"{arm} seed {seed}: no trained adapter at {adapter}; train it first")
    if not spec["trained"]:
        X.claim_run(runs_root, arm, None, {"arm": arm, "baseline": True, "fewshot_ids": list(fewshot_ids or []),
                                           "student": cfg["student"]["name"], "protocol_digest": X.protocol_digest()})
    adapter_sha = X.sha256_file(adapter / "adapter_model.safetensors") if adapter else None
    digest = X.eval_digest([r["id"] for r in dev_records], cfg["evaluation"], arm,
                           {"adapter": adapter_sha, "fewshot": list(fewshot_ids or []), "student": cfg["student"]["name"]})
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
    model, tokenizer = load_model_fn(cfg["student"]["name"], str(adapter) if adapter else None, hf_token)
    try:
        generate = generate_factory(model, tokenizer, cfg["evaluation"]["max_new_tokens"], cfg["evaluation"]["batch_size"])
        label = f"{arm}" + (f"/seed_{seed}" if spec["trained"] else "")
        metrics, scores = X.evaluate_chunked(
            label, generate, render_factory(tokenizer), dev_records, cfg["evaluation"], out_dir, digest,
            chunk_size=cfg["evaluation"]["chunk_size"], prefix_messages=prefix_messages,
            progress=lambda done, total: log(f"  [{label}] {done}/{total} questions"))
    finally:
        del model
        if release_fn:
            release_fn()
    X.mark_stage(path, f"eval_{preset}", digest, {"n_questions": len(dev_records)})
    return metrics, scores
