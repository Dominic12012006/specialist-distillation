"""Jobs of the follow-up experiments: training, evaluation, probes, calibration, quantization, and the two-GPU queue.

Each job runs in its own process on one GPU (``python -m followup.worker``), writes only to this notebook's output and is
resumable: training from its last checkpoint, evaluation from its last finished chunk. Heavy imports stay inside functions.
"""

import copy
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from a1 import experiments as X
from a1 import pipeline as P
from a1.assemble import config_hash
from a1.b2_flow import loss_config
from a1.fewshot import fewshot_prefix
from a1.finqa_data import read_jsonl
from a1.protocol import TOOL_SCHEMAS
from domain.finqa.data.prepare_dataset import write_jsonl
from followup import probes
from followup.arms import SPECS, data_files, register_arms

UNTRAINED = ("A0_zeroshot", "A0_fewshot")
SAFETY_S = 600          # stop training/evaluation this long before the session deadline


class Paused(RuntimeError):
    """The session deadline is near; progress is saved and the job continues in the next session."""


class Context:
    """Paths and settings shared by the notebook and the worker processes (JSON-serialisable)."""

    def __init__(self, cfg, a1_root, b2_root, out, deadline, cache="/kaggle/temp/followup"):
        self.cfg, self.a1_root, self.b2_root = cfg, str(a1_root), str(b2_root)
        self.out, self.deadline, self.cache = str(out), float(deadline), str(cache)
        register_arms()
        for kind in cfg["followup"]["quantization"]["types"]:
            X.ARMS[f"A1_{kind}"] = {"trained": True, "train": "a1_train", "val": "a1_val", "description": f"A1 adapter merged and quantized to {kind}"}

    def to_dict(self):
        return {k: getattr(self, k) for k in ("cfg", "a1_root", "b2_root", "out", "deadline", "cache")}

    @property
    def data_dir(self):
        return Path(self.out) / "work" / "data"

    def runs(self, student):
        return Path(self.out) / ("runs" if student == "1.5b" else "runs_3b")

    def run_dir(self, arm, seed, student):
        return X.run_dir(self.runs(student), arm, None if arm in UNTRAINED else seed)

    def config(self, student, arm=None):
        cfg = copy.deepcopy(self.cfg)
        if student == "3b":
            cfg["student"]["name"] = cfg["followup"]["student_3b"]["name"]
            cfg["training"].update(cfg["followup"]["student_3b"]["training"])
        cfg["training"].update(SPECS.get(arm, {}).get("training", {}))
        return cfg

    def adapter(self, arm, seed, student):
        """Adapter directory; A1/B1/B2 at 1.5B are the original ones in the read-only inputs."""
        if arm in UNTRAINED:
            return None
        if student == "1.5b" and arm in ("A1", "B1_size_matched", "B1_full"):
            return Path(self.a1_root) / "runs" / arm / f"seed_{seed}" / "adapter_final"
        if student == "1.5b" and arm == "B2":
            return Path(self.b2_root) / "runs" / arm / f"seed_{seed}" / "adapter_final"
        return self.run_dir(arm, seed, student) / "adapter_final"

    def eval_dir(self, arm, seed, student, preset):
        if student == "1.5b" and arm in ("A1", "B2") and preset == "dev883":        # measured by the B2 notebook
            return Path(self.b2_root) / "runs" / arm / f"seed_{seed}" / "eval" / preset
        return self.run_dir(arm, seed, student) / "eval" / preset

    def records(self, preset):
        dev = read_jsonl(Path(self.a1_root) / "work" / "processed" / "dev.jsonl")
        name = preset.replace("_typo", "")
        rows = P.select_dev_subset(dev, self.cfg["evaluation"]["presets"][name]["size"], self.cfg["evaluation"]["subset_seed"])
        typo = self.cfg["followup"]["typo"]
        return probes.perturb_records(rows, typo["word_fraction"], typo["seed"]) if preset.endswith("_typo") else rows

    def check_time(self, now=time.time):
        if now() > self.deadline - SAFETY_S:
            raise Paused("session deadline")


def check_inputs(ctx, seeds):
    """Problems with the B1 parts of the A1 output and with the B2 output (A1 itself is checked by ``validate_a1_output``)."""
    a1, b2, problems = Path(ctx.a1_root), Path(ctx.b2_root), []
    needed = [a1 / "work" / "fewshot.json"] + [b2 / "work" / "data" / f for f in ("manifest.json", "b2_train.jsonl", "b2_val.jsonl")]
    for seed in seeds:
        needed += [ctx.adapter(arm, seed, "1.5b") / "adapter_model.safetensors" for arm in ("B1_size_matched", "B1_full", "B2")]
        needed += [ctx.eval_dir(arm, seed, "1.5b", "dev883") / name for arm in ("A1", "B2") for name in ("scores.jsonl", "traces.jsonl", "metrics.json")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        return [f"missing file: {p}" for p in missing]
    manifest = P.read_json(a1 / "work" / "data" / "manifest.json")["files"]
    for name in ("b1_size_matched_train", "b1_size_matched_val", "b1_full_train", "b1_full_val"):
        if X.sha256_file(a1 / "work" / "data" / f"{name}.jsonl") != manifest[name]["sha256"]:
            problems.append(f"{name}.jsonl differs from the A1 manifest")
    for name, info in P.read_json(b2 / "work" / "data" / "manifest.json")["files"].items():
        if X.sha256_file(b2 / "work" / "data" / f"{name}.jsonl") != info["sha256"]:
            problems.append(f"{name}.jsonl differs from the B2 manifest")
    ids = {r["id"] for r in ctx.records("dev883")}
    for seed in seeds:
        for root, arm in ((a1, "B1_size_matched"), (a1, "B1_full"), (b2, "B2")):
            recorded = P.read_json(root / "runs" / arm / f"seed_{seed}" / "config.json")["config"]
            if recorded["protocol_digest"] != X.protocol_digest() or X.training_parity_diffs(recorded["training"], X.training_config(ctx.cfg, seed)):
                problems.append(f"{arm} seed {seed} was trained with a different recipe or protocol")
        for arm in ("A1", "B2"):
            if {s["id"] for s in read_jsonl(ctx.eval_dir(arm, seed, "1.5b", "dev883") / "scores.jsonl")} != ids:
                problems.append(f"{arm} seed {seed}: the saved scores do not cover the {len(ids)} dev questions")
    return problems


# ---------------------------------------------------------------- job list
def make_job(kind, arm, seed=None, student="1.5b", preset=None):
    parts = [kind, student, arm, "baseline" if seed is None else f"seed{seed}"] + ([preset] if preset else [])
    return {"id": "-".join(parts), "kind": kind, "arm": arm, "seed": seed, "student": student, "preset": preset}


ABLATIONS = ("X3_selection_only", "X3_weighting_only", "X1_no_domain", "X2_no_tools", "X5_staged", "X4_unverified")
LANGUAGE = ("L0", "L1", "L2", "L3", "C1", "C2", "C3")
GROUPS = ("gate_1.5b", "confidence", "robustness", "ablations", "student_3b", "language", "quantization", "large_sweep", "double_steps")


def trained_arms(groups):
    """New 1.5B arms that the selected groups train."""
    table = {"ablations": ABLATIONS, "language": LANGUAGE, "large_sweep": ("L4",), "double_steps": ("A6_double_steps",)}
    return [arm for group in groups for arm in table.get(group, ())]


def build_jobs(groups, seeds, unavailable=()):
    """Jobs in priority order. Arms in ``unavailable`` (their data could not be built) are left out by the caller's choice."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown groups {sorted(unknown)}; valid: {GROUPS}")
    jobs, B1 = [], ("B1_full", "B1_size_matched")
    for group in groups:
        if group == "gate_1.5b":
            jobs += [make_job("eval", arm, seed, preset="dev883") for arm in B1 for seed in seeds]
            jobs += [make_job("eval", arm, preset="dev883") for arm in UNTRAINED]
        elif group == "confidence":
            jobs += [make_job("eval", arm, seed, preset="dev883") for arm in B1 for seed in seeds]        # its traces are the input
            jobs += [make_job("calibrate", arm, seed) for arm in ("A1", "B2", *B1) for seed in seeds]
        elif group == "robustness":
            jobs += [make_job("eval", "A0_fewshot", preset=p) for p in ("dev883", "dev200_typo")]
            jobs += [make_job("eval", arm, seed, preset="dev883") for arm in B1 for seed in seeds]        # the clean scores
            jobs += [make_job("eval", arm, seed, preset="dev200_typo") for arm in ("A1", "B2", *B1) for seed in seeds]
        elif group == "student_3b":
            jobs += [make_job("eval", arm, student="3b", preset="dev883") for arm in UNTRAINED]
            for arm in ("A1", "B1_size_matched", "B1_full"):
                for seed in seeds:
                    jobs += [make_job("train", arm, seed, "3b"), make_job("eval", arm, seed, "3b", "dev883")]
        elif group == "quantization":
            jobs += [make_job("quant", "A1", seed, preset="dev883") for seed in seeds]
        else:
            if group == "language":
                jobs += [make_job("probe", "A0_zeroshot")] + [make_job("probe", arm, seed) for arm in ("A1", "B1_full") for seed in seeds]
            for arm in trained_arms([group]):
                for seed in seeds:
                    jobs += [make_job("train", arm, seed), make_job("eval", arm, seed, preset="dev883")]
                    if group in ("language", "large_sweep"):
                        jobs.append(make_job("probe", arm, seed))
    blocked = set(unavailable) | {a for a, s in SPECS.items() if s.get("init") in unavailable}
    unique = {j["id"]: j for j in jobs if not (j["arm"] in blocked and j["student"] == "1.5b")}
    return list(unique.values())


def job_paths(ctx, job):
    """(outputs that prove the job is finished, inputs it needs)."""
    arm, seed, student = job["arm"], job["seed"], job["student"]
    run = ctx.run_dir(arm, seed, student)
    adapter = ctx.adapter(arm, seed, student)
    needs = [adapter / "adapter_model.safetensors"] if adapter is not None and job["kind"] != "train" else []
    if job["kind"] == "train":
        needs = list(data_files(arm, ctx.a1_root, ctx.b2_root, ctx.data_dir))
        init = SPECS.get(arm, {}).get("init")
        if init:
            needs += [ctx.adapter(init, seed, student) / "adapter_model.safetensors", ctx.run_dir(init, seed, student) / "state" / "train.json"]
        return [run / "state" / "train.json", run / "adapter_final" / "adapter_model.safetensors", run / "train_result.json"], needs
    if job["kind"] == "eval":
        if adapter is not None and str(adapter).startswith(ctx.out):
            needs.append(run / "state" / "train.json")
        return [ctx.eval_dir(arm, seed, student, job["preset"]) / "metrics.json"], needs
    if job["kind"] == "probe":
        if adapter is not None and str(adapter).startswith(ctx.out):
            needs.append(run / "state" / "train.json")
        return [run / "probes" / "metrics.json"], needs
    if job["kind"] == "calibrate":
        return [run / "calibration" / "metrics.json"], needs + [ctx.eval_dir(arm, seed, student, "dev883") / "traces.jsonl"]
    if job["kind"] == "quant":
        return [ctx.run_dir(f"A1_{t}", seed, "1.5b") / "eval" / job["preset"] / "metrics.json" for t in ctx.cfg["followup"]["quantization"]["types"]], needs
    raise ValueError(job["kind"])


def is_done(ctx, job):
    return all(p.exists() for p in job_paths(ctx, job)[0])


def missing_inputs(ctx, job):
    return [str(p) for p in job_paths(ctx, job)[1] if not p.exists()]


# ---------------------------------------------------------------- training
class initial_adapter:
    """Make ``a1.train`` start from an existing adapter instead of a fresh one. A resume checkpoint, if any, still wins."""

    def __init__(self, adapter_dir):
        self.adapter_dir = adapter_dir

    def __enter__(self):
        import a1.train as module
        self.module, self.original = module, module.attach_lora

        def attach(model, lora_cfg):
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file
            model = self.original(model, lora_cfg)
            result = set_peft_model_state_dict(model, load_file(os.path.join(self.adapter_dir, "adapter_model.safetensors")))
            if getattr(result, "unexpected_keys", None):
                raise RuntimeError(f"initial adapter does not match the model: {result.unexpected_keys[:3]}")
            return model
        module.attach_lora = attach

    def __exit__(self, *_):
        self.module.attach_lora = self.original


def run_train(ctx, job, log=print, train_fn=None, hf_token=None, now=time.time):
    arm, seed, student = job["arm"], job["seed"], job["student"]
    cfg, spec = ctx.config(student, arm), SPECS.get(arm, {})
    train_path, val_path = data_files(arm, ctx.a1_root, ctx.b2_root, ctx.data_dir)
    train, val = read_jsonl(train_path), read_jsonl(val_path)
    stale = X.check_protocol_consistency(train + val)
    if stale:
        raise AssertionError(f"{arm}: {len(stale)} examples were built under a different protocol")
    config = X.build_run_config(cfg, arm, seed, train_path, val_path, len(train), len(val))
    init = ctx.adapter(spec["init"], seed, student) if spec.get("init") else None
    config["followup"] = {"loss": loss_config(cfg) if spec.get("loss") == "segment" else "uniform",
                          "initial_adapter": spec.get("init"), "initial_adapter_sha256": X.sha256_file(init / "adapter_model.safetensors") if init else None}
    path = X.claim_run(ctx.runs(student), arm, seed, config)
    digest = config_hash(config)
    if X.stage_done(path, "train", digest) and is_done(ctx, job):
        return json.loads((path / "train_result.json").read_text())
    budget = min(cfg["training"]["time_budget_s"], ctx.deadline - SAFETY_S - now())       # session limit; not part of the run's identity
    if budget < 60:
        raise Paused("not enough time left to train")
    settings = {**config["training"], "time_budget_s": budget}
    log(f"training {arm} seed {seed} ({cfg['student']['name']}): {len(train)} examples, loss {config['followup']['loss']}, start {spec.get('init') or 'base model'}")
    if train_fn is None:
        if spec.get("loss") == "segment":
            from a1.b2_train import train_b2
            result = train_b2(settings, train, val, str(path), digest, hf_token, log, loss_cfg=loss_config(cfg))
        else:
            from a1.train import train as uniform_train
            if init:
                with initial_adapter(str(init)):
                    result = uniform_train(settings, train, val, str(path), digest, hf_token, log)
            else:
                result = uniform_train(settings, train, val, str(path), digest, hf_token, log)
    else:
        result = train_fn(settings, train, val, str(path), digest, hf_token, log)
    if result["status"] != "completed":
        raise Paused("training checkpoint saved")
    X._write_json(path / "train_result.json", {**result, "digest": digest})
    X._write_json(path / "provenance.json", {"arm": arm, "seed": seed, "student": cfg["student"]["name"], "config_digest": digest,
                                             "adapter_sha256": X.sha256_file(path / "adapter_final" / "adapter_model.safetensors")})
    X.mark_stage(path, "train", digest, {"n_train": result["n_train"], "total_steps": result["total_steps"]})
    shutil.rmtree(path / "checkpoints", ignore_errors=True)
    return result


# ---------------------------------------------------------------- evaluation
def _load(ctx, job, load_fn, hf_token):
    if load_fn is None:
        from a1.train import load_for_eval as load_fn
    adapter = ctx.adapter(job["arm"], job["seed"], job["student"])
    return load_fn(ctx.config(job["student"])["student"]["name"], str(adapter) if adapter else None, hf_token)


def _hf_generate(model, tokenizer, max_new_tokens, batch_size):
    from a1.eval_harness import make_hf_generate_fn
    return make_hf_generate_fn(model, tokenizer, max_new_tokens, batch_size)


def evaluate(ctx, arm, seed, student, preset, generate, render, identity, log=print):
    """The project's evaluation on ``preset``; ``identity`` is what makes this model unique (hashes)."""
    records, cfg = ctx.records(preset), ctx.config(student)
    demos = json.loads((Path(ctx.a1_root) / "work" / "fewshot.json").read_text()) if arm == "A0_fewshot" else []
    extra = {**identity, "fewshot": [d["finqa_id"] for d in demos], "student": cfg["student"]["name"]}
    if preset.endswith("_typo"):
        extra["questions_sha256"] = hashlib.sha256(json.dumps([r["question"] for r in records]).encode()).hexdigest()
    digest = X.eval_digest([r["id"] for r in records], cfg["evaluation"], arm, extra)

    def progress(done, total):
        log(f"{arm} seed {seed} {preset}: {done}/{total} questions")
        if done < total:
            ctx.check_time()
    metrics, _ = X.evaluate_chunked(f"{arm}/{'baseline' if seed is None else f'seed_{seed}'}", generate, render, records, cfg["evaluation"],
                                    ctx.eval_dir(arm, seed, student, preset), digest, chunk_size=cfg["evaluation"]["chunk_size"],
                                    prefix_messages=fewshot_prefix(demos), progress=progress)
    return metrics


def run_eval(ctx, job, log=print, load_fn=None, generate_factory=None, hf_token=None):
    from a1.eval_harness import render_prompt_factory
    adapter = ctx.adapter(job["arm"], job["seed"], job["student"])
    model, tokenizer = _load(ctx, job, load_fn, hf_token)
    ev = ctx.cfg["evaluation"]
    generate = (generate_factory or _hf_generate)(model, tokenizer, ev["max_new_tokens"], ev["batch_size"])
    metrics = evaluate(ctx, job["arm"], job["seed"], job["student"], job["preset"], generate, render_prompt_factory(tokenizer),
                       {"adapter": X.sha256_file(adapter / "adapter_model.safetensors") if adapter else None}, log)
    log(f"strict accuracy {metrics['accuracy']['all_dev_strict']['accuracy']}, answered {metrics['tool_use']['answered_rate']}")
    return metrics


def run_probe(ctx, job, log=print, load_fn=None, generate_factory=None, hf_token=None, registry=None):
    settings, folder = ctx.cfg["followup"]["probes"], Path(ctx.out) / "work" / "probes"
    ifeval, squad = probes.read_ifeval(folder / "ifeval.jsonl"), read_jsonl(folder / "squad.jsonl")
    registry = registry or probes.load_ifeval_registry(Path(ctx.cache) / "ifeval")
    model, tokenizer = _load(ctx, job, load_fn, hf_token)
    factory = generate_factory or _hf_generate
    render = lambda messages: tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)       # noqa: E731
    metrics, a, b = probes.run_probes(factory(model, tokenizer, settings["ifeval_max_new_tokens"], settings["batch_size"]), render, ifeval, squad,
                                      registry, factory(model, tokenizer, settings["squad_max_new_tokens"], settings["batch_size"]))
    out = ctx.run_dir(job["arm"], job["seed"], job["student"]) / "probes"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "ifeval.jsonl", a)
    write_jsonl(out / "squad.jsonl", b)
    X._write_json(out / "metrics.json", {**metrics, "max_new_tokens": settings["ifeval_max_new_tokens"]})
    log(json.dumps(metrics))
    return metrics


def run_calibrate(ctx, job, log=print, load_fn=None, scorer=None, hf_token=None):
    """Confidence = exp(mean log-probability of the final assistant message) under the model that wrote it."""
    import math
    source = ctx.eval_dir(job["arm"], job["seed"], job["student"], "dev883")
    correct = {s["id"]: s["correct_strict"] for s in read_jsonl(source / "scores.jsonl")}
    if scorer is None:
        from a1.b2_select import torch_scorer
        from a1.train import choose_precision
        model, tokenizer = _load(ctx, job, load_fn, hf_token)
        scorer = torch_scorer(model, tokenizer, ctx.cfg["followup"]["calibration_max_tokens"], choose_precision()[1])
    rows = []
    for i, trace in enumerate(read_jsonl(source / "traces.jsonl")):
        answered = trace["status"] == "answered"
        nll = None
        if answered:
            result = scorer(trace["messages"], TOOL_SCHEMAS)
            nll = None if result["too_long"] else result["turn_nlls"][-1]
        ok = nll is not None and math.isfinite(nll)
        rows.append({"id": trace["id"], "answered": answered, "correct": bool(correct[trace["id"]]), "confidence": math.exp(-nll) if ok else None})
        if i % 200 == 199:
            log(f"scored {i + 1} answers")
            ctx.check_time()
    out = ctx.run_dir(job["arm"], job["seed"], job["student"]) / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "confidence.jsonl", rows)
    metrics = probes.calibration_metrics(rows)
    if metrics is None:
        raise RuntimeError("no answered question could be scored")
    X._write_json(out / "metrics.json", metrics)
    return metrics


def run_job(ctx, job, log=print, hf_token=None):
    if job["kind"] == "quant":
        from followup.quant import run_quant
        return run_quant(ctx, job, log, hf_token)
    return {"train": run_train, "eval": run_eval, "probe": run_probe, "calibrate": run_calibrate}[job["kind"]](ctx, job, log=log, hf_token=hf_token)


# ---------------------------------------------------------------- queue
MIN_START_S = {"train": 1800, "eval": 1200, "probe": 2700, "calibrate": 1500, "quant": 5400}        # estimates; probe/quant parts are not resumable


def run_queue(ctx, jobs, gpus, start, log=print, sleep=time.sleep, now=time.time, poll_s=15, can_train=lambda: True):
    """Run ``jobs`` in order, one per GPU. ``start(job, gpu)`` returns a process-like object with ``poll()``/``terminate()``.

    Exit code 0 = finished (checked against the job's outputs), 75 = paused, anything else = failed. A failure never stops
    other jobs. Returns {status: [job ids]}; every requested job appears exactly once.
    """
    status, running = {}, {}
    try:
        while True:
            for gpu, (job, process) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[gpu]
                status[job["id"]] = "paused" if code == 75 else "finished" if code == 0 and is_done(ctx, job) else "failed"
                log(f"{status[job['id']].upper():<9} {job['id']}" + (f" (exit code {code}; see logs/{job['id']}.log)" if status[job["id"]] == "failed" else ""))
            waiting = [j for j in jobs if j["id"] not in status and j["id"] not in {r[0]["id"] for r in running.values()}]
            for job in list(waiting):
                if is_done(ctx, job):
                    status[job["id"]] = "already done"
                    waiting.remove(job)
            left = ctx.deadline - SAFETY_S - now()
            for gpu in gpus:
                if gpu in running:
                    continue
                for job in waiting:
                    if left < MIN_START_S[job["kind"]] or missing_inputs(ctx, job) or (job["kind"] == "train" and not can_train()):
                        continue
                    log(f"START     {job['id']} on GPU {gpu}")
                    running[gpu] = (job, start(job, gpu))
                    waiting.remove(job)
                    break
            if not running:
                for job in waiting:
                    missing = missing_inputs(ctx, job)
                    status[job["id"]] = "waiting for an earlier job" if missing else "next session"
                break
            sleep(poll_s)
    finally:
        for job, process in running.values():       # only reached on an interrupt: stop the workers started here
            process.terminate()
    out = {}
    for job in jobs:
        out.setdefault(status[job["id"]], []).append(job["id"])
    return out
