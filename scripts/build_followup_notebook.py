#!/usr/bin/env python3
"""Generate notebooks/FOLLOWUP_NO_API_COMPLETE.ipynb from the tested repository sources (same method as build_b2_notebook.py)."""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "FOLLOWUP_NO_API_COMPLETE.ipynb"
PROJECT = "/kaggle/working/followup_project"
DOMAIN_FILES = [
    "domain/finqa/__init__.py", "domain/finqa/data/__init__.py", "domain/finqa/data/prepare_dataset.py",
    "domain/finqa/tools/__init__.py", "domain/finqa/tools/calculate.py", "domain/finqa/tools/search_report.py",
    "domain/finqa/verification/__init__.py", "domain/finqa/verification/answer_verifier.py",
]
EMBEDDED_FILES = (DOMAIN_FILES + sorted(f"a1/{p.name}" for p in (ROOT / "a1").glob("*.py"))
                  + sorted(f"followup/{p.name}" for p in (ROOT / "followup").glob("*.py")) + ["configs/b2.yaml", "configs/followup.yaml"])
cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": textwrap.dedent(text).strip("\n")})


md("""
# Follow-up experiments without the teacher API

Runs everything that is left and needs **no API key**, from your saved A1 and B2 notebook outputs.

**Before you run**
1. **Add Input → Notebook Output**: attach the A1 output (contains `a1_final`) and the B2 output (contains `b2_smartad`).
2. **Settings**: Accelerator **GPU T4 x2** (both GPUs are used, one job each), Internet **On**.
3. Use **Save Version → Save & Run All**. The work needs **several sessions**.
4. For each next session, also attach this notebook's **latest** output (contains `followup_no_api`) and run again. Finished jobs are skipped; interrupted training and evaluation continue where they stopped.

**What runs, in this order** (times are estimates in GPU-hours, not measurements; with two GPUs the wall time is about half)

| Group | Question | GPU-hours |
|---|---|---|
| `gate_1.5b` | Do A1 and B2 beat human supervision (B1) on all 883 questions? | 6 |
| `confidence` | Does the model know when it is wrong? | 2 |
| `robustness` | How much do typos in the question hurt? | 2 |
| `ablations` | X1–X5: which part of the recipe matters, and what do selection and weighting do separately? | 32 |
| `student_3b` | The same gate with the planned 3B student | 36 |
| `language` | L0–L3 and C1–C3: how much, and which, general language data is needed? With IFEval and SQuAD probes | 55 |
| `quantization` | 8-bit and 4-bit A1 | 5 |
| `large_sweep` (off) | L4: 20,000 language examples | 40+ |
| `double_steps` (off) | A6: A1 with twice the steps; a control for the logit arms, which are on hold | 10 |

The diagnosis of unanswered questions runs first and needs no GPU time.

**Sealed test:** never evaluated here. If new language data is needed (L3, L4, C1–C3), the test questions are read once per session, only to block overlapping training text, as the A1 notebook did. That read is logged.
**License:** Qwen2.5-3B uses a research license (non-commercial). Read its model card before sharing 3B adapters.
""")

md("## Configuration (the only cell to edit)")
code("""
GROUPS = ["gate_1.5b", "confidence", "robustness", "ablations", "student_3b", "language", "quantization"]   # run in this order; optional: "large_sweep", "double_steps"
SEEDS = [42, 123, 456]
SESSION_HOURS = 11.0             # Kaggle ends a session at 12 h; the notebook needs the rest for packaging
A1_INPUT_OVERRIDE = None         # path of 'a1_final' if several are attached
B2_INPUT_OVERRIDE = None         # path of 'b2_smartad' if several are attached
PRIOR_OVERRIDE = None            # path of 'followup_no_api' if several are attached (use the latest)
""")

md("## Kaggle and GPU check")
code("""
import os, subprocess, time
SESSION_START = time.time()
if not os.path.exists("/kaggle/working"):
    raise RuntimeError("This notebook is built for Kaggle.")
found = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
GPUS = list(range(len(found.stdout.strip().splitlines()))) if found.returncode == 0 else []
if not GPUS:
    raise RuntimeError("No GPU. Choose Settings -> Accelerator -> GPU T4 x2 and restart.")
print(found.stdout.strip())
if len(GPUS) == 1:
    print("NOTE: only one GPU: everything works but takes about twice as long. GPU T4 x2 is recommended.")
""")

md("## Project sources\nWritten from the repository by `scripts/build_followup_notebook.py`. No need to read or edit these cells.")
code(f"""
PROJECT = "{PROJECT}"
for sub in ["a1", "followup", "configs", "domain/finqa/data", "domain/finqa/tools", "domain/finqa/verification"]:
    os.makedirs(f"{{PROJECT}}/{{sub}}", exist_ok=True)
""")
for relative in EMBEDDED_FILES:
    source = (ROOT / relative).read_text(encoding="utf-8")
    if not source.strip():
        code(f'open("{PROJECT}/{relative}", "w").close()  # empty package marker')
    else:
        cells.append({"cell_type": "code", "metadata": {"jupyter": {"source_hidden": True}}, "execution_count": None, "outputs": [],
                      "source": f"%%writefile {PROJECT}/{relative}\n{source.rstrip()}\n"})

md("## Setup: inputs, earlier progress, packages")
code("""
import importlib, importlib.metadata as metadata, json, shutil, sys
from pathlib import Path

OUT = "/kaggle/working/followup_no_api"
CACHE = "/kaggle/temp/followup"
sys.path.insert(0, PROJECT)
os.environ.update(HF_HOME="/kaggle/temp/hf_cache", NLTK_DATA="/kaggle/temp/nltk", TOKENIZERS_PARALLELISM="false")
for folder in (f"{OUT}/logs", f"{OUT}/jobs", f"{OUT}/work/data", f"{OUT}/work/probes", CACHE, os.environ["HF_HOME"], os.environ["NLTK_DATA"]):
    os.makedirs(folder, exist_ok=True)

def log(message):
    line = time.strftime("%H:%M:%S ") + str(message)
    print(line, flush=True)
    with open(f"{OUT}/run_log.txt", "a", encoding="utf-8") as handle:
        handle.write(line + "\\n")

import yaml
from a1 import b2_data as D
def pick(name, override, needed):
    if override:
        return override
    options = [d for d in D.find_dirs(name, max_depth=6) if all(os.path.isdir(os.path.join(d, sub)) for sub in needed)]
    if len(options) > 1:
        raise RuntimeError(f"Several '{name}' folders are attached: {options}. Keep one, or set the override in the configuration cell.")
    return options[0] if options else None

A1_ROOT, B2_ROOT = pick("a1_final", A1_INPUT_OVERRIDE, ("work", "runs")), pick("b2_smartad", B2_INPUT_OVERRIDE, ("work", "runs"))
if not A1_ROOT or not B2_ROOT:
    raise FileNotFoundError(f"Attach both notebook outputs (Add Input -> Notebook Output). Found a1_final: {A1_ROOT}; b2_smartad: {B2_ROOT}; "
                            f"visible inputs: {sorted(os.listdir('/kaggle/input'))}")
log(f"A1 output: {A1_ROOT}"); log(f"B2 output: {B2_ROOT}")
PRIOR = pick("followup_no_api", PRIOR_OVERRIDE, ("work",))
if PRIOR:
    from a1.b2_flow import restore_prior_b2
    log(f"restored {len(restore_prior_b2([PRIOR], OUT))} files from {PRIOR}")
else:
    log("first session: no earlier follow-up output attached")

cfg = yaml.safe_load(open(f"{PROJECT}/configs/b2.yaml"))
cfg.update(yaml.safe_load(open(f"{PROJECT}/configs/followup.yaml")))
assert SEEDS and set(SEEDS) <= set(cfg["experiment"]["training_seeds"]), "SEEDS must come from the configured training seeds"

wanted = []
for package, spec in cfg["environment"]["pip_pins"].items():
    if package == "openai":
        continue                                   # no API in this notebook
    try:
        installed = metadata.version(package)
    except metadata.PackageNotFoundError:
        installed = None
    if installed is None or (spec[0].isdigit() and installed != spec):
        wanted.append(f"{package}=={spec}" if spec[0].isdigit() else f"{package}{spec}")
wanted += ["nltk>=3.9.1", "langdetect", "immutabledict", "absl-py"]          # the last four are for the IFEval checkers
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *wanted], check=True)
importlib.invalidate_caches()
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    os.environ.pop("HF_TOKEN", None)               # optional: every download here is public
log(f"GPUs: {found.stdout.strip().splitlines()}; free disk {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
""")

md("## Check the attached outputs\nRead-only. Hashes, recipe, adapters and the 883 questions must match what A1 and B2 recorded.")
code("""
from a1 import experiments as X, pipeline as P
from a1.finqa_data import read_jsonl
from followup import analysis, arms, engine, probes

ctx = engine.Context(cfg, A1_ROOT, B2_ROOT, OUT, SESSION_START + SESSION_HOURS * 3600, CACHE)
validation = D.validate_a1_output(A1_ROOT, cfg, SEEDS, require_adapters=True)
for warning in validation["warnings"]:
    log(f"WARNING {warning['name']}: {warning['detail']}")
problems = [f"A1: {c['name']} {c['detail']}" for c in validation["failed"]]
problems += engine.check_inputs(ctx, SEEDS)
if problems:
    raise RuntimeError("The attached outputs are not usable:\\n- " + "\\n- ".join(problems))
log(f"inputs are valid ({len(validation['checks'])} A1 checks, plus B1 and B2)")
""")

md("## Why do some questions get no answer? (no GPU)\nCompares A1 and B2 from the saved traces. The last column but one is an upper bound that uses the gold answer.")
code("""
from IPython.display import Markdown, display
import pandas as pd
diagnosis = analysis.diagnose(ctx, ("A1", "B2"), SEEDS)
P.write_json(Path(OUT) / "diagnosis_a1_b2.json", diagnosis)
display(pd.DataFrame([{"arm": arm, "seed": seed, **{k: v for k, v in run.items() if k not in ("unanswered_ids", "patterns")}, **run["patterns"]}
                      for arm, d in diagnosis.items() for seed, run in d["seeds"].items()]).fillna(0))
""")

md("## Build the training sets (no GPU)")
code("""
from a1.assemble import seeded_order
from domain.finqa.data.prepare_dataset import write_jsonl
a1_train, a1_val = (read_jsonl(f"{A1_ROOT}/work/data/a1_{split}.jsonl") for split in ("train", "val"))
train_by_id = {r["id"]: r for r in read_jsonl(f"{A1_ROOT}/work/processed/train.jsonl")}
pool_ids = json.load(open(f"{A1_ROOT}/work/audit/train_pool_ids.json"))
dev_ids = {r["id"] for r in ctx.records("dev883")}
NEW_ARMS = engine.trained_arms(GROUPS)
UNAVAILABLE, DATA_REPORT = {}, {}

# ---- probe questions (needed before the language pool: IFEval prompts are blocked from training data) ----
probe_dir = Path(OUT) / "work" / "probes"
language = {"language", "large_sweep"} & set(GROUPS)
if language:
    from huggingface_hub import hf_hub_download
    from datasets import load_dataset
    if not (probe_dir / "ifeval.jsonl").exists():
        shutil.copy2(hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset", revision=cfg["followup"]["language_core"]["ifeval_revision"]), probe_dir / "ifeval.jsonl")
    if not (probe_dir / "squad.jsonl").exists():
        rows = load_dataset("rajpurkar/squad", split="validation", revision=cfg["followup"]["probes"]["squad_revision"])
        rows = seeded_order([{"id": r["id"], "context": r["context"], "question": r["question"], "answers": r["answers"]["text"]} for r in rows], 42)
        write_jsonl(probe_dir / "squad.jsonl", rows[: cfg["followup"]["probes"]["squad_questions"]])
    import nltk
    for package in ("punkt", "punkt_tab"):
        nltk.download(package, download_dir=os.environ["NLTK_DATA"], quiet=True)
    registry = probes.load_ifeval_registry(probes.fetch_ifeval_checkers(f"{CACHE}/ifeval"))
    for row in probes.read_ifeval(probe_dir / "ifeval.jsonl"):
        probes.ifeval_strict(row, "This is a short test. It has two sentences.", registry)
    log("probes ready; every IFEval checker runs")

# ---- language pools (nested: A1's own examples first) ----
pool, pool_path = None, Path(OUT) / "work" / "data" / "language_pool.json"
language_arms = [a for a in NEW_ARMS if a in cfg["followup"]["sweep_sizes"] or a in cfg["followup"]["composition"]]
if language_arms:
    targets = arms.pool_targets(cfg, language_arms)
    saved = arms.read_pool(pool_path)
    pool, _ = arms.build_language_pool(cfg, a1_train, a1_val, {}, saved)
    if any(len(pool[s]) < n for s, n in targets.items()):
        try:
            from a1.language_core import build_blocklist, stream_subset
            guard_paths = {"processed": Path(A1_ROOT) / "work" / "processed", "sealed_test": Path(A1_ROOT) / "work" / "processed" / "sealed" / "test.jsonl",
                           "export": Path(OUT) / "work" / "export"}
            guard_paths["export"].mkdir(parents=True, exist_ok=True)
            blocklist = P.load_guards(guard_paths)["question_blocklist"] | build_blocklist(P.load_ifeval_prompts(probe_dir / "ifeval.jsonl"))
            pool, added = arms.build_language_pool(cfg, a1_train, a1_val, targets, saved, lambda s, seed, rev, limit: stream_subset(s, seed, rev, limit=limit), blocklist)
            P.write_json(pool_path, pool)
            log("new language examples: " + json.dumps({k: v["added"] for k, v in added.items()}))
        except Exception as error:
            log(f"WARNING: no new language data ({type(error).__name__}: {error}). Arms that need it are skipped in this session.")

# ---- X4: replay A1's teacher cache offline, ignoring the verifier ----
unfiltered = None
if "X4_unverified" in NEW_ARMS:
    try:
        from a1.teacher import CachedChat
        used = yaml.safe_load(open(f"{A1_ROOT}/config_used.yaml"))["teacher"]
        def offline(request):
            raise RuntimeError("this request is not in A1's cache, and this notebook never calls the API")
        chat = CachedChat(offline, f"{A1_ROOT}/work/teacher/cache/teacher_requests.jsonl", max_requests=1, max_retries=1)
        params = {**used["request_params"], **({"extra_body": used["extra_body"]} if used.get("extra_body") else {})}
        accepted = {a["id"] for a in read_jsonl(f"{A1_ROOT}/work/teacher/accepted.jsonl")}
        order = seeded_order([train_by_id[i] for i in pool_ids], cfg["followup"]["data_seed"])
        unfiltered, X4_REPORT = arms.replay_unfiltered(order, chat, used["model"], params, len(accepted), used.get("max_turns", 8))
        assert {u["id"] for u in unfiltered if u["verified"]} <= accepted, "the replay does not reproduce A1's accepted trajectories"
        P.write_json(Path(OUT) / "work" / "x4_replay.json", X4_REPORT)
        log("X4 replay (0 API requests): " + json.dumps(X4_REPORT))
    except Exception as error:
        unfiltered, UNAVAILABLE["X4_unverified"] = None, f"{type(error).__name__}: {error}"

for arm in NEW_ARMS:
    if arm in UNAVAILABLE or arms.SPECS[arm]["data"] in ("a1", "b2"):
        continue
    try:
        train, val = arms.build_arm_data(cfg, arm, a1_train, a1_val, pool, unfiltered, train_by_id)
    except RuntimeError as error:
        UNAVAILABLE[arm] = str(error)
        continue
    DATA_REPORT[arm] = {"layers": arms.check_arm_data(train, val, dev_ids, pool_ids), "files": arms.write_arm_data(ctx.data_dir, arm, train, val)}
P.write_json(Path(OUT) / "work" / "data_report.json", {"arms": DATA_REPORT, "unavailable": UNAVAILABLE})
if DATA_REPORT:
    display(pd.DataFrame({arm: r["layers"] for arm, r in DATA_REPORT.items()}).T)
for arm, why in UNAVAILABLE.items():
    log(f"WARNING: {arm} cannot run in this session: {why}")
""")

md("## Run the jobs\nOne process per GPU. Details of each job are in `followup_no_api/logs/`. A failed job does not stop the others.")
code("""
from huggingface_hub import snapshot_download
for name in [cfg["student"]["name"]] + ([cfg["followup"]["student_3b"]["name"]] if "student_3b" in GROUPS else []):
    snapshot_download(name, ignore_patterns=["*.gguf", "*.bin", "*.pth"])          # once, so the workers never download in parallel

JOBS = engine.build_jobs(GROUPS, SEEDS, UNAVAILABLE)
log(f"{len(JOBS)} jobs, {sum(engine.is_done(ctx, j) for j in JOBS)} already done; {(ctx.deadline - time.time()) / 3600:.1f} h left in this session")
RUNNING_LOGS, LAST = {}, {"beat": time.time()}

def start(job, gpu):
    path = f"{OUT}/jobs/{job['id']}.json"
    P.write_json(path, {"context": ctx.to_dict(), "job": job})
    RUNNING_LOGS[gpu] = f"{OUT}/logs/{job['id']}.log"
    with open(RUNNING_LOGS[gpu], "a") as sink:
        return subprocess.Popen([sys.executable, "-m", "followup.worker", path], cwd=PROJECT, stdout=sink, stderr=subprocess.STDOUT,
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": PROJECT})

def nap(seconds):
    time.sleep(seconds)
    if time.time() - LAST["beat"] > 900:                                            # a sign of life every 15 minutes
        LAST["beat"] = time.time()
        for gpu, path in RUNNING_LOGS.items():
            lines = Path(path).read_text(errors="replace").strip().splitlines()
            log(f"  GPU {gpu} {Path(path).stem}: {lines[-1][:160] if lines else 'starting'}")

STATUS = engine.run_queue(ctx, JOBS, GPUS, start, log, sleep=nap, can_train=lambda: shutil.disk_usage("/kaggle/working").free > 5e9)
if UNAVAILABLE:
    STATUS["data not available"] = sorted(UNAVAILABLE)
P.write_json(Path(OUT) / "status.json", STATUS)
for name, ids in STATUS.items():
    log(f"{name}: {len(ids)}")
""")

md("## Results so far\nUses every finished job, including those of earlier sessions.")
code("""
result = analysis.analyse(ctx)
P.write_json(Path(OUT) / "followup_results.json", result)
report = analysis.render_report(result, STATUS)
Path(OUT, "FOLLOWUP_REPORT.md").write_text(report)
display(Markdown(report))
from IPython.display import Image
for name in analysis.draw_figures(result, Path(OUT) / "figures"):
    display(Image(str(Path(OUT) / "figures" / name)))
""")

md("## Save\nDownload `followup_results.zip` (reports, scores, traces, logs; no training data or model files). The adapters and GGUF files stay in this version's output.")
code("""
import zipfile
sealed = P.audit_sealed_log({"export": Path(OUT) / "work" / "export"})
assert not sealed["violations"] and sealed["final_evaluation_reads"] == 0
P.write_json(Path(OUT) / "environment.json", {"gpus": found.stdout.strip().splitlines(), "groups": GROUPS, "seeds": SEEDS, "sealed_test_access": sealed,
             "versions": {p: metadata.version(p) for p in ("torch", "transformers", "peft", "datasets", "accelerate")}})
SKIP = ("work/data/", "checkpoints/", "adapter_final/", "gguf/", "chunks/", "jobs/")
with zipfile.ZipFile("/kaggle/working/followup_results.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
    for file in sorted(Path(OUT).rglob("*")):
        name = str(file.relative_to(OUT))
        if file.is_file() and not any(part in name for part in SKIP):
            bundle.write(file, name)
log(f"output size {sum(f.stat().st_size for f in Path(OUT).rglob('*') if f.is_file()) / 1e9:.1f} GB (Kaggle keeps about 20 GB)")
unfinished = {k: v for k, v in STATUS.items() if k not in ("finished", "already done")}
log("ALL REQUESTED JOBS ARE FINISHED" if not unfinished else "NOT FINISHED: " + json.dumps(unfinished))
if unfinished:
    log("Next session: attach this version's output as an input (replace the older one) and run again.")
""")

notebook = {
    "cells": [{**cell, "id": f"fu-{index:03d}"} for index, cell in enumerate(cells)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"},
                 "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}},
    "nbformat": 4, "nbformat_minor": 5,
}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)


def main():
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
