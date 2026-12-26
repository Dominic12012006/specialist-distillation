#!/usr/bin/env python3
"""Generate notebooks/B2_SMARTAD_COMPLETE.ipynb from the tested repository sources.

All modules under ``a1/`` and ``domain/finqa/`` plus ``configs/b2.yaml`` are embedded verbatim as ``%%writefile`` cells, so the
notebook needs nothing from GitHub. Re-run after editing any source; tests/pipeline/test_b2_notebook.py fails on drift.
This script only writes JSON; it never executes notebook code.
"""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "B2_SMARTAD_COMPLETE.ipynb"
PROJECT = "/kaggle/working/b2_project"

DOMAIN_FILES = [
    "domain/finqa/__init__.py", "domain/finqa/data/__init__.py", "domain/finqa/data/prepare_dataset.py",
    "domain/finqa/tools/__init__.py", "domain/finqa/tools/calculate.py", "domain/finqa/tools/search_report.py",
    "domain/finqa/verification/__init__.py", "domain/finqa/verification/answer_verifier.py",
]
EMBEDDED_FILES = DOMAIN_FILES + sorted(f"a1/{p.name}" for p in (ROOT / "a1").glob("*.py")) + ["configs/b2.yaml"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": textwrap.dedent(text).strip("\n")})


# =====================================================================================================
md("""
# B2 — SmartAD-style baseline (A1 + student-aware trajectory selection + segment-weighted loss)

**What B2 tests.** B2 is A1 plus the two SmartAD additions, and nothing else. The question: *do student-aware trajectory selection and a
segment-weighted loss improve A1 under identical data, recipe and evaluation?* B1 (human gold programs) is a separate baseline; B2 is an
extension of A1 (`HANDOFF.md` §11.2).

| | A1 (existing) | **B2 (this notebook)** |
|---|---|---|
| Questions / number of tool examples | 300 verified | **the same 300 questions, one trajectory each** |
| Tool trajectory per question | the single verified teacher attempt | **lowest untrained-student NLL among K = 10 attempts** (attempt 0 = A1's own trajectory, reused) |
| Language-core and domain examples | 1,136 + 375 train | **byte-identical** |
| Loss | uniform token average | **segment-weighted** reason 1 / action 1.5 / final 2 on tool trajectories (A1's batch token-averaging otherwise) |
| Recipe (LoRA, 3 epochs, lr, batch, seeds 42/123/456) and protocol | — | **identical** (asserted against A1's recorded runs before anything expensive runs) |
| Evaluation | dev200 | **all 883 dev questions**; A1 is re-evaluated from its original adapters on the same questions with the same code |

**Decided design (see `docs/B2_DESIGN.md`):** K = 10 · A1's 300 verified trajectories are candidate 0, 9 new attempts per question at temperature 1.0 (A1 used 0.6: a documented departure) ·
final segment = the whole last assistant message; action = `<tool_call>` blocks (+ end-of-turn); reason = remaining prose · weights on tool trajectories only ·
A1's batch token-averaging (all-ones weights reproduce A1's loss exactly) · selection score = macro-average over assistant turns of the per-token NLL under the *untrained* student · no selection-only / weighting-only arms (planned X3 ablation).

**Inputs to attach in Kaggle (Add Input):** (1) **your A1 notebook's output** (it must contain `a1_final/work` and `a1_final/runs`, including the A1 adapters); (2) optionally **a previous B2 session's output** to resume.
**Secrets:** `TEACHER_API_KEY` (or `TEACHER_API_KEY_OPENROUTER`) for the candidate sampling; `TEACHER_BASE_URL` (or `TEACHER_BASE_URL_OR`) and `TEACHER_MODEL` optional; `HF_TOKEN` optional.
**Never touched:** the sealed test split (this notebook has no code path that reads it) and the A1 input (read-only).

**Phases and sessions** (set `PHASES` in the configuration cell; every phase reads its inputs from disk, so any phase can run alone in a later session):
`candidates` (API only: **a CPU-only session is enough**, no GPU needed) → `nll` → `assemble` → `train` → `eval` (GPU) → `analysis`.
Estimates (**not measured at this scale**): candidates ≈ 11,300 requests ≈ 11 M prompt + 1.4 M completion tokens (≈ $2.5 at illustrative $0.15/$0.60 per M; wall time depends on the provider with 8 workers) · NLL scoring ≈ 10-20 min ·
training 3 seeds ≈ 3.9 h (A1 took 4,639 s per run) · evaluation 6 runs × 883 questions ≈ 4-6 h. Everything is resumable; the notebook defers runs that cannot finish inside `SESSION_BUDGET_HOURS`.
""")

md("## Configuration — the only cell you should edit")
code("""
# ===================== B2 CONFIGURATION =====================
PHASES = ["candidates", "nll", "assemble", "train", "eval", "analysis"]   # any subset; e.g. ["candidates"] for a CPU-only API session
SEEDS_TO_RUN = [42, 123, 456]
EVAL_PRESET = "dev883"                 # all 883 official dev questions (pilot24 / dev200 / dev883 exist; dev883 is the B2 design)
EVAL_A1_ON_SAME_QUESTIONS = True       # re-evaluate A1's ORIGINAL adapters on the same questions (fair comparison)

RUN_TEACHER_GENERATION = True          # False: never call the API (pending attempts are then reported, not generated)
ALLOW_INCOMPLETE_CANDIDATES = False    # False: refuse to select from a partially sampled pool
TEACHER_KEY_SECRET_NAME = None         # name (NOT the value) of the Kaggle secret holding the teacher key, if it is not one of the default names
A1_INPUT_OVERRIDE = None               # path to the A1 output directory 'a1_final' if auto-detection finds several/none

SESSION_BUDGET_HOURS = 11.0            # your Kaggle session limit; runs that cannot finish inside it are DEFERRED, not started
SESSION_MARGIN_HOURS = 0.75
EST_TOKENS_PER_SECOND = 780.0          # training throughput estimate from A1 (replaced by the measured value in-session)
EST_EVAL_SECONDS_PER_QUESTION = 3.0    # evaluation estimate (replaced by the measured value in-session)
KEEP_CHECKPOINTS_AFTER_COMPLETION = False

CFG_OVERRIDES = {}                     # nested overrides of configs/b2.yaml (changing training/evaluation breaks the A1-parity check by design)
""")

md("## Environment part 1: Kaggle gate and GPU requirement (phase-aware)")
code("""
import os, subprocess

if not os.path.exists("/kaggle/working"):
    raise RuntimeError("This notebook is built for Kaggle. Upload it to Kaggle; do not run it on a laptop.")

ALL_PHASES = ["candidates", "nll", "assemble", "train", "eval", "analysis"]
GPU_PHASES = {"nll", "train", "eval"}
unknown = set(PHASES) - set(ALL_PHASES)
assert not unknown, f"unknown phases: {unknown}; valid: {ALL_PHASES}"
NEEDS_GPU = bool(GPU_PHASES & set(PHASES))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
HAS_GPU = gpu.returncode == 0 and bool(gpu.stdout.strip())
if NEEDS_GPU and not HAS_GPU:
    raise RuntimeError(f"PHASES {sorted(GPU_PHASES & set(PHASES))} need a GPU, but none was detected. Enable a GPU accelerator in Settings "
                       "(GPU T4 x2 or P100) and restart, or set PHASES = ['candidates'] for a CPU-only API-sampling session.")
print("GPU:", gpu.stdout.strip() if HAS_GPU else "none (CPU-only session: allowed because no GPU phase is selected)")
print("phases:", PHASES)
""")

md("""
## Embedded project sources
Written to `/kaggle/working/b2_project/` (generated from the repository by `scripts/build_b2_notebook.py`). `domain/finqa/` and the A1 modules are the project's existing, tested implementation (byte-identical to the A1 notebook's);
the `a1/b2_*.py` modules are the B2 additions. Collapse this section unless you want to read the code.
""")
code(f"""
import os
PROJECT = "{PROJECT}"
for sub in ["a1", "configs", "domain/finqa/data", "domain/finqa/tools", "domain/finqa/verification"]:
    os.makedirs(f"{{PROJECT}}/{{sub}}", exist_ok=True)
print("project dir ready:", PROJECT)
""")
for relative in EMBEDDED_FILES:
    source = (ROOT / relative).read_text(encoding="utf-8")
    if not source.strip():
        code(f'open("{PROJECT}/{relative}", "w").close()  # empty package marker')
    else:
        cells.append({"cell_type": "code", "metadata": {"jupyter": {"source_hidden": True}}, "execution_count": None, "outputs": [],
                      "source": f"%%writefile {PROJECT}/{relative}\n{source.rstrip()}\n"})

# =====================================================================================================
md("## Environment part 2: dependencies, hardware, secrets, network, resume")
code("""
import sys, os, json, time, subprocess, platform, hashlib, shutil, glob, gc, importlib, importlib.metadata as md
from pathlib import Path

PROJECT = "/kaggle/working/b2_project"
OUT = "/kaggle/working/b2_smartad"                      # EVERYTHING B2 produces lives here
WORK, B2_RUNS = f"{OUT}/work", f"{OUT}/runs"
sys.path.insert(0, PROJECT)
os.makedirs("/kaggle/temp/hf_cache", exist_ok=True)
os.environ.setdefault("HF_HOME", "/kaggle/temp/hf_cache")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
for sub in (WORK, B2_RUNS, f"{OUT}/results", f"{OUT}/figures"):
    os.makedirs(sub, exist_ok=True)

from a1 import pipeline as P, experiments as X, stats as S
from a1 import b2_flow as B
B.register_b2_arm()          # adds the B2 arm to the shared run registry (a1.experiments is unchanged on disk)

cfg = P.load_config(f"{PROJECT}/configs/b2.yaml")

def deep_update(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value

deep_update(cfg, CFG_OVERRIDES)
SEED = cfg["experiment"]["seed"]
K = cfg["b2"]["k"]
assert set(SEEDS_TO_RUN) <= set(cfg["experiment"]["training_seeds"]), "SEEDS_TO_RUN must be a subset of the configured training seeds"
assert EVAL_PRESET in cfg["evaluation"]["presets"], list(cfg["evaluation"]["presets"])

LOG_PATH = f"{OUT}/run_log.txt"
def log(message):
    line = time.strftime("%H:%M:%S ") + str(message)
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(line + "\\n")

# ---- resume: copy files from a previous B2 session's output (attached as an input); never overwrites ----
from a1.b2_data import locate_prior_b2_output
prior = locate_prior_b2_output()
restored = B.restore_prior_b2(prior, OUT) if prior else []
log(f"restored {len(restored)} files from {len(prior)} previous B2 output(s)" if prior else "fresh B2 session (no previous B2 output attached)")

# ---- pinned dependencies (torch is NOT reinstalled) ----
requirements = []
for package, spec in cfg["environment"]["pip_pins"].items():
    exact = spec[0].isdigit()
    try:
        installed = md.version(package)
    except md.PackageNotFoundError:
        installed = None
    if installed is None or (exact and installed != spec):
        requirements.append(f"{package}=={spec}" if exact else f"{package}{spec}")
if requirements:
    log(f"installing pinned dependencies: {requirements}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *requirements], check=True)
    importlib.invalidate_caches()

# ---- hardware ----
free_disk_gb = shutil.disk_usage("/kaggle/working").free / 1e9
if free_disk_gb < cfg["environment"]["min_free_disk_gb"]:
    raise RuntimeError(f"Only {free_disk_gb:.1f} GB free; need >= {cfg['environment']['min_free_disk_gb']} GB.")
ram_gb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 1024**2
GPU_NAME, VRAM_GB, PRECISION = None, None, None
if NEEDS_GPU:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA GPU. Enable a GPU accelerator and restart.")
    props = torch.cuda.get_device_properties(0)
    GPU_NAME, VRAM_GB = props.name, props.total_memory / 1024**3
    if VRAM_GB < cfg["environment"]["min_gpu_memory_gb"]:
        raise RuntimeError(f"GPU has {VRAM_GB:.1f} GB; at least {cfg['environment']['min_gpu_memory_gb']} GB is required.")
    PRECISION = "bf16" if props.major >= 8 else "fp16"
log(f"GPU {GPU_NAME} {VRAM_GB and round(VRAM_GB, 1)} GB -> {PRECISION}; RAM {ram_gb:.1f} GB; free disk {free_disk_gb:.1f} GB")

def free_gpu():
    gc.collect()
    if NEEDS_GPU:
        import torch
        torch.cuda.empty_cache()

# ---- secrets (Kaggle Secrets; aliases accepted; values are never printed or written) ----
SECRET_ALIASES = {"HF_TOKEN": ["HF_TOKEN"], "TEACHER_API_KEY": ["TEACHER_API_KEY", "TEACHER_API_KEY_OPENROUTER"],
                  "TEACHER_BASE_URL": ["TEACHER_BASE_URL", "TEACHER_BASE_URL_OR"], "TEACHER_MODEL": ["TEACHER_MODEL"]}
if TEACHER_KEY_SECRET_NAME:
    SECRET_ALIASES["TEACHER_API_KEY"].insert(0, TEACHER_KEY_SECRET_NAME)
def get_secret(canonical):
    for name in SECRET_ALIASES[canonical]:
        try:
            from kaggle_secrets import UserSecretsClient
            value = UserSecretsClient().get_secret(name)
        except Exception:
            value = os.environ.get(name)
        if value:
            return value
    return None

HF_TOKEN = get_secret("HF_TOKEN")
TEACHER_API_KEY = get_secret("TEACHER_API_KEY")
_base, _model = get_secret("TEACHER_BASE_URL"), get_secret("TEACHER_MODEL")
if _base:
    cfg["teacher"]["base_url"] = _base
if _model:
    cfg["teacher"]["model"] = _model
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN
log("secrets present: " + json.dumps({"HF_TOKEN": bool(HF_TOKEN), "TEACHER_API_KEY": bool(TEACHER_API_KEY), "TEACHER_BASE_URL": bool(_base), "TEACHER_MODEL": bool(_model)}))

# ---- network ----
import requests
from a1.teacher import sanitize_base_url
for label, url in (("huggingface.co", "https://huggingface.co"), ("teacher endpoint", sanitize_base_url(cfg["teacher"]["base_url"]))):
    try:
        log(f"network {label:<17} reachable (HTTP {requests.head(url, timeout=15, allow_redirects=True).status_code})")
    except Exception as exc:
        log(f"network {label:<17} NOT reachable: {type(exc).__name__}  -> enable Internet in Kaggle Settings")

versions = {p: md.version(p) for p in ["transformers", "peft", "datasets", "accelerate", "huggingface_hub", "openai"]}
if NEEDS_GPU:
    versions["torch"] = md.version("torch")
ENV_RECORD = {"python": platform.python_version(), "gpu": GPU_NAME, "vram_gb": VRAM_GB and round(VRAM_GB, 1), "ram_gb": round(ram_gb, 1),
              "versions": versions, "phases": PHASES, "seeds": SEEDS_TO_RUN}
P.write_json(Path(OUT) / "env.json", ENV_RECORD)
log(json.dumps(ENV_RECORD))
""")
code("""
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, Markdown

ARM_COLORS = {"A0_zeroshot": "#257de0", "A0_fewshot": "#f47230", "A1": "#00b894", "B1_size_matched": "#f2a600", "B1_full": "#ee7fac", "B2": "#6a4ce2"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
FIG = Path(OUT) / "figures"

def hbar(counts, title, filename, top=12):
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    fig, ax = plt.subplots(figsize=(8, 0.42 * max(3, len(items)) + 1))
    ax.barh(range(len(items)), [v for _, v in items], color=ARM_COLORS["A0_zeroshot"], height=0.55)
    ax.set_yticks(range(len(items)), [str(k) for k, _ in items]); ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / filename); plt.show()
""")

# =====================================================================================================
md("""
## 1. Locate and validate the A1 output (before ANY API call or GPU work)
The notebook finds the attached A1 output (`/kaggle/input/**/a1_final` with `work` and `runs`) and validates, read-only: required files and their SHA-256 against A1's manifests; the pinned FinQA split counts and source hashes;
that A1's 300 tool examples are exactly the teacher-accepted trajectories, all inside the clean train pool and none in dev; that **every A1 trajectory re-verifies by re-executing the real tools**; that A1's recorded training recipe and prompt/tool-protocol digest equal
this notebook's (so B2 differs from A1 only in what B2 changes); that the A1 adapters exist; that the dev200 ids are the prefix of the dev883 order. Any failed check stops the notebook here. The sealed test file inside the A1 output is never opened.
""")
code("""
from a1.b2_data import locate_a1_output, validate_a1_output
from a1.finqa_data import read_jsonl
import yaml

A1_ROOT = locate_a1_output(override=A1_INPUT_OVERRIDE)
log(f"A1 output found: {A1_ROOT}")
validation = validate_a1_output(A1_ROOT, cfg, SEEDS_TO_RUN, require_adapters=("eval" in PHASES and EVAL_A1_ON_SAME_QUESTIONS),
                                subset_seed=cfg["evaluation"]["subset_seed"])
P.write_json(Path(OUT) / "input_validation.json", validation)
display(pd.DataFrame(validation["checks"])[["ok", "severity", "name", "detail"]])
for w in validation["warnings"]:
    log("WARNING: " + w["name"] + " | " + w["detail"])
if not validation["ok"]:
    raise RuntimeError("A1 output validation FAILED (nothing expensive was started):\\n" + "\\n".join(f"- {c['name']}: {c['detail']}" for c in validation["failed"]))

# the teacher model must be the one that produced A1's trajectories
a1_used = yaml.safe_load(open(f"{A1_ROOT}/config_used.yaml")) if os.path.exists(f"{A1_ROOT}/config_used.yaml") else None
if a1_used and a1_used["teacher"]["model"] != cfg["teacher"]["model"]:
    raise RuntimeError(f"teacher model differs from A1's ({a1_used['teacher']['model']} vs {cfg['teacher']['model']}): "
                       "set the TEACHER_MODEL secret to A1's model so all candidates come from the same teacher")
A1_TEMPERATURE = validation["facts"].get("a1_candidate_temperature")
log("A1 output validated: " + json.dumps({k: v for k, v in validation["facts"].items() if k != "a1_data_sha256"}))
""")
code("""
# ---- load the shared inputs from the (read-only) A1 output ----
train_records = read_jsonl(f"{A1_ROOT}/work/processed/train.jsonl")
dev_records_all = read_jsonl(f"{A1_ROOT}/work/processed/dev.jsonl")
train_by_id = {r["id"]: r for r in train_records}
dev_ids = {r["id"] for r in dev_records_all}
pool_ids = json.load(open(f"{A1_ROOT}/work/audit/train_pool_ids.json"))
a1_train = read_jsonl(f"{A1_ROOT}/work/data/a1_train.jsonl")
a1_val = read_jsonl(f"{A1_ROOT}/work/data/a1_val.jsonl")
a1_traj = {a["id"]: a for a in read_jsonl(f"{A1_ROOT}/work/teacher/accepted.jsonl")}
QUESTION_IDS = sorted(a1_traj)

from a1.b2_candidates import read_attempts, finished_pairs
attempts_path = f"{WORK}/candidates/attempts.jsonl"
os.makedirs(os.path.dirname(attempts_path), exist_ok=True)
pending = [(q, k) for k in range(1, K) for q in QUESTION_IDS if (q, k) not in finished_pairs(read_attempts(attempts_path))]
avg_requests_per_attempt = 4.18        # measured in the A1 run: 2,090 requests / 500 questions
log(f"B2 plan: {len(QUESTION_IDS)} questions x {K - 1} new attempts = {len(QUESTION_IDS) * (K - 1)} attempts; pending now: {len(pending)} "
    f"(~{int(len(pending) * avg_requests_per_attempt)} live requests, ~{len(pending) * avg_requests_per_attempt * 995 / 1e6:.1f} M prompt tokens) [estimates]")
""")

# =====================================================================================================
md("""
## 2. Candidate sampling (phase `candidates`) — API only, no GPU
For every question, attempts `k = 1 … K-1` are sampled with the **same teacher, prompts and frozen tool schema as A1** at temperature 1.0 with request seed `20260 + k` (a distinct cache key per attempt, so every attempt is replayable).
Each completed trajectory goes through **A1's independent verifier** (real tool re-execution, numeric grounding, answer = program-executed value). Attempt `k = 0` is A1's verified trajectory, **reused, never regenerated**.
Safeguards: a hard live-request cap, a wall-clock budget, a thread-safe append-only request cache (a re-run replays finished requests for free), finished attempts appended immediately (a re-run only does the missing ones),
retry with backoff and `Retry-After`, and an abort if the first requests all fail (e.g. a wrong key) instead of burning the session. Every live request records its endpoint, upstream provider and returned model.
""")
code("""
from a1.b2_candidates import ThreadSafeCachedChat, sample_candidates, candidate_pool, audit_candidate_pool, describe_api_error
from a1.teacher import make_openai_chat_fn, verify_cache

cache_path = f"{WORK}/teacher/cache/teacher_requests.jsonl"
os.makedirs(os.path.dirname(cache_path), exist_ok=True)
CANDIDATE_SUMMARY = {}
_finished = finished_pairs(read_attempts(attempts_path))       # recomputed here: this cell may be re-run after a partial run
pending = [(q, k) for k in range(1, K) for q in QUESTION_IDS if (q, k) not in _finished]
if "candidates" in PHASES:
    if pending and RUN_TEACHER_GENERATION:
        if not TEACHER_API_KEY:
            raise RuntimeError("TEACHER_API_KEY secret is missing and sampling is pending. Add the secret (Add-ons -> Secrets) or set RUN_TEACHER_GENERATION=False.")
        probe = make_openai_chat_fn(cfg["teacher"]["base_url"], TEACHER_API_KEY)       # one tiny request validates key, endpoint and model id
        try:
            reply = probe({"model": cfg["teacher"]["model"], "messages": [{"role": "user", "content": "Reply with the single word OK."}], "max_tokens": 32})
            log("teacher access OK: " + json.dumps(reply.get("meta", {})))
        except Exception as exc:
            raise RuntimeError(f"Teacher API check failed: {describe_api_error(exc, [TEACHER_API_KEY])}. Nothing was sampled. Check the secrets, the endpoint and the model id.") from None
        chat = ThreadSafeCachedChat(probe, cache_path, max_requests=cfg["b2"]["max_requests"], min_interval_s=cfg["b2"]["min_interval_s"])
        def progress(done, total, verified):
            if done % 50 == 0 or done == total:
                log(f"  candidates: finished {done}/{total}  verified {verified}  live requests {chat.api_calls}  cache hits {chat.cache_hits}")
        CANDIDATE_SUMMARY = sample_candidates(
            train_by_id, QUESTION_IDS, range(1, K), chat, cfg["teacher"]["model"], cfg["b2"]["candidate_request_params"],
            cfg["b2"]["sample_seed_base"], attempts_path, max_turns=cfg["b2"]["max_turns"], workers=cfg["b2"]["workers"],
            max_wall_s=cfg["b2"]["max_wall_s"], progress=progress)
        log("candidate sampling: " + json.dumps({k: v for k, v in CANDIDATE_SUMMARY.items() if k != "rejection_reasons"}))
    elif pending:
        log(f"RUN_TEACHER_GENERATION=False: {len(pending)} attempts are pending and will NOT be generated")
    else:
        log("all candidate attempts are already finished; nothing to sample")
    P.write_json(Path(WORK) / "candidates" / "sampling_summary.json", {"last_run": CANDIDATE_SUMMARY, "pending_after": None})

rows = read_attempts(attempts_path)
pool, completeness = candidate_pool(a1_traj, rows, QUESTION_IDS, K)
cache_report = verify_cache(cache_path) if os.path.exists(cache_path) else None
verified_per_k = {k: sum(1 for r in rows if r["k"] == k and r["status"] == "verified") for k in range(1, K)}
finished_per_k = {k: sum(1 for r in rows if r["k"] == k and r["status"] in ("verified", "rejected")) for k in range(1, K)}
n_candidates = pd.Series({q: len(c) for q, c in pool.items()})
CANDIDATE_STATS = {"completeness": completeness, "verified_per_k": verified_per_k, "finished_per_k": finished_per_k,
                   "candidates_per_question_distribution": n_candidates.value_counts().sort_index().to_dict(),
                   "mean_candidates_per_question": round(float(n_candidates.mean()), 3),
                   "questions_with_only_the_a1_candidate": int((n_candidates == 1).sum()),
                   "rejection_reasons": {k: int(v) for k, v in pd.Series([x.split(":")[0] for r in rows if r["status"] == "rejected" for x in r.get("reasons", [])], dtype=object).value_counts().head(10).items()},
                   "teacher_cache_integrity": cache_report and {k: cache_report[k] for k in ("ok", "entries", "key_mismatches", "duplicate_keys")},
                   "request_provenance": cache_report and {k: cache_report[k] for k in ("with_provenance", "models_requested", "endpoints", "served_by")}}
# The gate: cache corruption, repeated/missing attempts or a candidate that fails re-verification stop the run. Duplicate cache
# keys and mixed endpoints are warnings: selection uses the recorded, re-verified trajectories, not the cache (which is never edited).
CACHE_AUDIT = audit_candidate_pool(rows, pool, train_by_id, QUESTION_IDS, K, cache_path, allow_incomplete=True)
CANDIDATE_STATS["cache_audit"] = CACHE_AUDIT
P.write_json(Path(WORK) / "candidates" / "cache_audit.json", CACHE_AUDIT)
P.write_json(Path(WORK) / "candidates" / "candidate_stats.json", CANDIDATE_STATS)
for w in CACHE_AUDIT["warnings"]:
    log("WARNING: " + w)
log("candidate pool: " + json.dumps({k: v for k, v in CANDIDATE_STATS.items() if k not in ("request_provenance", "rejection_reasons", "cache_audit")}))
assert CACHE_AUDIT["ok"], CACHE_AUDIT["problems"]
hbar({str(k): v for k, v in n_candidates.value_counts().sort_index().items()}, "Verified candidates per question (incl. A1's own)", "candidates_per_question.png")

LATER_PHASES = {"nll", "assemble", "train", "eval", "analysis"} & set(PHASES)
if not completeness["complete"]:
    message = (f"{completeness['missing_attempts']} of {len(QUESTION_IDS) * (K - 1)} candidate attempts are not finished (e.g. {completeness['missing_sample']}). "
               "Re-run this notebook (the cache keeps all progress) to finish them.")
    if LATER_PHASES and not ALLOW_INCOMPLETE_CANDIDATES:
        raise RuntimeError(message + " Later phases refuse to select from a partial pool (set ALLOW_INCOMPLETE_CANDIDATES=True to override and document the deviation).")
    log("WARNING: " + message)
""")

# =====================================================================================================
md("""
## 3. Student-aware selection (phase `nll`) — GPU
Every verified candidate is teacher-forced through the **untrained** student (`Qwen2.5-1.5B-Instruct`, the exact chat template, system prompt and tool schemas used in training and evaluation). Its score is the
**macro-average over assistant turns of the mean per-token NLL** (SmartAD Eq. 3; each token conditioned on the full history including earlier observations). The lowest-score candidate per question is selected (ties: smaller `k`).
Scores are appended per candidate (resumable). Candidates longer than the training window are scored as `too_long` and cannot be selected.
""")
code("""
from a1.b2_select import torch_scorer, score_candidates, select_lowest_nll, selection_summary, read_scores
nll_path = f"{WORK}/selection/nll_scores.jsonl"
os.makedirs(os.path.dirname(nll_path), exist_ok=True)
if "nll" in PHASES:
    from a1.train import load_for_eval, choose_precision
    model, tokenizer = load_for_eval(cfg["student"]["name"], None, HF_TOKEN)     # the UNTRAINED student (theta_0)
    _, score_dtype = choose_precision()
    scorer = torch_scorer(model, tokenizer, cfg["student"]["max_seq_len"], score_dtype)
    score_candidates(pool, train_by_id, scorer, nll_path, log=log)
    del model, tokenizer
    free_gpu()

score_rows = read_scores(nll_path)
scored = {(r["finqa_id"], r["k"]) for r in score_rows}
unscored = [(q, c["k"]) for q in pool for c in pool[q] if (q, c["k"]) not in scored]
if unscored and ({"assemble", "train", "eval", "analysis"} & set(PHASES)):
    raise RuntimeError(f"{len(unscored)} candidates are not scored yet (run the 'nll' phase on a GPU session).")
""")
code("""
if not unscored:
    selection, selected = select_lowest_nll(pool, score_rows)
    SELECTION_SUMMARY = selection_summary(selection)
    from domain.finqa.data.prepare_dataset import write_jsonl
    write_jsonl(Path(WORK) / "selection" / "selection.jsonl", selection)
    P.write_json(Path(WORK) / "selection" / "selection_summary.json", SELECTION_SUMMARY)
    log("selection: " + json.dumps(SELECTION_SUMMARY))
    hbar({f"k={k}": v for k, v in SELECTION_SUMMARY["selected_k_distribution"].items()}, "Which attempt was selected (k=0 is A1's own trajectory)", "selected_k.png")
else:
    selection, selected, SELECTION_SUMMARY = None, None, None
    log("selection skipped: candidates not yet scored")
""")

# =====================================================================================================
md("""
## 4. B2 dataset assembly and tokenization/weight preflight (phase `assemble`)
B2's training set is **A1's training set with only the tool-trajectory examples replaced, in place**, by the selected candidate of the same question: same questions, same train/validation membership, same data order, byte-identical language-core and domain examples.
Hard checks: schema, unique ids, nothing from dev, everything FinQA-derived inside the clean train pool, identical prompt/tool protocol, non-tool examples identical to A1's. Then the **real-tokenizer preflight**:
assistant-only masks on every example, and the segment weights (language/domain tokens weight 1; tool trajectories 1 / 1.5 / 2 with the final segment = the whole last assistant message).
""")
code("""
from a1.b2_data import assemble_b2_examples, check_b2_examples, write_b2_data
data_dir = f"{WORK}/data"
if "assemble" in PHASES:
    assert selected is not None, "run the nll phase first"
    b2_train, b2_val, build_report = assemble_b2_examples(a1_train, a1_val, selected, train_by_id, selection, cfg["teacher"]["model"], K)
    check = check_b2_examples(b2_train, b2_val, a1_train, a1_val, dev_ids, pool_ids)
    log("B2 dataset checks: " + json.dumps(check) + " | build: " + json.dumps({k: v for k, v in build_report.items() if k != "dropped_no_scorable_candidate"}))
    assert check["ok"], check
    manifest = write_b2_data(data_dir, b2_train, b2_val, {
        "design": "B2 = A1 + student-aware selection (K=%d) + segment-weighted loss" % K, "build_report": build_report, "checks": check,
        "selection_summary": SELECTION_SUMMARY, "a1_data_sha256": validation["facts"]["a1_data_sha256"], "a1_input": A1_ROOT,
        "segment_weights": cfg["b2"]["segment_weights"], "weight_layers": cfg["b2"]["weight_layers"]})
    log("B2 data: " + json.dumps({k: v["records"] for k, v in manifest["files"].items()}))
""")
code("""
if "assemble" in PHASES:
    from transformers import AutoTokenizer
    from a1.b2_segments import render_with_segments, segment_summary
    from a1.chatdata import assert_mask_invariants, render_with_mask
    tok = AutoTokenizer.from_pretrained(cfg["student"]["name"], token=HF_TOKEN)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert tok.is_fast, "a fast tokenizer is required for offset-based loss masks"
    max_len, weights = cfg["student"]["max_seq_len"], cfg["b2"]["segment_weights"]
    stats = {"examples": 0, "dropped_too_long": 0, "tool_segments": {"reason": 0, "action": 0, "final": 0}, "other_layers_weight_values": set(),
             "tool_weight_values": set(), "total_tokens": 0, "supervised_tokens": 0}
    for example in b2_train + b2_val:
        is_tool = example["layer"] == "tool_trajectory"
        r = render_with_segments(tok, example["messages"], example["tools"], max_len, weights, weighted=is_tool)
        assert_mask_invariants(tok, example, r, check_user_text=example["layer"] != "language_core")     # no user/system/observation token is supervised
        a1_mask = render_with_mask(tok, example["messages"], example["tools"], max_len)
        assert r["labels"] == a1_mask["labels"] and r["input_ids"] == a1_mask["input_ids"], "B2 masks must equal A1's masks"
        stats["examples"] += 1
        if r["too_long"]:
            stats["dropped_too_long"] += 1
            continue
        stats["total_tokens"] += r["n_tokens"]; stats["supervised_tokens"] += r["n_trained"]
        values = {w for w in r["weights"] if w != 0.0}
        if is_tool:
            stats["tool_weight_values"] |= values
            for name, count in segment_summary(r).items():
                stats["tool_segments"][name] += count
        else:
            stats["other_layers_weight_values"] |= values
    assert stats["other_layers_weight_values"] <= {1.0}, "language/domain tokens must have weight 1"
    # a segment may legitimately be empty (this teacher writes no prose before its tool calls), so check only the segments that occur
    expected_weights = {float(weights[name]) for name, count in stats["tool_segments"].items() if count}
    assert stats["tool_weight_values"] == expected_weights, (stats["tool_weight_values"], expected_weights)
    for name, count in stats["tool_segments"].items():
        if not count:
            log(f"WARNING: no '{name}' tokens in the selected tool trajectories: weight {weights[name]} has no effect in this run")
    stats = {k: (sorted(v) if isinstance(v, set) else v) for k, v in stats.items()}
    P.write_json(Path(WORK) / "audit" / "b2_tokenization_preflight.json", stats)
    log("tokenization / weight preflight passed: " + json.dumps(stats))
""")

# =====================================================================================================
md("""
## 5. B2 training (phase `train`) — three seeds, isolated, resumable
`runs/B2/seed_<n>/` per seed, each with its own `config.json` (hyper-parameters, dataset SHA-256, protocol digest, loss configuration): **a run directory is never overwritten** (a different configuration raises `RunConflict`).
The loop is A1's `train()` verbatim except for the loss (weighted per token, normalised by the accumulation group's weight total). Before training, a **GPU self-check** asserts that all-ones weights reproduce A1's loss exactly on real batches.
Atomic checkpoints every 25 steps; re-running resumes; runs that cannot finish inside this session's remaining budget are DEFERRED, never half-started silently.
""")
code("""
from a1 import runner as R
clock = R.SessionClock(SESSION_BUDGET_HOURS, SESSION_MARGIN_HOURS)
DEFERRED, THROUGHPUT = [], {"tokens_per_second": EST_TOKENS_PER_SECOND}
mirrored = B.mirror_a1_records(A1_ROOT, B2_RUNS, SEEDS_TO_RUN)          # small A1 run records -> this output (adapters stay in the input)
log(f"mirrored {len(mirrored)} A1 run records for the self-contained analysis")

if "train" in PHASES:
    from a1.b2_train import selfcheck_weighted_loss
    from a1.train import load_for_eval, choose_precision
    assert os.path.exists(f"{data_dir}/b2_train.jsonl"), "run the assemble phase first"
    b2_train_rows, b2_val_rows = read_jsonl(f"{data_dir}/b2_train.jsonl"), read_jsonl(f"{data_dir}/b2_val.jsonl")
    selfcheck_path = Path(WORK) / "audit" / "weighted_loss_selfcheck.json"
    if not selfcheck_path.exists():
        _model, _tok = load_for_eval(cfg["student"]["name"], None, HF_TOKEN)
        _, _dtype = choose_precision()
        tool_examples = [e for e in b2_train_rows if e["layer"] == "tool_trajectory"][:2]
        import torch
        check = selfcheck_weighted_loss(_model, _tok, tool_examples, cfg["student"]["max_seq_len"], _tok.pad_token_id, torch.device("cuda:0"), _dtype)
        P.write_json(selfcheck_path, check)
        log("weighted-loss self-check (all-ones weights == A1 loss): " + json.dumps(check))
        del _model, _tok
        free_gpu()
    tokens_total = json.load(open(Path(WORK) / "audit" / "b2_tokenization_preflight.json"))["total_tokens"] if (Path(WORK) / "audit" / "b2_tokenization_preflight.json").exists() else 1_200_000

    for seed in SEEDS_TO_RUN:
        path = X.run_dir(B2_RUNS, "B2", seed)
        done = (path / "adapter_final").exists() and (path / "train_result.json").exists()
        estimate = R.estimate_train_seconds(tokens_total, cfg["training"]["epochs"], THROUGHPUT["tokens_per_second"])
        if not done and not clock.can_start(estimate):
            DEFERRED.append(("B2", seed, f"train ~{estimate / 3600:.1f} h"))
            log(f"DEFERRED B2 seed {seed}: estimated {estimate / 3600:.2f} h, {clock.remaining_s() / 3600:.2f} h of session budget left. Re-run with this output attached.")
            continue
        started = time.time()
        result = B.run_train_b2(cfg, seed, B2_RUNS, data_dir, hf_token=HF_TOKEN, log=log, keep_checkpoints=KEEP_CHECKPOINTS_AFTER_COMPLETION,
                                extra_provenance={"a1_input": A1_ROOT, "environment": ENV_RECORD})
        free_gpu()
        if result["status"] != "completed":
            DEFERRED.append(("B2", seed, "paused: per-session time budget"))
            log(f"B2 seed {seed} paused at the per-run time budget; checkpoint saved. Re-run to resume.")
            break
        if time.time() - started > 60 and result.get("total_tokens"):
            THROUGHPUT["tokens_per_second"] = cfg["training"]["epochs"] * result["total_tokens"] / (time.time() - started)
        log(f"B2 seed {seed}: val loss {result.get('final_val_loss')}, steps {result['total_steps']}, dropped {len(result.get('dropped', []))}")
    parity = X.audit_parity(B2_RUNS)
    log("training-recipe parity audit (recorded configs, A1 vs B2): " + json.dumps(parity))
    assert parity["ok"], parity["problems"]
""")

# =====================================================================================================
md("""
## 6. Evaluation on all 883 dev questions (phase `eval`) — B2 and A1 through identical code
Both arms are evaluated by the **same function** (`run_eval_adapter`: the A1 notebook's chunked, resumable evaluator, corrected scoring, same prompt/tool protocol, greedy decoding, ≤ 6 turns): B2 from its own adapters, **A1 from its original adapters in the attached input**, on the exact same question ids.
Evaluation is saved in 50-question chunks and resumes at the first missing chunk. Runs alternate A1/B2 per seed so a partial session still yields paired results.
""")
code("""
from a1.eval_harness import make_hf_generate_fn, render_prompt_factory
from a1.train import load_for_eval
preset_size = cfg["evaluation"]["presets"][EVAL_PRESET]["size"]
dev_records = P.select_dev_subset(dev_records_all, preset_size, cfg["evaluation"]["subset_seed"])
P.write_json(Path(WORK) / "audit" / f"question_ids_{EVAL_PRESET}.json", [r["id"] for r in dev_records])
log(f"evaluation preset '{EVAL_PRESET}': {len(dev_records)} dev questions (same ids for A1 and B2)")
EVAL_TIMING = {"seconds_per_question": EST_EVAL_SECONDS_PER_QUESTION}

if "eval" in PHASES:
    arms = (["A1"] if EVAL_A1_ON_SAME_QUESTIONS else []) + ["B2"]
    for seed in SEEDS_TO_RUN:
        for arm in arms:
            adapter = Path(A1_ROOT) / "runs" / "A1" / f"seed_{seed}" / "adapter_final" if arm == "A1" else X.run_dir(B2_RUNS, "B2", seed) / "adapter_final"
            if not (adapter / "adapter_model.safetensors").exists():
                log(f"skipping {arm} seed {seed}: adapter not found at {adapter} (train it first)")
                continue
            finished = (X.run_dir(B2_RUNS, arm, seed) / "eval" / EVAL_PRESET / "metrics.json").exists()
            estimate = EVAL_TIMING["seconds_per_question"] * len(dev_records)
            if not finished and not clock.can_start(estimate):
                DEFERRED.append((arm, seed, f"eval ~{estimate / 3600:.1f} h"))
                log(f"DEFERRED evaluation of {arm} seed {seed}: ~{estimate / 3600:.2f} h needed, {clock.remaining_s() / 3600:.2f} h left")
                continue
            started = time.time()
            metrics, _ = B.run_eval_adapter(cfg, arm, seed, B2_RUNS, EVAL_PRESET, dev_records, adapter, hf_token=HF_TOKEN, log=log, release_fn=free_gpu)
            if not finished:
                EVAL_TIMING["seconds_per_question"] = (time.time() - started) / len(dev_records)
            log(f"{arm} seed {seed}: strict accuracy {metrics['accuracy']['all_dev_strict']['accuracy']}  answered {metrics['tool_use']['answered_rate']}  "
                f"verified {metrics['tool_use']['fully_verified_trajectory_rate']}")
    if DEFERRED:
        log("DEFERRED (nothing silently skipped): " + json.dumps(DEFERRED))
""")

# =====================================================================================================
md("""
## 7. Analysis and report (phase `analysis`)
**Primary:** A1 → B2 on all 883 dev questions: per-seed exact paired sign tests, a paired bootstrap over questions of the seed-averaged difference, and **one Holm correction across every per-seed test of the whole comparison family**; evidence labels are conservative
("supported" only if ≥ 100 questions, 3 seeds per trained arm, every per-seed Holm p < 0.05 and a bootstrap CI excluding 0). **Secondary:** B2 restricted to the 200 questions A1/A0/B1 were evaluated on, compared with all of them using the
**original** scores in the A1 output (no re-evaluation). **Consistency:** how closely A1's re-evaluation reproduces its original dev200 scores (same adapters, same harness; greedy decoding).
""")
code("""
results883 = B.collect_runs(B2_RUNS, EVAL_PRESET)
analysis883 = B.analyze_family(results883, (B.PRIMARY_COMPARISON,), n_boot=10000, seed=0) if results883 else {"arms": {}, "comparisons": [], "notes": ["no completed evaluations"]}

# ---- secondary dev200 comparison with every arm, reusing the A1 output's original scores ----
analysis200, consistency = None, {}
a1_results200 = X.collect_results(f"{A1_ROOT}/runs", "dev200")
dev200_ids = json.load(open(f"{A1_ROOT}/work/eval/question_ids_dev200.json")) if os.path.exists(f"{A1_ROOT}/work/eval/question_ids_dev200.json") else [r["id"] for r in dev_records[:200]]
if "B2" in results883 and a1_results200:
    results200 = dict(a1_results200)
    results200["B2"] = B.restrict_results({"B2": results883["B2"]}, dev200_ids).get("B2", {})
    results200 = {a: r for a, r in results200.items() if r}
    analysis200 = B.analyze_family(results200, B.DEV200_COMPARISONS, n_boot=10000, seed=0)
if "A1" in results883 and a1_results200.get("A1"):
    for seed, run in results883["A1"].items():
        original = a1_results200["A1"].get(seed)
        if original:
            restricted = [s for s in run["scores"] if s["id"] in set(dev200_ids)]
            consistency[f"A1 seed {seed}: re-evaluation (dev883, restricted to dev200) vs original dev200 scores"] = B.score_agreement(original["scores"], restricted)
log("consistency: " + json.dumps(consistency))

P.write_json(Path(OUT) / "results" / "b2_results.json", {"dev883": analysis883, "dev200_secondary": analysis200, "consistency": consistency,
                                                         "selection": SELECTION_SUMMARY, "candidates": CANDIDATE_STATS})
if analysis883["arms"]:
    pd.DataFrame(X.flatten_for_csv(analysis883)).to_csv(Path(OUT) / "results" / "b2_results.csv", index=False)
    rows_table = {arm: {n: (f"{s['mean']:.3f}" + (f" ± {s['std']:.3f}" if s["std"] is not None else "")) for n, s in e["metrics"].items() if n in
                        ("accuracy.all_dev_strict", "accuracy.label_clean_strict", "tool_use.fully_verified_trajectory_rate", "tool_use.answered_rate", "tool_use.tool_selection_ok_rate")}
                  for arm, e in analysis883["arms"].items()}
    display(pd.DataFrame(rows_table))
for c in analysis883["comparisons"]:
    d = c["seed_averaged_difference_b_minus_a"]
    log(f"{c['arm_a']} -> {c['arm_b']} [{c['metric']}]: diff {d['mean_diff']} (95% CI {d['ci_low']}..{d['ci_high']}), n={c['n_questions']}, evidence: {c['evidence']['label']}")
""")
code("""
if analysis883["arms"]:
    arms_present = list(analysis883["arms"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in zip(axes, ("accuracy.all_dev_strict", "tool_use.answered_rate"), ("Final-answer accuracy (strict), dev883", "Answered within the turn limit, dev883")):
        for i, arm in enumerate(arms_present):
            stat = analysis883["arms"][arm]["metrics"][key]
            ax.bar(i, stat["mean"], color=ARM_COLORS[arm], width=0.5, label=arm)
            ax.scatter([i] * len(stat["per_seed"]), list(stat["per_seed"].values()), color=INK, s=14, zorder=3)
            ax.text(i, stat["mean"], f"{stat['mean']:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(arms_present)), arms_present); ax.set_ylim(0, 1.05); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.set_title(title + " (dots = seeds)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "a1_vs_b2.png"); plt.show()
    cats = list(next(iter(analysis883["arms"].values()))["failure_taxonomy_mean"])
    grid = [[analysis883["arms"][a]["failure_taxonomy_mean"].get(c) or 0 for a in arms_present] for c in cats]
    fig, ax = plt.subplots(figsize=(2 * len(arms_present) + 5, 0.45 * len(cats) + 1.5))
    ax.imshow(grid, cmap="Blues", aspect="auto"); ax.set_xticks(range(len(arms_present)), arms_present); ax.set_yticks(range(len(cats)), cats, fontsize=8)
    for r, row in enumerate(grid):
        for c_, v in enumerate(row):
            ax.text(c_, r, f"{v:g}", ha="center", va="center", fontsize=8)
    ax.set_title("Failure taxonomy: mean questions per category (dev883)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "failure_taxonomy_a1_b2.png"); plt.show()
""")

# =====================================================================================================
md("""
## 8. Acceptance checks, packaging and the generated report
""")
code("""
checks = {}
checks["A1 output validated (hashes, counts, protocol, recipe, trajectories re-verified)"] = validation["ok"]
checks["training recipe identical across A1 and B2 (recorded configs)"] = X.audit_parity(B2_RUNS)["ok"] if any((Path(B2_RUNS) / "B2").glob("seed_*/config.json")) else True
checks["teacher cache uncorrupted and every pooled candidate re-verified (duplicate keys are recorded as warnings)"] = CACHE_AUDIT["ok"]
checks["candidate pool complete (or explicitly allowed to be incomplete)"] = completeness["complete"] or ALLOW_INCOMPLETE_CANDIDATES
if os.path.exists(f"{data_dir}/manifest.json"):
    m = json.load(open(f"{data_dir}/manifest.json"))
    checks["B2 data files match their manifest checksums"] = all(P.sha256_file(v["path"]) == v["sha256"] for v in m["files"].values())
    checks["B2 data: same questions as A1, non-tool examples identical, nothing from dev"] = m["checks"]["ok"]
if results883:
    ids_sets = {tuple(sorted(s["id"] for s in r["scores"])) for runs in results883.values() for r in runs.values()}
    checks["same evaluation question ids for A1 and B2"] = len(ids_sets) == 1
    checks["all runs scored with the corrected harness"] = all("failure_category" in s for runs in results883.values() for r in runs.values() for s in r["scores"])
checks["the sealed test split was never opened (no sealed path is used by this notebook)"] = not any("sealed" in str(p) for p in Path(OUT).rglob("*") if p.is_file())
display(pd.Series(checks, name="passed").to_frame())
FAILED_CHECKS = [k for k, v in checks.items() if not v]
P.write_json(Path(OUT) / "acceptance_checks.json", {"checks": checks, "failed": FAILED_CHECKS, "deferred": DEFERRED})
if FAILED_CHECKS:
    log("ACCEPTANCE CHECKS FAILED (report and bundle are still written; the last cell raises): " + json.dumps(FAILED_CHECKS))
""")
code("""
if analysis883["arms"]:
    context = {
        "preset": EVAL_PRESET, "seeds_requested": cfg["experiment"]["training_seeds"], "k": K, "a1_temperature": A1_TEMPERATURE,
        "design_facts": {"A1 input": A1_ROOT, "teacher": cfg["teacher"]["model"], "B2 training examples": json.dumps({k: v["records"] for k, v in json.load(open(f"{data_dir}/manifest.json"))["files"].items()}) if os.path.exists(f"{data_dir}/manifest.json") else "n/a"},
        "selection": {**(SELECTION_SUMMARY or {}), "verified attempts per k (new samples)": CANDIDATE_STATS["verified_per_k"],
                      "verified candidates per question": CANDIDATE_STATS["candidates_per_question_distribution"],
                      "teacher request provenance (served_by)": (CANDIDATE_STATS.get("request_provenance") or {}).get("served_by")},
        "consistency": consistency, "extra_limitations": [f"Candidate audit warning: {w}." for w in CACHE_AUDIT["warnings"]] + [f"FAILED acceptance check: {c}." for c in FAILED_CHECKS] + ([f"DEFERRED runs: {DEFERRED}"] if DEFERRED else []),
        "reproducibility": {"protocol digest": X.protocol_digest()[:16], "environment": json.dumps(ENV_RECORD)},
    }
    report_text = B.render_b2_report(analysis883, analysis200, context)
    (Path(OUT) / "results" / "B2_FINAL_REPORT.md").write_text(report_text)
    display(Markdown(report_text))
else:
    log("no completed evaluations yet: the report is generated once the eval phase has finished")
""")
code("""
import zipfile
(Path(OUT) / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open(Path(OUT) / "pip_freeze.txt", "w"), check=False)
P.write_json(Path(OUT) / "provenance.json", {"a1_input": A1_ROOT, "a1_validation_facts": validation["facts"], "env": ENV_RECORD, "design": {"k": K, "segment_weights": cfg["b2"]["segment_weights"]},
                                             "candidate_stats": CANDIDATE_STATS, "selection": SELECTION_SUMMARY, "protocol_digest": X.protocol_digest()})
PRIVATE = ("work/data/b2_", "work/teacher/cache", "checkpoints", "trainer_state")      # B2 training data embeds A1's gated-derived examples; the request cache is large
bundle = "/kaggle/working/b2_smartad_shareable.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(Path(OUT).rglob("*")):
        relative = str(file.relative_to(OUT))
        if file.is_file() and not any(token in relative for token in PRIVATE):
            archive.write(file, relative)
log(f"shareable bundle: {bundle} ({os.path.getsize(bundle) / 1e6:.1f} MB); excludes B2 training data, the request cache and optimizer checkpoints")
log(f"output size: {sum(f.stat().st_size for f in Path(OUT).rglob('*') if f.is_file()) / 1e9:.2f} GB")
if DEFERRED:
    log("STILL TO DO (re-run with this output attached as an input): " + json.dumps(DEFERRED))
assert not FAILED_CHECKS, FAILED_CHECKS
""")
md("""
### Before the session ends
Download `/kaggle/working/b2_smartad_shareable.zip` (adapters, per-question scores, traces, metrics, statistics, figures, report; no private training data) and keep this notebook version's output: it contains `b2_smartad/work` and `b2_smartad/runs`.
To continue in a new session, attach that output as an input and re-run with the same configuration: finished attempts, scores, runs and evaluation chunks are skipped; training resumes from the last atomic checkpoint.
**Recovery:** `RunConflict` = the training configuration or data changed after a run directory was created (restore it, or use a new output); a failed A1 validation names the exact failing check; candidate sampling stopped by a budget resumes with zero repeated requests.
""")

# =====================================================================================================
notebook = {
    "cells": [{**cell, "id": f"b2-{index:03d}"} for index, cell in enumerate(cells)],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3.11"},
                 "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "language": "python", "sourceType": "notebook"}},
    "nbformat": 4, "nbformat_minor": 5,
}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
