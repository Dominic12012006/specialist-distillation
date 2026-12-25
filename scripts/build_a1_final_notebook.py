#!/usr/bin/env python3
"""Generate notebooks/A1_FINAL_COMPLETE.ipynb from the tested repository sources.

Every module under ``a1/`` and ``domain/finqa/`` plus ``configs/a1_final.yaml`` is embedded verbatim as
``%%writefile`` cells, so Kaggle needs nothing from GitHub. Re-run this script after editing any source file;
``tests/pipeline/test_notebook.py`` fails if the notebook is out of sync with the sources.
This script only writes JSON; it never executes notebook code.
"""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "A1_FINAL_COMPLETE.ipynb"
PROJECT = "/kaggle/working/a1_project"

DOMAIN_FILES = [
    "domain/finqa/__init__.py", "domain/finqa/data/__init__.py", "domain/finqa/data/prepare_dataset.py",
    "domain/finqa/tools/__init__.py", "domain/finqa/tools/calculate.py", "domain/finqa/tools/search_report.py",
    "domain/finqa/verification/__init__.py", "domain/finqa/verification/answer_verifier.py",
]
EMBEDDED_FILES = DOMAIN_FILES + sorted(f"a1/{p.name}" for p in (ROOT / "a1").glob("*.py")) + ["configs/a1_final.yaml"]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": textwrap.dedent(text).strip("\n")})


# =====================================================================================================
# SECTION 1 — Introduction
# =====================================================================================================
md("""
# A1 FINAL — complete Kaggle notebook (Distilled Specialist AI)

**One self-contained notebook, run top to bottom, that completes the whole A1 experiment:** data acquisition and audits →
verified teacher tool trajectories → A1 / B1 datasets → A0 baselines → LoRA training for **3 seeds** →
evaluation on **identical dev questions** with the corrected harness → statistics → comparison tables and plots →
artifact packaging → automatic final report → a guarded, auditable sealed-test stage.

Student: `Qwen/Qwen2.5-1.5B-Instruct`. Tools: `search_report(query)` and `calculate(expression)` (the project's tested implementations,
embedded below). Nothing needs to be edited except the **configuration cell** in Section 2.

## 1. Scope and methodology

| Arm | What it is | Trained? |
|---|---|---|
| **A0 zero-shot** | untrained base model through the tool protocol | no |
| **A0 few-shot** | untrained base model with 2 verified, tool-executed demonstrations in the prompt | no |
| **A1** | **data-level distillation:** LoRA on language core (public teacher data, SmolTalk) + audited domain reasoning (Fino1) + **execution-verified teacher tool trajectories** | yes, seeds 42, 123, 456 |
| **B1 size-matched** | **human-supervised baseline:** FinQA gold programs converted to `calculate()` trajectories, same number of questions as A1's tool layer | yes, 3 seeds |
| **B1 full** | same, all verified gold-program trajectories | yes, 3 seeds |

All trained arms use the **same recipe** (LoRA r=32, 3 epochs, lr 2e-4, effective batch 16, assistant-only loss mask); the recipe is stored
in every run's `config.json` and audited for parity in Section 14. A1 and B1 differ only in their *data* — by design (B1 has no
language core and no rationale text; this is documented, not hidden).

**Verification means:** every tool call in a training trajectory is *re-executed* by the real tools and reproduces the stored observation,
every number in a `calculate` expression is grounded in an earlier observation, and the final answer equals the *program-executed* FinQA value. No model
certifies another model.

**Fino1 decision (evidence in `docs/A1_FINO1_DECISION.md`).** The pilot's 0/5,499 yield was a **parser defect**: every Fino1 prompt ends with
`Question: <q>\\nAnswer:` and the matcher kept the `Answer:` text. The parser was repaired; **no verification standard was weakened**. Alignment still
requires an exact question match *and* report-number agreement (Jaccard ≥ 0.85, unique), train-split records only, clean FinQA labels, and ground
truth / Response / CoT conclusion all equal to the executed program. If access to the gated dataset is missing, the domain layer is skipped and the
final scope is documented as **language-core + tool-use distillation**.

**Evaluation.** Fixed question ids (seeded subset of the official **dev** split; presets `pilot24` ⊂ `dev200` ⊂ `dev883`), greedy decoding, real tool execution,
the *corrected* `calc_result_matches_gold` metric, a mutually exclusive 11-category failure taxonomy, per-question exports, Wilson intervals,
exact paired sign tests with Holm correction, and paired bootstrap CIs. Claims are labelled **"supported"** only if ≥100 questions, ≥3 seeds, every seed's
Holm-adjusted test significant, and the bootstrap CI excludes 0; otherwise the report says so.

**Sealed test.** Never opened by Sections 2–15. It is read only (i) to build hashed exclusion fingerprints (logged) and (ii) in Section 16 after an explicit freeze
and a typed confirmation. Every read is written to `SEALED_ACCESS_LOG.jsonl` and audited.

**Expected outputs** (all under `/kaggle/working/a1_final/`): `runs/<arm>/<seed>/…` (adapters, configs, traces, per-question scores, metrics),
`work/` (datasets, manifests, audits, teacher cache), `final_results.json/.csv`, `A1_FINAL_REPORT.md`, figures, `a1_final_shareable.zip`.

## Kaggle constraints and the session plan
The complete matrix (≈12–13 GPU-hours **[est.]**; B1-full alone ≈ 8–9 h) does **not** fit one Kaggle session. The notebook never silently skips work:
it estimates each run's duration, starts a run only if it can finish inside `SESSION_BUDGET_HOURS`, lists everything **DEFERRED**, and resumes from
completed runs/checkpoints when you attach the previous output as an input. Suggested sessions: **(1)** data + teacher + A1×3 + A0; **(2)** B1-size-matched×3 + evaluations;
**(3)** B1-full seed 42; **(4–5)** B1-full seeds 123/456 (optional; the report then states how many seeds each arm has). Download `a1_final_shareable.zip` at the end of **every** session.
""")

# =====================================================================================================
md("## 2. Environment setup (part 1: Kaggle + GPU gate, before anything is downloaded)")
code("""
import os, subprocess

if not os.path.exists("/kaggle/working"):
    raise RuntimeError("This notebook is built for Kaggle. Upload it to Kaggle; do not run it on a laptop.")

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise RuntimeError("No GPU detected. In the right-hand Settings panel set Accelerator to 'GPU T4 x2' (or 'GPU P100'), restart, and run again.")
print("GPU(s) detected:\\n" + gpu.stdout)
""")

md("""
## Embedded project sources
Written to `/kaggle/working/a1_project/` (generated from the repository by `scripts/build_a1_final_notebook.py`). `domain/finqa/` is the project's existing, parity-tested
FinQA tool/verifier/data implementation; `a1/` is the A1 pipeline. You do not need to read or edit these cells.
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
        cells.append({"cell_type": "code", "metadata": {"jupyter": {"source_hidden": True}}, "execution_count": None,
                      "outputs": [], "source": f"%%writefile {PROJECT}/{relative}\n{source.rstrip()}\n"})

# =====================================================================================================
md("""
## EXPERIMENT CONFIGURATION — the only cell you should edit
Every experiment choice lives here. Defaults run the complete matrix; to fit a Kaggle session, restrict `ARMS_TO_RUN` / `SEEDS_TO_RUN`
(completed runs are skipped automatically in later sessions).
""")
code("""
# ===================== EXPERIMENT CONFIGURATION =====================
ARMS_TO_RUN = ["A0_zeroshot", "A0_fewshot", "A1", "B1_size_matched", "B1_full"]   # any subset
SEEDS_TO_RUN = [42, 123, 456]          # training seeds for the trained arms (A0 arms are deterministic)
EVAL_PRESET = "dev200"                 # "pilot24" (reproduces the pilot's 24 questions) | "dev200" (default) | "dev883" (all dev)

RUN_TEACHER_GENERATION = True          # False: replay the cache only (zero API requests); missing trajectories are reported
ALLOW_MISSING_TEACHER = False          # True lets the run continue with NO tool layer (smoke test only; NOT a valid A1)
RUN_TRAINING = True
RUN_EVAL = True
FINO1_REQUIRED = False                 # True: stop if the gated Fino1 data is unavailable (otherwise: language-core + tool scope)

SESSION_BUDGET_HOURS = 11.0            # Kaggle GPU session limit you have; runs that cannot finish inside it are DEFERRED, not started
SESSION_MARGIN_HOURS = 0.75            # safety margin for packaging/evaluation
EST_TOKENS_PER_SECOND = 780.0          # training throughput estimate from the pilot (T4); replaced by the measured value in-session
KEEP_CHECKPOINTS_AFTER_COMPLETION = False   # optimizer-bearing checkpoints are deleted once a run completes (the adapter is kept)

# ---- sealed test stage (Section 16): leave all of these as-is until EVERYTHING above is final ----
FINAL_SELECTION = None                 # e.g. {"A0_zeroshot": [], "A1": [42, 123, 456], "B1_full": [42, 123, 456]}; recorded in FREEZE.json
FREEZE_NOW = False                     # True: write FREEZE.json (config + data + every adapter + selection hashes)
RUN_SEALED_TEST = False                # True: evaluate the frozen selection on the sealed test (ONCE)
SEALED_CONFIRMATION = ""               # must equal "I_CONFIRM_FINAL_FREEZE" to open the sealed test

CFG_OVERRIDES = {}                     # nested overrides, e.g. {"teacher": {"max_questions": 200}, "training": {"epochs": 1}}
""")

# =====================================================================================================
md("## 2. Environment setup (part 2: dependencies, hardware, secrets, network)")
code("""
import sys, os, json, time, subprocess, platform, hashlib, shutil, glob, gc, importlib, importlib.metadata as md
from pathlib import Path

PROJECT = "/kaggle/working/a1_project"
OUT = "/kaggle/working/a1_final"
WORK, RUNS = f"{OUT}/work", f"{OUT}/runs"
sys.path.insert(0, PROJECT)
os.makedirs("/kaggle/temp/hf_cache", exist_ok=True)
os.environ.setdefault("HF_HOME", "/kaggle/temp/hf_cache")        # model/dataset cache: NOT part of the saved output
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.makedirs(OUT, exist_ok=True)

from a1 import pipeline as P, experiments as X, runner as R, stats as S

cfg = P.load_config(f"{PROJECT}/configs/a1_final.yaml")

def deep_update(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value

deep_update(cfg, CFG_OVERRIDES)
SEED = cfg["experiment"]["seed"]
paths = P.make_paths(WORK)
os.makedirs(RUNS, exist_ok=True)

# ---- validate the configuration cell ----
assert set(ARMS_TO_RUN) <= set(X.ARMS), f"unknown arms: {set(ARMS_TO_RUN) - set(X.ARMS)}"
assert EVAL_PRESET in cfg["evaluation"]["presets"], list(cfg["evaluation"]["presets"])
assert all(isinstance(s, int) for s in SEEDS_TO_RUN) and len(set(SEEDS_TO_RUN)) == len(SEEDS_TO_RUN)
if len(SEEDS_TO_RUN) < 3:
    print("NOTE: fewer than 3 seeds selected: the final report will label seed-based conclusions accordingly.")

# ---- execution log (also written to disk) ----
LOG_PATH = f"{OUT}/run_log.txt"
def log(message):
    line = time.strftime("%H:%M:%S ") + str(message)
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as handle:
        handle.write(line + "\\n")

# ---- restore artifacts from a previous Kaggle session (attach its output as an input dataset) ----
def restore_previous_outputs():
    restored = []
    for root in glob.glob("/kaggle/input/*/a1_final") + glob.glob("/kaggle/input/*/*/a1_final"):
        for sub in ("work", "runs"):
            source = os.path.join(root, sub)
            if not os.path.isdir(source):
                continue
            for dirpath, _, files in os.walk(source):
                for name in files:
                    src = os.path.join(dirpath, name)
                    dst = os.path.join(OUT, sub, os.path.relpath(src, source))
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(src, dst)
                        restored.append(dst)
    # the PILOT's teacher cache (698 paid requests; frozen schema keeps it valid) saves API spend if attached
    target = os.path.join(WORK, "teacher", "cache", "teacher_requests.jsonl")
    if not os.path.exists(target):
        for candidate in glob.glob("/kaggle/input/*/a1_work/teacher/cache/teacher_requests.jsonl") + \\
                glob.glob("/kaggle/input/*/*/a1_work/teacher/cache/teacher_requests.jsonl") + \\
                glob.glob("/kaggle/input/*/a1_work/a1_work/teacher/cache/teacher_requests.jsonl"):
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copy2(candidate, target)
            restored.append(target + "  (pilot cache imported)")
            break
    return restored

restored = restore_previous_outputs()
log(f"restored {len(restored)} files from previous output(s)" if restored else "fresh session (nothing to restore)")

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
else:
    log("pinned dependencies already satisfied")

# ---- hardware: GPU, GPU memory, system memory, disk ----
import torch
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot see a CUDA GPU. Enable a GPU accelerator in Kaggle Settings and restart.")
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1024**3
if vram_gb < cfg["environment"]["min_gpu_memory_gb"]:
    raise RuntimeError(f"GPU has {vram_gb:.1f} GB; at least {cfg['environment']['min_gpu_memory_gb']} GB is required.")
ram_gb = int([l for l in open("/proc/meminfo") if l.startswith("MemTotal")][0].split()[1]) / 1024**2
free_disk_gb = shutil.disk_usage("/kaggle/working").free / 1e9
if free_disk_gb < cfg["environment"]["min_free_disk_gb"]:
    raise RuntimeError(f"Only {free_disk_gb:.1f} GB free in /kaggle/working; need >= {cfg['environment']['min_free_disk_gb']} GB.")
precision = "bf16" if props.major >= 8 else "fp16"
log(f"GPU {props.name} {vram_gb:.1f} GB (cc {props.major}.{props.minor}) -> {precision}; RAM {ram_gb:.1f} GB; free disk {free_disk_gb:.1f} GB; "
    f"training uses cuda:0 only ({torch.cuda.device_count()} visible)")

def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()

# ---- secrets: Kaggle Secrets (aliases accepted). Values are never printed or written anywhere. ----
SECRET_ALIASES = {
    "HF_TOKEN": ["HF_TOKEN"],
    "TEACHER_API_KEY": ["TEACHER_API_KEY", "TEACHER_API_KEY_OPENROUTER"],
    "TEACHER_BASE_URL": ["TEACHER_BASE_URL", "TEACHER_BASE_URL_OR"],
    "TEACHER_MODEL": ["TEACHER_MODEL"],
}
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
    cfg["teacher"]["base_url"] = _base            # an endpoint, not a credential
if _model:
    cfg["teacher"]["model"] = _model
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN             # used by huggingface_hub; never printed
log("secrets present: " + json.dumps({"HF_TOKEN": bool(HF_TOKEN), "TEACHER_API_KEY": bool(TEACHER_API_KEY),
                                      "TEACHER_BASE_URL": bool(_base), "TEACHER_MODEL": bool(_model)}))

# ---- network ----
import requests
from a1.teacher import sanitize_base_url
for label, url in (("huggingface.co", "https://huggingface.co"), ("github.com", "https://github.com"),
                   ("teacher endpoint", sanitize_base_url(cfg["teacher"]["base_url"]))):
    try:
        log(f"network {label:<17} reachable (HTTP {requests.head(url, timeout=15, allow_redirects=True).status_code})")
    except Exception as exc:
        log(f"network {label:<17} NOT reachable: {type(exc).__name__}  -> enable Internet in Kaggle Settings")

versions = {p: md.version(p) for p in ["torch", "transformers", "peft", "datasets", "accelerate", "huggingface_hub", "openai"]}
ENV_RECORD = {"python": platform.python_version(), "gpu": props.name, "vram_gb": round(vram_gb, 1), "ram_gb": round(ram_gb, 1),
              "cpu_count": os.cpu_count(), "versions": versions, "data_seed": SEED, "training_seeds_selected": SEEDS_TO_RUN}
log(json.dumps(ENV_RECORD))
""")
code("""
# ---- teacher API access check (one tiny request; the key and endpoint credentials are never displayed) ----
TEACHER_ACCESS = {"checked": False}
if RUN_TEACHER_GENERATION and "A1" in ARMS_TO_RUN:
    if not TEACHER_API_KEY:
        log("TEACHER_API_KEY missing: generation will use the cache only (see Section 6)")
    else:
        from a1.teacher import make_openai_chat_fn
        probe = make_openai_chat_fn(cfg["teacher"]["base_url"], TEACHER_API_KEY)
        try:
            reply = probe({"model": cfg["teacher"]["model"], "messages": [{"role": "user", "content": "Reply with the single word OK."}],
                           "max_tokens": 32})
            TEACHER_ACCESS = {"checked": True, "ok": True, **reply.get("meta", {})}
            log("teacher access OK: " + json.dumps(TEACHER_ACCESS))
        except Exception as exc:
            TEACHER_ACCESS = {"checked": True, "ok": False, "error": type(exc).__name__}
            raise RuntimeError(f"Teacher API check failed ({type(exc).__name__}). Check the TEACHER_API_KEY / TEACHER_BASE_URL / TEACHER_MODEL "
                               "secrets and that the model id exists on this provider. Set RUN_TEACHER_GENERATION=False to replay the cache only.") from None
""")
code("""
# Plot helpers. Validated reference palette; each arm always has the same colour; one y-axis; thin marks; direct value labels.
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, Markdown

ARM_COLORS = {"A0_zeroshot": "#257de0", "A0_fewshot": "#f47230", "A1": "#00b894", "B1_size_matched": "#f2a600", "B1_full": "#ee7fac"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

def hbar(counts, title, filename, top=12):
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    fig, ax = plt.subplots(figsize=(8, 0.42 * max(3, len(items)) + 1))
    ax.barh(range(len(items)), [v for _, v in items], color=ARM_COLORS["A0_zeroshot"], height=0.55)
    ax.set_yticks(range(len(items)), [k for k, _ in items]); ax.invert_yaxis()
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    for i, (_, v) in enumerate(items):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(paths["figures"] / filename); plt.show()
""")

# =====================================================================================================
md("""
## 3. Dataset preparation
| Source | How | Pin |
|---|---|---|
| FinQA official train/dev/test | `git clone` | commit + SHA-256 of each split file, both asserted |
| Fino1 (gated) | `hf_hub_download` with `HF_TOKEN` | dataset revision |
| SmolTalk (language core) | streamed in Section 4 | dataset revision |
| IFEval prompts | decontamination reference only | dataset revision |

The sealed test split is written to `processed/sealed/test.jsonl` by the project's data-preparation step. Training code never opens it;
the only reads are logged by `read_sealed`.
""")
code("""
FINQA_DIR = paths["raw"] / "FinQA"
if not (FINQA_DIR / "dataset" / "train.json").exists():
    subprocess.run(["git", "clone", "--quiet", cfg["finqa"]["repo_url"], str(FINQA_DIR)], check=True)
subprocess.run(["git", "-C", str(FINQA_DIR), "checkout", "--quiet", cfg["finqa"]["commit"]], check=True)
head = subprocess.check_output(["git", "-C", str(FINQA_DIR), "rev-parse", "HEAD"], text=True).strip()
assert head == cfg["finqa"]["commit"], f"FinQA checkout {head} != pinned {cfg['finqa']['commit']}"

finqa_manifest = P.prepare_finqa_stage(paths, FINQA_DIR / "dataset")
for split, stats in finqa_manifest["statistics"].items():
    assert stats["count"] == cfg["finqa"]["expected_counts"][split], (split, stats["count"])
    assert finqa_manifest["source_sha256"][split] == cfg["finqa"]["expected_source_sha256"][split], f"{split}.json hash differs from the pinned value"
    log(f"{split:<5} {stats['count']:>5} examples  source sha256 verified  output sha256={stats['output_sha256'][:16]}...")
assert finqa_manifest["cross_split_id_overlap"] == 0 and finqa_manifest["test_sealed"] is True
""")
code("""
from huggingface_hub import hf_hub_download, HfApi
api = HfApi(token=HF_TOKEN)

def try_download(repo_id, filename, revision, repo_type="dataset"):
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision, token=HF_TOKEN), None
    except Exception as exc:          # gated / access not granted / offline: recorded, never swallowed silently
        return None, f"{type(exc).__name__}: {str(exc)[:160]}"

def actual_revision(repo_id, revision=None, repo_type="dataset"):
    try:
        info = api.dataset_info(repo_id, revision=revision) if repo_type == "dataset" else api.model_info(repo_id, revision=revision)
        return info.sha
    except Exception as exc:
        return f"unavailable ({type(exc).__name__})"

def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

dm = cfg["data"]
fino1_rows, fino1_path, fino1_status = None, None, "disabled in config"
if dm["domain_reasoning"]["enabled"]:
    fino1_path, error = try_download(dm["domain_reasoning"]["repo"], "data/train.parquet", dm["domain_reasoning"]["revision"])
    if fino1_path:
        frame = pd.read_parquet(fino1_path)
        expected_columns = {"Open-ended Verifiable Question", "Ground-True Answer", "Complex_CoT", "Response"}
        assert expected_columns <= set(frame.columns), f"unexpected Fino1 schema: {list(frame.columns)}"
        fino1_rows = frame.to_dict("records")
        fino1_status = f"downloaded {len(fino1_rows)} rows"
    else:
        fino1_status = f"NOT AVAILABLE -> domain layer skipped (final scope: language-core + tool-use). {error}"
        if FINO1_REQUIRED:
            raise RuntimeError(fino1_status)
log("Fino1: " + fino1_status)

ifeval_path, ifeval_error = try_download("google/IFEval", "ifeval_input_data.jsonl", dm["language_core"]["ifeval_revision"])
ifeval_prompts = P.load_ifeval_prompts(ifeval_path) if ifeval_path else []
log("IFEval decontamination prompts: " + (str(len(ifeval_prompts)) if ifeval_prompts else f"unavailable ({ifeval_error})"))

PROVENANCE = {
    "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "finqa": {"repo": cfg["finqa"]["repo_url"], "commit": head, "source_sha256": finqa_manifest["source_sha256"]},
    "fino1": {"repo": dm["domain_reasoning"]["repo"], "requested_revision": dm["domain_reasoning"]["revision"],
              "resolved_revision": actual_revision(dm["domain_reasoning"]["repo"], dm["domain_reasoning"]["revision"]) if fino1_path else None,
              "file_sha256": sha256_of(fino1_path) if fino1_path else None, "status": fino1_status},
    "smoltalk": {"requested_revision": dm["language_core"]["revision"],
                 "resolved_revision": actual_revision("HuggingFaceTB/smoltalk", dm["language_core"]["revision"])},
    "ifeval": {"revision": dm["language_core"]["ifeval_revision"], "available": bool(ifeval_prompts)},
    "student": {"name": cfg["student"]["name"], "resolved_revision": actual_revision(cfg["student"]["name"], repo_type="model")},
    # NOTE: the teacher provider is NOT recorded here from configuration; it is recorded per request from the real client (Section 6).
    "teacher": {"model_configured": cfg["teacher"]["model"]},
    "environment": ENV_RECORD,
}
P.write_json(paths["audit"] / "provenance.json", PROVENANCE)
""")

# =====================================================================================================
md("""
## 4. Dataset audits
Every rejection is counted with its reason; filters are deterministic (fixed seed, revisions and thresholds).
""")
md("### 4.1 FinQA label audit and leakage audit (the sealed test is read only for hashed exclusion fingerprints, and logged)")
code("""
finqa_summary = P.finqa_audit_stage(paths, SEED)
from a1.finqa_data import read_jsonl
train_records = read_jsonl(paths["processed"] / "train.jsonl")
dev_records_all = read_jsonl(paths["processed"] / "dev.jsonl")
train_by_id = {r["id"]: r for r in train_records}
guards = P.load_guards(paths)
pool_ids = json.loads((paths["audit"] / "train_pool_ids.json").read_text())

display(pd.DataFrame(finqa_summary["labels"]).T["status"].apply(pd.Series).fillna(0).astype(int))
log("leakage (hashed fingerprints): " + json.dumps(finqa_summary["leakage"]))
log(f"clean, unflagged train pool: {len(pool_ids)} | {finqa_summary['train_pool_definition']}")
hbar(finqa_summary["labels"]["train"]["reasons"], "FinQA train: label-audit outcome (program vs answer field)", "finqa_label_audit.png")
""")
md("""
### 4.2 Fino1 audit (nothing trusted; parser repaired, standards unchanged)
Each row must align to exactly one FinQA **train** record (exact question + report-number Jaccard ≥ 0.85), have clean FinQA labels, and agree with the *executed program*
in its ground-truth answer, in the final answer of `Response`, and in the conclusion of `Complex_CoT`; the CoT must cite ≥75% of the program's operands.
Accepted records must also lie in the clean, unflagged train pool.
""")
code("""
all_records = train_records + dev_records_all + guards["test_shadow"]      # test records are label-stripped (overlap detection only)
fino_entries, fino_summary = P.fino1_stage(paths, fino1_rows, all_records, cfg, SEED, pool_ids=pool_ids)
log("Fino1 audit: " + json.dumps({k: v for k, v in fino_summary.items() if k != "outcomes"}))
if fino_summary.get("outcomes"):
    hbar(fino_summary["outcomes"], "Fino1: audit outcome per row", "fino1_audit.png", top=14)
DOMAIN_SCOPE = ("language-core + audited domain reasoning + tool use" if fino_entries
                else "language-core + tool-use (domain-reasoning layer EMPTY: see the Fino1 audit above)")
log("final A1 scope for this run: " + DOMAIN_SCOPE)
""")
md("### 4.3 Language core (SmolTalk): filter, deduplicate, decontaminate")
code("""
from a1.assemble import config_hash
from a1.language_core import build_blocklist, stream_subset

lang_blocklist = set(guards["question_blocklist"]) | build_blocklist(ifeval_prompts)
digest = config_hash({"lang": dm["language_core"], "seed": SEED, "ifeval": bool(ifeval_prompts)})

def compute_language():
    examples, summary = P.language_stage(
        paths, cfg, lambda subset, seed, revision, limit: stream_subset(subset, seed, revision, limit=limit), lang_blocklist, SEED)
    return {"examples": examples, "summary": summary}

lang_result, from_cache = P.with_stage_cache(paths, "language_core", digest, compute_language)
language_examples, language_summary = lang_result["examples"], lang_result["summary"]
log("language core " + ("(stage cache)" if from_cache else "(computed)") + f": {len(language_examples)} examples")
display(pd.DataFrame({k: {"target": v["target"], "accepted": v["accepted"], **v["filter_outcomes"]} for k, v in language_summary.items()}).T.fillna(0).astype(int))
""")
md("### 4.4 UltraData Tool-Use: bounded schema audit only (**not used for training**; rejected in `docs/A1_DATASET_AUDIT.md`)")
code("""
from a1.ultradata_audit import fetch_head
ud_summary, _ = P.with_stage_cache(paths, "ultradata_audit", config_hash({"ud": dm["ultradata"]}),
                                   lambda: P.ultradata_stage(paths, cfg, lambda url, n: fetch_head(url, n, token=HF_TOKEN)))
overall = ud_summary["overall"] or {}
log("UltraData sample: " + json.dumps({k: overall.get(k) for k in ["rows", "calculator_like_tool_defined_rows", "calculator_like_tool_called_rows"]}))
""")
md("""
### 4.5 B1 dataset: build from FinQA gold programs and verify independently
B1 is **human supervision** (official gold programs), a legitimate separate baseline: it is built here from the clean train pool and re-verified from scratch
(labels, re-execution with the same verifier as A1, expression equal to the gold program's, search query = the question, final answer = the human answer,
no dev/test ids). It is never mixed into A1.
""")
code("""
from a1.b1_verify import verify_b1_dataset
b1_examples, b1_ledger = P.build_b1(train_by_id, pool_ids, SEED)
b1_report = verify_b1_dataset(b1_examples, train_by_id, guards["dev_ids"], pool_ids)
log("B1 construction outcomes: " + json.dumps(b1_ledger))
log("B1 independent verification: " + json.dumps({k: v for k, v in b1_report.items() if k != "failing_ids_sample"}))
assert b1_report["ok"], b1_report
P.write_json(paths["audit"] / "b1_verification.json", b1_report)
""")

# =====================================================================================================
md("""
## 5. Tool and verifier validation
`search_report` (BM25 over the report text and table rows) and `calculate` (AST-whitelisted arithmetic) are the existing tested implementations. The model may only supply
`query` / `expression`; the report is bound by the harness. The cell below also runs **regression checks** on the corrected calculator metric, the prompt protocol and the verifier.
""")
code("""
from a1.tools import ToolSession
from a1.protocol import TOOL_SCHEMAS, SYSTEM_PROMPT
from a1.eval_harness import calc_result_matches_gold
from a1.verify_traj import verify_trajectory

sample = train_by_id[pool_ids[0]]
session = ToolSession(sample)
hit = session.execute("search_report", {"query": sample["question"]})
assert hit["success"]
assert session.execute("search_report", {"query": "x", "table": [["leak"]]})["error_type"] == "bad_arguments"      # report cannot be supplied
assert session.execute("calculate", {"expression": "__import__('os').system('id')"})["success"] is False            # no code execution
assert session.execute("calculate", {"expression": "2 ** 999"})["success"] is False                                  # bounded exponent
assert session.execute("calculate", {"expression": "(120 - 100) / 100"})["success"]

# corrected calculator metric (regression): a raw calculator output matches a 5-decimal gold; yes/no follows the `greater` convention
assert calc_result_matches_gold(14.13636364, 0.14136) and not calc_result_matches_gold(15.0, 0.14136)
assert calc_result_matches_gold(2.0, "yes") and not calc_result_matches_gold(-2.0, "yes")
# prompt protocol: no numeric example in the student-facing tool description (the pilot model copied it once)
assert "(120 - 100)" not in json.dumps(TOOL_SCHEMAS) and "e.g." not in json.dumps(TOOL_SCHEMAS)
# verifier: every B1 trajectory re-executes and passes the same verifier used for A1 (spot check; full check in 4.5)
for example in b1_examples[:25]:
    assert verify_trajectory(train_by_id[example["finqa_id"]], example["messages"][2:])["accepted"]
log(f"tool/verifier regression checks passed | protocol digest {X.protocol_digest()[:16]}... | retrieval smoke: {finqa_summary['retrieval_question_as_query']}")
""")

# =====================================================================================================
md("""
## 6. Teacher data preparation
**Why a teacher top-up:** no public dataset has execution-verified `search_report`/`calculate` trajectories over FinQA reports. The teacher sees only the question and the tool schemas
and drives the **real** tools; a trajectory is kept only if the independent verifier accepts it.

**Provenance:** every live request records the endpoint host, base URL (credentials stripped), requested/returned model and the upstream provider reported by the API, taken from the client that
actually made the call, never from configuration. Cached entries from the pilot predate this and are counted as `without_provenance_legacy`.

**Cost control:** hard live-request budget, wall-clock budget, append-only cache keyed by the full request, retry with `Retry-After` handling. Re-running after an interruption makes **zero** repeated requests.
The first 180 questions are replayed free from the pilot cache if it is attached as an input.
""")
code("""
from a1.teacher import CachedChat, make_openai_chat_fn, verify_cache

cache_path = paths["teacher"] / "cache" / "teacher_requests.jsonl"
if cache_path.exists():
    integrity = verify_cache(str(cache_path))
    log("teacher cache integrity: " + json.dumps({k: integrity[k] for k in ("ok", "entries", "unparseable_lines", "duplicate_keys", "key_mismatches",
                                                                              "with_provenance", "without_provenance_legacy")}))
    assert integrity["ok"], integrity
cache_has_entries = cache_path.exists() and cache_path.stat().st_size > 0

if TEACHER_API_KEY and RUN_TEACHER_GENERATION:
    live_chat_fn = make_openai_chat_fn(cfg["teacher"]["base_url"], TEACHER_API_KEY)
else:
    def live_chat_fn(request):
        raise RuntimeError("no live teacher access (RUN_TEACHER_GENERATION=False or TEACHER_API_KEY missing) and this request is not cached")

need_teacher = "A1" in ARMS_TO_RUN      # A0_fewshot reuses cached/verified trajectories (or B1) and never triggers generation
if need_teacher and not (TEACHER_API_KEY and RUN_TEACHER_GENERATION) and not cache_has_entries and not ALLOW_MISSING_TEACHER:
    raise RuntimeError("No teacher access and no cached trajectories. Add the TEACHER_API_KEY secret (or attach the pilot output so its cache is imported), "
                       "or set ALLOW_MISSING_TEACHER=True for a smoke test that is NOT a valid A1 run.")

live_budget = cfg["teacher"]["max_requests"] if (TEACHER_API_KEY and RUN_TEACHER_GENERATION) else 0
chat = CachedChat(live_chat_fn, str(cache_path), max_requests=live_budget, min_interval_s=cfg["teacher"]["min_interval_s"])

def progress(done, total, verified):
    if done % 10 == 0 or done == total:
        log(f"  teacher: attempted {done}/{total}  verified {verified}  live requests {chat.api_calls}  cache hits {chat.cache_hits}")

teacher_accepted, teacher_summary = [], {"verified": 0}
if need_teacher:
    teacher_accepted, teacher_summary = P.teacher_stage(paths, cfg, train_by_id, pool_ids, chat, SEED, progress=progress)
log("teacher summary: " + json.dumps({k: v for k, v in teacher_summary.items() if k != "rejection_reasons"}))
if teacher_summary.get("stopped_by_wall_clock_budget") or teacher_summary.get("stopped_by_request_budget"):
    log("NOTE: teacher generation stopped on a budget before all questions were attempted. Re-run this cell (the cache keeps all progress) to continue.")
if teacher_summary.get("rejection_reasons"):
    hbar(teacher_summary["rejection_reasons"], "Teacher trajectories: rejection reasons (verifier)", "teacher_rejections.png")
""")
code("""
# ---- teacher dataset verification: every accepted trajectory is RE-EXECUTED here, independently of generation ----
bad = [t["id"] for t in teacher_accepted if not verify_trajectory(train_by_id[t["id"]], t["messages"])["accepted"]]
assert not bad, f"{len(bad)} accepted trajectories fail re-verification"
assert all(t["id"] in set(pool_ids) for t in teacher_accepted)
n_verified = len(teacher_accepted)
log(f"verified teacher trajectories (re-executed): {n_verified}")
if "A1" in ARMS_TO_RUN and not ALLOW_MISSING_TEACHER:
    if n_verified < 100:
        raise RuntimeError(f"Only {n_verified} verified tool trajectories (< 100). Raise teacher.max_questions/max_requests (cache makes reruns free) and re-run Section 6.")
    if n_verified < cfg["teacher"]["min_verified_for_full_run"]:
        log(f"WARNING: {n_verified} < {cfg['teacher']['min_verified_for_full_run']} (the intended full-run size). Continuing; the report will state the actual size.")
""")

# =====================================================================================================
md("""
## 7. Dataset assembly
A1, B1-size-matched and B1-full datasets with train/validation splits (5% hash split by example id), the integrity assertions (hard failures, not warnings: no dev/test-sourced example, everything FinQA-derived inside the clean
unflagged train pool, unique ids, prompt/tool protocol identical across all tool examples), manifests and checksums. Then a **tokenization preflight with the real tokenizer** (CPU only) that asserts
**assistant-only loss masking** on every example: system prompt, tool schemas, user text and tool observations are never supervised.
""")
code("""
manifest, outputs = P.assemble_stage(paths, cfg, SEED, language_examples, fino_entries, teacher_accepted, train_by_id, pool_ids, guards,
                                     PROVENANCE, b1_prebuilt=(b1_examples, b1_ledger))
log("datasets: " + json.dumps({k: v["records"] for k, v in manifest["files"].items()}))
display(pd.DataFrame(manifest["layer_counts"]).fillna(0).astype(int))
n_tool = sum(e["layer"] == "tool_trajectory" for e in outputs["a1_train"] + outputs["a1_val"])
n_domain = sum(e["layer"] == "domain_reasoning" for e in outputs["a1_train"] + outputs["a1_val"])
assert len(outputs["b1_size_matched"]) == n_tool, "size-matched B1 must have exactly as many questions as A1's tool layer"
log(f"A1 tool layer: {n_tool} | domain layer: {n_domain} | B1 size-matched: {len(outputs['b1_size_matched'])} | B1 full: {len(outputs['b1_full'])}")
""")
code("""
from transformers import AutoTokenizer
from a1.chatdata import assistant_spans, assert_mask_invariants, render_with_mask
from a1.protocol import parse_tool_calls

tok = AutoTokenizer.from_pretrained(cfg["student"]["name"], token=HF_TOKEN)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
assert tok.is_fast, "a fast tokenizer is required for offset-based loss masks"

max_len = cfg["student"]["max_seq_len"]
DATASET_STATS, TRAIN_TOKENS = {}, {}
for name in ("a1_train", "a1_val", "b1_size_matched_train", "b1_size_matched_val", "b1_full_train", "b1_full_val"):
    lengths, supervised, dropped = [], 0, 0
    for example in outputs[name]:
        rendered = render_with_mask(tok, example["messages"], example["tools"], max_len)
        assert_mask_invariants(tok, example, rendered, check_user_text=example["layer"] != "language_core")   # raises on any supervised user/system/observation token
        if rendered["too_long"]:
            dropped += 1
            continue
        lengths.append(rendered["n_tokens"]); supervised += rendered["n_trained"]
    DATASET_STATS[name] = {"examples": len(outputs[name]), "kept": len(lengths), "dropped_too_long": dropped, "total_tokens": sum(lengths),
                           "supervised_tokens": supervised, "tokens_p50_p95_max": [sorted(lengths)[len(lengths) // 2], sorted(lengths)[int(.95 * len(lengths))], max(lengths)] if lengths else None}
    if name.endswith("train") or name == "a1_train":
        TRAIN_TOKENS[name] = sum(lengths)
# tool-call training format == evaluation parser: every supervised call must parse back exactly
checked = 0
for example in [e for e in outputs["a1_train"] + outputs["b1_full_train"][:300] if e["layer"] == "tool_trajectory"][:300]:
    full, spans = assistant_spans(tok, example["messages"], example["tools"])
    for (start, end), message in zip(spans, [m for m in example["messages"] if m["role"] == "assistant"]):
        calls, errors = parse_tool_calls(full[start:end])
        assert calls == [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in message.get("tool_calls", [])] and not errors
        checked += 1
P.write_json(paths["audit"] / "dataset_token_stats.json", DATASET_STATS)
log(f"loss-mask invariants hold for every example of every dataset; {checked} assistant turns round-trip through the evaluation parser")
display(pd.DataFrame(DATASET_STATS).T)
""")

# =====================================================================================================
md("""
## 8. A0 baselines (untrained base model; zero-shot and few-shot)
Both use the identical tool protocol, harness, question ids, decoding and scoring as every other arm. Few-shot demonstrations are **tool-executed, verified TRAIN trajectories** (never dev/test; chosen
deterministically; different reports), placed in the prompt only and excluded from scoring.
""")
code("""
from a1.fewshot import select_fewshot, fewshot_prefix
from a1.eval_harness import make_hf_generate_fn, render_prompt_factory
from a1.train import load_for_eval

preset_size = cfg["evaluation"]["presets"][EVAL_PRESET]["size"]
dev_records = P.select_dev_subset(dev_records_all, preset_size, cfg["evaluation"]["subset_seed"])
P.write_json(paths["eval"] / f"question_ids_{EVAL_PRESET}.json", [r["id"] for r in dev_records])
log(f"evaluation preset '{EVAL_PRESET}': {len(dev_records)} dev questions (identical ids for every arm and seed)")

candidates = ([{"id": t["id"], "messages": t["messages"]} for t in teacher_accepted]
              or [{"id": e["finqa_id"], "messages": e["messages"][2:]} for e in outputs["b1_full"][:300]])
fewshot_file = paths["work"] / "fewshot.json"
if fewshot_file.exists():                      # frozen the first time they are chosen: later teacher data must not change the A0 few-shot arm
    fewshot_demos = json.loads(fewshot_file.read_text())
    log("few-shot demonstrations loaded from the frozen file")
else:
    fewshot_demos = select_fewshot(candidates, train_by_id, k=cfg["data"]["fewshot"]["k"], seed=SEED, max_chars=cfg["data"]["fewshot"]["max_chars"],
                                   forbidden_ids=guards["dev_ids"] | guards["test_ids"])
    P.write_json(fewshot_file, fewshot_demos)
assert not {d["finqa_id"] for d in fewshot_demos} & (guards["dev_ids"] | guards["test_ids"]), "few-shot demonstrations must be train questions"
FEWSHOT_IDS = [d["finqa_id"] for d in fewshot_demos]
FEWSHOT_PREFIX = fewshot_prefix(fewshot_demos)
log("few-shot demonstration question ids: " + json.dumps(FEWSHOT_IDS))
""")
code("""
EVAL_KWARGS = dict(hf_token=HF_TOKEN, log=log, release_fn=free_gpu)
if RUN_EVAL:
    for arm in ("A0_zeroshot", "A0_fewshot"):
        if arm in ARMS_TO_RUN:
            metrics, _ = R.run_eval(cfg, arm, None, RUNS, EVAL_PRESET, dev_records,
                                    prefix_messages=FEWSHOT_PREFIX if arm == "A0_fewshot" else None,
                                    fewshot_ids=FEWSHOT_IDS if arm == "A0_fewshot" else None, **EVAL_KWARGS)
            log(f"{arm}: strict accuracy {metrics['accuracy']['all_dev_strict']['accuracy']}  both tools {metrics['tool_use']['tool_selection_ok_rate']}  "
                f"verified trajectories {metrics['tool_use']['fully_verified_trajectory_rate']}")
""")

# =====================================================================================================
md("""
## 9. A1 training — three seeds, isolated runs, resumable
Each `(arm, seed)` trains into its own directory (`runs/A1/seed_<n>/`) with its own `config.json` (hyper-parameters, dataset SHA-256, prompt/tool-protocol digest): **a run directory is never overwritten**
(a different configuration raises `RunConflict`). Checkpoints (adapter + optimizer + scaler) are written atomically; re-running this cell resumes. Before each run the notebook estimates its duration from token counts and
**defers** it (loudly) if it cannot finish inside this session's remaining budget.
""")
code("""
clock = R.SessionClock(SESSION_BUDGET_HOURS, SESSION_MARGIN_HOURS)
DEFERRED, THROUGHPUT = [], {"tokens_per_second": EST_TOKENS_PER_SECOND}
TRAIN_DATA_KEY = {"A1": "a1_train", "B1_size_matched": "b1_size_matched_train", "B1_full": "b1_full_train"}

def train_arm(arm):
    for seed in SEEDS_TO_RUN:
        estimate = R.estimate_train_seconds(TRAIN_TOKENS[TRAIN_DATA_KEY[arm]], cfg["training"]["epochs"], THROUGHPUT["tokens_per_second"])
        path = X.run_dir(RUNS, arm, seed)
        done = (path / "adapter_final").exists() and (path / "train_result.json").exists()
        if not done and not clock.can_start(estimate):
            DEFERRED.append((arm, seed, round(estimate / 3600, 2)))
            log(f"DEFERRED {arm} seed {seed}: estimated {estimate / 3600:.2f} h but only {clock.remaining_s() / 3600:.2f} h of session budget left. "
                "Re-run in a new session with this output attached.")
            continue
        started = time.time()
        result = R.run_train(cfg, arm, seed, RUNS, paths["data"], hf_token=HF_TOKEN, log=log, keep_checkpoints=KEEP_CHECKPOINTS_AFTER_COMPLETION,
                             extra_provenance={"data_scope": DOMAIN_SCOPE, "environment": ENV_RECORD})
        free_gpu()
        if result["status"] != "completed":
            DEFERRED.append((arm, seed, "paused: time budget"))
            log(f"{arm} seed {seed} paused at the per-run time budget; checkpoint saved. Re-run to resume.")
            return
        if time.time() - started > 60 and result.get("total_tokens"):
            THROUGHPUT["tokens_per_second"] = cfg["training"]["epochs"] * result["total_tokens"] / (time.time() - started)
            log(f"measured throughput {THROUGHPUT['tokens_per_second']:.0f} tokens/s (used for the next estimates)")
        log(f"{arm} seed {seed}: val loss {result.get('final_val_loss')}, steps {result['total_steps']}, dropped {len(result.get('dropped', []))}")

if RUN_TRAINING and "A1" in ARMS_TO_RUN:
    train_arm("A1")
""")
md("## 10. B1 training — size-matched and full data (identical recipe, three seeds)")
code("""
if RUN_TRAINING:
    for arm in ("B1_size_matched", "B1_full"):
        if arm in ARMS_TO_RUN:
            train_arm(arm)
parity = X.audit_parity(RUNS)
log("training-recipe parity audit (from the recorded run configs): " + json.dumps(parity))
assert parity["ok"], parity["problems"]
if DEFERRED:
    log("DEFERRED RUNS (nothing was silently skipped): " + json.dumps(DEFERRED))
""")
code("""
# training curves (every completed run) - one y-axis, one colour per arm
fig, ax = plt.subplots(figsize=(9, 3.8))
plotted = False
for arm in ("A1", "B1_size_matched", "B1_full"):
    for seed in SEEDS_TO_RUN:
        log_path = X.run_dir(RUNS, arm, seed) / "train_log.jsonl"
        if log_path.exists():
            frame = pd.read_json(log_path, lines=True)
            ax.plot(frame["step"], frame["train_loss"], color=ARM_COLORS[arm], lw=1.4, alpha=0.8, label=arm if seed == SEEDS_TO_RUN[0] else None)
            plotted = True
if plotted:
    ax.set_xlabel("optimizer step"); ax.set_ylabel("train loss (assistant tokens)"); ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False)
    ax.set_title("Training loss per arm (necessary, not sufficient: see Section 11)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(paths["figures"] / "loss_curves.png"); plt.show()
""")

# =====================================================================================================
md("""
## 11. Evaluation of the trained arms
Same harness, question ids, decoding, tool execution and **corrected** scoring as the A0 arms. Evaluation is saved in chunks and resumes at the first missing chunk; scoring is a pure function of the saved traces,
so resumed and uninterrupted evaluations give identical scores. Per-question scores and full traces are exported for every run.
""")
code("""
if RUN_EVAL:
    for arm in ("A1", "B1_size_matched", "B1_full"):
        if arm not in ARMS_TO_RUN:
            continue
        for seed in SEEDS_TO_RUN:
            if not (X.run_dir(RUNS, arm, seed) / "adapter_final").exists():
                log(f"skipping evaluation of {arm} seed {seed}: no trained adapter (train it first)")
                continue
            if not clock.can_start(600):
                DEFERRED.append((arm, seed, "evaluation"))
                log(f"DEFERRED evaluation of {arm} seed {seed}: session budget nearly used up")
                continue
            metrics, _ = R.run_eval(cfg, arm, seed, RUNS, EVAL_PRESET, dev_records, **EVAL_KWARGS)
            log(f"{arm} seed {seed}: strict accuracy {metrics['accuracy']['all_dev_strict']['accuracy']}  both tools {metrics['tool_use']['tool_selection_ok_rate']}  "
                f"verified {metrics['tool_use']['fully_verified_trajectory_rate']}")
""")

# =====================================================================================================
md("""
## 12. Statistical analysis
- **Descriptive:** mean ± sample standard deviation across training seeds (A0 arms are deterministic single runs); Wilson 95% intervals per run are in each `metrics.json`.
- **Paired comparisons** (A0 zero-shot → A1, A0 few-shot → A1, B1 size-matched → A1, B1 full → A1), on identical question ids: per-seed exact sign tests (McNemar-exact) with **Holm correction across the whole pre-specified family**, and a
  paired bootstrap over questions of the seed-averaged difference (conditional on the seeds that ran; it does not model seed variance).
- **Evidence labels are conservative:** "supported" requires ≥100 questions, ≥3 seeds for each trained arm, every per-seed Holm-adjusted p < 0.05, and a bootstrap CI excluding 0. With fewer questions or seeds the labels say *descriptive only*. No claim is made beyond the dev split.
""")
code("""
results = X.collect_results(RUNS, EVAL_PRESET)
analysis = X.analyze(results, n_boot=10000, seed=0)
P.write_json(Path(OUT) / "final_results.json", analysis)
rows = X.flatten_for_csv(analysis)
pd.DataFrame(rows).to_csv(Path(OUT) / "final_results.csv", index=False)

def fmt_stat(s):
    if s["mean"] is None:
        return "n/a"
    return f"{s['mean']:.3f}" + (f" ± {s['std']:.3f}" if s["std"] is not None else "")

arm_table = pd.DataFrame({arm: {name: fmt_stat(s) for name, s in e["metrics"].items()
                                if name in ("accuracy.all_dev_strict", "accuracy.label_clean_strict", "tool_use.fully_verified_trajectory_rate",
                                            "tool_use.tool_selection_ok_rate", "tool_use.calc_result_matches_gold_rate", "tool_use.answered_rate")}
                          for arm, e in analysis["arms"].items()})
display(arm_table)
for c in analysis["comparisons"]:
    d = c["seed_averaged_difference_b_minus_a"]
    log(f"{c['arm_a']} -> {c['arm_b']} [{c['metric']}]: diff {d['mean_diff']} (bootstrap 95% CI {d['ci_low']}..{d['ci_high']}), n={c['n_questions']}, evidence: {c['evidence']['label']}")
for note in analysis["notes"]:
    log("NOTE: " + note)
""")

# =====================================================================================================
md("## 13. Experiment comparison: tables and plots")
code("""
arms_present = list(analysis["arms"])
if arms_present:
    # (a) accuracy and verified trajectories: mean with per-seed dots (A0 arms are single deterministic runs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, key, title in zip(axes, ("accuracy.all_dev_strict", "tool_use.fully_verified_trajectory_rate"),
                              ("Final-answer accuracy (strict format)", "Fully verified trajectory rate")):
        for i, arm in enumerate(arms_present):
            stat = analysis["arms"][arm]["metrics"][key]
            ax.bar(i, stat["mean"], color=ARM_COLORS[arm], width=0.55, label=arm)
            ax.scatter([i] * len(stat["per_seed"]), list(stat["per_seed"].values()), color=INK, s=14, zorder=3)
            ax.text(i, stat["mean"], f"{stat['mean']:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(arms_present)), arms_present, rotation=15, fontsize=8); ax.set_ylim(0, 1.05)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.set_title(title + "  (dots = individual seeds)", loc="left", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(paths["figures"] / "accuracy_and_verified.png"); plt.show()

    # (b) failure taxonomy as a single-hue heatmap of mean question counts
    cats = list(next(iter(analysis["arms"].values()))["failure_taxonomy_mean"])
    grid = [[analysis["arms"][a]["failure_taxonomy_mean"].get(c) or 0 for a in arms_present] for c in cats]
    fig, ax = plt.subplots(figsize=(1.6 * len(arms_present) + 5, 0.45 * len(cats) + 1.5))
    ax.imshow(grid, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(arms_present)), arms_present, rotation=15, fontsize=8); ax.set_yticks(range(len(cats)), cats, fontsize=8)
    for r, row_values in enumerate(grid):
        for c_, value in enumerate(row_values):
            ax.text(c_, r, f"{value:g}", ha="center", va="center", fontsize=8)
    ax.set_title("Failure taxonomy: mean number of questions per category", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(paths["figures"] / "failure_taxonomy.png"); plt.show()

    # (c) data efficiency and training cost
    cost_rows = [{"arm": a, "train_examples": e["training_cost"]["n_train_examples"], "supervised_tokens": e["training_cost"]["supervised_tokens"],
                  "optimizer_steps": e["training_cost"]["optimizer_steps_mean"], "wall_seconds": e["training_cost"]["wall_seconds_mean"],
                  "accuracy_strict": analysis["arms"][a]["metrics"]["accuracy.all_dev_strict"]["mean"]}
                 for a, e in analysis["arms"].items() if e.get("training_cost")]
    if cost_rows:
        cost = pd.DataFrame(cost_rows)
        display(cost)
        fig, ax = plt.subplots(figsize=(6, 4))
        for r in cost_rows:
            ax.scatter(r["wall_seconds"] / 60, r["accuracy_strict"], color=ARM_COLORS[r["arm"]], s=60, label=r["arm"])
            ax.annotate(f"{r['train_examples']} ex.", (r["wall_seconds"] / 60, r["accuracy_strict"]), textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_xlabel("training wall time (minutes, mean over seeds)"); ax.set_ylabel("accuracy (strict)"); ax.yaxis.grid(True, color=GRID); ax.legend(frameon=False, fontsize=8)
        ax.set_title("Training cost vs accuracy", loc="left", fontsize=10)
        fig.tight_layout(); fig.savefig(paths["figures"] / "cost_vs_accuracy.png"); plt.show()
else:
    log("no completed evaluations yet: nothing to plot")
""")

# =====================================================================================================
md("""
## 14. Artifact preservation and integrity checks
Saved under `/kaggle/working/a1_final/`: adapters, per-run configs and dataset hashes, provenance, traces, per-question scores, metrics, statistics, audits, manifests, figures, logs.
**Download `a1_final_shareable.zip` (and keep this notebook version's output) before the session ends.** Private material (gated-derived training data, the teacher cache, optimizer checkpoints,
the sealed test file) is excluded from the shareable bundle.
""")
code("""
checks = {}
checks["training recipe identical across trained arms (recorded configs)"] = X.audit_parity(RUNS)["ok"]
sealed_log = P.audit_sealed_log(paths)
checks["sealed test: no unauthorised read, file unchanged, no evaluation read before the freeze stage"] = (
    not sealed_log["violations"] and sealed_log["file_hash_stable"] and (sealed_log["final_evaluation_reads"] == 0 or RUN_SEALED_TEST))
checks["no A1 example sourced from FinQA dev/test"] = not any(e.get("finqa_id") in (guards["dev_ids"] | guards["test_ids"]) for e in outputs["a1_train"] + outputs["a1_val"])
checks["B1 verified independently"] = b1_report["ok"]
checks["manifest checksums match files"] = all(P.sha256_file(i["path"]) == i["sha256"] for i in manifest["files"].values())
checks["teacher cache integrity"] = (not cache_path.exists()) or verify_cache(str(cache_path))["ok"]
checks["same evaluation question ids for every run"] = len({tuple(sorted(s["id"] for s in r["scores"])) for runs in results.values() for r in runs.values()}) <= 1
checks["all evaluated runs scored with the corrected harness"] = all("failure_category" in s for runs in results.values() for r in runs.values() for s in r["scores"])
display(pd.Series(checks, name="passed").to_frame())
assert all(checks.values()), [k for k, v in checks.items() if not v]
P.write_json(Path(OUT) / "acceptance_checks.json", {"checks": checks, "sealed_access_log": sealed_log, "deferred": DEFERRED})
""")
code("""
import zipfile
# provenance + environment + manifests
P.write_json(Path(OUT) / "export_provenance.json", {"provenance": PROVENANCE, "env": ENV_RECORD, "scope": DOMAIN_SCOPE, "fewshot_question_ids": FEWSHOT_IDS,
                                                    "teacher_summary": teacher_summary, "dataset_stats": DATASET_STATS})
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open(Path(OUT) / "pip_freeze.txt", "w"), check=False)
(Path(OUT) / "config_used.yaml").write_text(__import__("yaml").safe_dump(cfg, sort_keys=False))
output_index = {str(p.relative_to(OUT)): sha256_of(p) for p in sorted(Path(RUNS).rglob("*")) if p.is_file() and "checkpoints" not in p.parts and p.suffix in (".json", ".jsonl", ".safetensors")}
P.write_json(Path(OUT) / "runs_manifest.json", output_index)

PRIVATE = ("a1_train", "a1_val", "_private_gated", "sealed", "processed", "raw", "teacher/cache", "checkpoints", "trainer_state", "cache_language_core")
bundle = "/kaggle/working/a1_final_shareable.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for file in sorted(Path(OUT).rglob("*")):
        relative = str(file.relative_to(OUT))
        if file.is_file() and not any(token in relative for token in PRIVATE):
            archive.write(file, relative)
log(f"shareable bundle: {bundle} ({os.path.getsize(bundle) / 1e6:.1f} MB); private data, caches, checkpoints and the sealed test are excluded")
log(f"output directory size: {sum(f.stat().st_size for f in Path(OUT).rglob('*') if f.is_file()) / 1e9:.2f} GB (Kaggle keeps ~20 GB)")
if DEFERRED:
    log("RUNS STILL TO DO (re-run this notebook in a new session with this output attached as an input): " + json.dumps(DEFERRED))
""")
md("""
**Failure recovery.** *Session ended mid-run:* save the version, attach its output as an input to a new notebook run, set the same configuration; finished runs/evaluations are skipped, training resumes from the last atomic checkpoint,
teacher generation replays from the cache, evaluation resumes at the first missing chunk. *`RunConflict`:* you changed the training configuration or data after a run was created; restore the original config or use a new `OUT`.
*Teacher 429/quota:* the client retries with backoff and honours `Retry-After`; after repeated failures the stage stops and the cache keeps all progress. *CUDA OOM:* `CFG_OVERRIDES = {"training": {"micro_batch": 1, "grad_accum": 16}}` applies to **all** arms
(recipe parity is audited) but requires new run directories.
""")

# =====================================================================================================
md("## 15. Final research report (generated from the measured outputs only)")
code("""
from a1.report import render_final_report
context = {
    "preset": EVAL_PRESET, "seeds_requested": cfg["experiment"]["training_seeds"], "sealed_status": "unopened" if not RUN_SEALED_TEST else "opened once (Section 16)",
    "data": {"a1_layers": json.dumps(manifest["layer_counts"].get("a1_train", {})), "b1_full": len(outputs["b1_full"]), "b1_size_matched": len(outputs["b1_size_matched"])},
    "fino1": f"{len(fino_entries)} audited examples used; {fino_summary.get('status', 'n/a')}; final scope: {DOMAIN_SCOPE}",
    "teacher": f"{cfg['teacher']['model']}; verified trajectories {teacher_summary.get('verified')}; pass rate {teacher_summary.get('pass_rate')}",
    "provenance_notes": ["Teacher request provenance (endpoint host / upstream provider / model returned): " + json.dumps(teacher_summary.get("request_provenance", {})),
                         "Few-shot demonstration question ids: " + json.dumps(FEWSHOT_IDS)] + ([f"DEFERRED runs: {DEFERRED}"] if DEFERRED else []),
    "extra_limitations": [f"Run scope: {DOMAIN_SCOPE}.", "Teacher trajectories require both tools; the student may over-call calculate."],
    "reproducibility": {"config digest": config_hash(cfg)[:16], "protocol digest": X.protocol_digest()[:16], "environment": json.dumps(ENV_RECORD)},
}
report_text = render_final_report(analysis, context)
(Path(OUT) / "A1_FINAL_REPORT.md").write_text(report_text)
display(Markdown(report_text))
""")

# =====================================================================================================
md("""
## 16. Final freeze and sealed-test evaluation (guarded and auditable)
**Do not use this section until every earlier result and decision is final.** Opening the test split and then changing anything invalidates it as a held-out measurement. Procedure:
1. Set `FINAL_SELECTION` (the arms and seeds to be evaluated) and `FREEZE_NOW=True`; run this cell → `FREEZE.json` records the config digest, SHA-256 of every data file, every selected adapter and the selection.
2. Set `RUN_SEALED_TEST=True` and `SEALED_CONFIRMATION="I_CONFIRM_FINAL_FREEZE"`; run again. The cell refuses unless **every frozen hash still matches** and the test has not been opened before. It can be opened **once**.
Every read of the sealed file is written to `SEALED_ACCESS_LOG.jsonl` with its purpose and caller.
""")
code("""
def selected_adapters(selection):
    return {f"{arm}/seed_{seed}": X.run_dir(RUNS, arm, seed) / "adapter_final"
            for arm, seeds in selection.items() if X.ARMS[arm]["trained"] for seed in seeds}

if FREEZE_NOW:
    assert FINAL_SELECTION, "set FINAL_SELECTION before freezing"
    assert all(a in X.ARMS for a in FINAL_SELECTION)
    adapters_map = selected_adapters(FINAL_SELECTION)
    missing = [k for k, v in adapters_map.items() if not v.exists()]
    assert not missing, f"missing adapters for: {missing}"
    freeze = P.write_freeze_multi(paths, cfg, adapters_map, FINAL_SELECTION, note="frozen before the sealed-test evaluation")
    log("FREEZE.json written: " + json.dumps({k: v for k, v in freeze.items() if k not in ("data_sha256", "sealed_access_log")}))

if RUN_SEALED_TEST:
    assert FINAL_SELECTION, "FINAL_SELECTION must be the frozen selection"
    cfg["sealed_test"]["run"] = True
    adapters_map = selected_adapters(FINAL_SELECTION)
    freeze = P.check_freeze_multi(paths, cfg, adapters_map, SEALED_CONFIRMATION)           # raises PermissionError unless frozen and unchanged
    test_records = P.read_sealed(paths, "final_evaluation", freeze_verified=True)           # logged; allowed only after the check above
    log(f"OPENING THE SEALED TEST: {len(test_records)} questions (freeze from {freeze['frozen_utc']}); this is the single allowed opening")
    saved_demos = json.loads((paths["work"] / "fewshot.json").read_text()) if (paths["work"] / "fewshot.json").exists() else []
    for arm, seeds in FINAL_SELECTION.items():
        for seed in ([None] if not X.ARMS[arm]["trained"] else seeds):
            R.run_eval(cfg, arm, seed, RUNS, "sealed_test", test_records, prefix_messages=fewshot_prefix(saved_demos) if arm == "A0_fewshot" else None,
                       fewshot_ids=[d["finqa_id"] for d in saved_demos] if arm == "A0_fewshot" else None, **EVAL_KWARGS)
    test_analysis = X.analyze(X.collect_results(RUNS, "sealed_test"), n_boot=10000, seed=0)
    P.write_json(Path(OUT) / "sealed_test_results.json", test_analysis)
    sealed_text = render_final_report(test_analysis, {**context, "preset": "sealed_test (official test split)", "sealed_status": "opened once",
                                                       "sealed_text": "The sealed test split was opened ONCE for the frozen selection. Every read is in SEALED_ACCESS_LOG.jsonl."})
    (Path(OUT) / "A1_SEALED_TEST_REPORT.md").write_text(sealed_text)
    display(Markdown(sealed_text))
else:
    log("Sealed test NOT opened (RUN_SEALED_TEST=False). Access log: " + json.dumps(P.audit_sealed_log(paths)))
""")

md("""
### What to download before the session ends
`/kaggle/working/a1_final_shareable.zip` (adapters, per-question scores, traces, metrics, statistics, figures, audits, report; no private data) and, if you plan to continue in another session, keep this notebook **version's output**
(it contains `a1_final/work` and `a1_final/runs`). Never publish the output as a public Kaggle dataset: `work/data/a1_*.jsonl` may contain gated/third-party-generated text and `work/processed/sealed/` is the sealed test.
""")

# =====================================================================================================
notebook = {
    "cells": [{**cell, "id": f"final-{index:03d}"} for index, cell in enumerate(cells)],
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
