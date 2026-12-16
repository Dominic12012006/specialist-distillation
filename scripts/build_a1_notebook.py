#!/usr/bin/env python3
"""Generate notebooks/A1_complete_kaggle.ipynb from the repository sources.

The notebook is self-contained: every tested module under ``a1/`` and
``domain/finqa/`` plus ``configs/a1.yaml`` is embedded verbatim as a
``%%writefile`` cell, so Kaggle needs no access to the (possibly private)
GitHub repository. Re-run this script after changing any source file;
``tests/pipeline/test_notebook.py`` fails if the notebook is out of sync.

This script only writes JSON. It never executes notebook code.
"""

import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "A1_complete_kaggle.ipynb"
PROJECT = "/kaggle/working/a1_project"

EMBEDDED_FILES = [
    "domain/finqa/__init__.py",
    "domain/finqa/data/__init__.py",
    "domain/finqa/data/prepare_dataset.py",
    "domain/finqa/tools/__init__.py",
    "domain/finqa/tools/calculate.py",
    "domain/finqa/tools/search_report.py",
    "domain/finqa/verification/__init__.py",
    "domain/finqa/verification/answer_verifier.py",
    "a1/__init__.py",
    "a1/protocol.py",
    "a1/tools.py",
    "a1/finqa_data.py",
    "a1/verify_traj.py",
    "a1/teacher.py",
    "a1/fino1_audit.py",
    "a1/language_core.py",
    "a1/ultradata_audit.py",
    "a1/chatdata.py",
    "a1/assemble.py",
    "a1/train.py",
    "a1/eval_harness.py",
    "a1/pipeline.py",
    "configs/a1.yaml",
]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": textwrap.dedent(text).strip("\n")})


# ===========================================================================
md("""
# A1 pilot — complete Kaggle pipeline (Distilled Specialist AI)

**What this notebook does, end to end:** acquires and *audits* public data → builds execution-verified
tool trajectories → assembles the A1 training set (language core + domain reasoning + tool use) →
trains **Qwen2.5-1.5B-Instruct** with LoRA (assistant-only loss mask) → evaluates the untrained base (**A0**)
and the trained model (**A1**) through the *same* real-tool harness on the **dev** split → exports everything.

**Before you run (Kaggle):** Settings → *Accelerator: GPU T4 ×2 or P100*, *Internet: On*,
*Add-ons → Secrets*: `HF_TOKEN` (needed for the gated Fino1 audit), `TEACHER_API_KEY`
(needed for the tool-trajectory top-up; optional `TEACHER_BASE_URL`, `TEACHER_MODEL`).
Then **Save Version → Save & Run All** (or run cells top to bottom). Full guide: `docs/A1_NOTEBOOK_GUIDE.md`.

**Research-integrity rules enforced in code (not just stated):**
- The official FinQA **test split stays sealed**. It is read only to build hashed exclusion fingerprints and
  label-stripped records for overlap detection; every assembled file is asserted free of dev/test-sourced examples.
  Opening it needs `RUN_SEALED_TEST=True` **and** a freeze record whose hashes still match.
- **A1 ≠ B1.** A1 text never contains FinQA gold programs. Gold labels are used only as a *verification oracle*.
  B1 (human gold-program trajectories) is built into separate files.
- "Verified" means *every tool call was re-executed by the real tools* and the final answer matches the
  program-executed FinQA value. No language model certifies another model's output.
- Nothing here is a result until the cell that prints it has run. Numbers in the docs are **unmeasured** until then.

**Restartable:** downloads are cached, the teacher cache is append-only (zero repeat API calls), stage results are
cached by config digest, and training resumes from the last atomic checkpoint. To resume in a *new* Kaggle session,
add the previous version's output as an input dataset; Section 1 restores `a1_work/` automatically.
""")

# ===========================================================================
md("## 0. Kaggle and GPU gate (fails early, before anything is downloaded)")
code("""
import os, subprocess

if not os.path.exists("/kaggle/working"):
    raise RuntimeError("This notebook is built for Kaggle. Upload it to Kaggle; do not run it on a laptop.")

gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                     capture_output=True, text=True)
if gpu.returncode != 0 or not gpu.stdout.strip():
    raise RuntimeError(
        "No GPU detected. In the notebook's right-hand Settings panel set Accelerator to "
        "'GPU T4 x2' (or 'GPU P100'), then restart and run again.")
print("GPU(s) detected:\\n" + gpu.stdout)
""")

md("""
## Embedded project sources
The cells below write the tested project code to `/kaggle/working/a1_project/` (generated from the repository by
`scripts/build_a1_notebook.py`). The FinQA tools, verifier and dataset-preparation code under `domain/finqa/` are the
**existing project implementation, unchanged**; `a1/` is the A1 pipeline built on top of them. Collapse this section
unless you want to read the code.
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
        # %%writefile of an empty body is a no-op in some IPython versions; write explicitly.
        code(f'open("{PROJECT}/{relative}", "w").close()  # empty package marker')
    else:
        cells.append({"cell_type": "code", "metadata": {"jupyter": {"source_hidden": True}},
                      "execution_count": None, "outputs": [],
                      "source": f"%%writefile {PROJECT}/{relative}\n{source.rstrip()}\n"})

# ===========================================================================
md("""
## 1. Environment, configuration and secrets
Edit the **run flags** only if you know why. Everything else comes from `configs/a1.yaml`.
Secrets are read from Kaggle Secrets and are never printed or written to disk.
""")
code("""
# ---------------- run flags ----------------
RUN_TRAINING = True            # False: skip training (e.g. only audit data)
RUN_EVAL = True                # False: skip A0/A1 dev evaluation
ALLOW_MISSING_TEACHER = False  # True lets the run continue with NO tool layer (smoke test only; NOT A1)
MIN_TOOL_EXAMPLES = 100        # abort before training if fewer verified tool trajectories exist
FREEZE_NOW = False             # True: write FREEZE.json (config + data + adapter hashes) in Section 9
RUN_SEALED_TEST = False        # True: evaluate on the sealed test split (requires a valid FREEZE.json)
CLEAN_CHECKPOINTS_AT_END = False
CFG_OVERRIDES = {}             # nested overrides, e.g. {"evaluation": {"dev_subset_size": 100}}
""")
code("""
import sys, os, json, time, subprocess, platform, hashlib, shutil, glob, gc, importlib, importlib.metadata as md

PROJECT = "/kaggle/working/a1_project"
WORK = "/kaggle/working/a1_work"
sys.path.insert(0, PROJECT)
os.makedirs("/kaggle/temp/hf_cache", exist_ok=True)
os.environ.setdefault("HF_HOME", "/kaggle/temp/hf_cache")   # model/dataset cache: not part of saved output
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from a1 import pipeline as P

cfg = P.load_config(f"{PROJECT}/configs/a1.yaml")

def deep_update(target, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = value

deep_update(cfg, CFG_OVERRIDES)
SEED = cfg["experiment"]["seed"]
paths = P.make_paths(WORK)

# ---- restore artifacts from a previous Kaggle run attached as an input dataset (resume) ----
def restore_previous_outputs():
    restored = []
    for root in glob.glob("/kaggle/input/*/a1_work") + glob.glob("/kaggle/input/*/*/a1_work"):
        for sub in ("teacher", "train", "eval", "state", "audit", "data", "processed"):
            source, target = os.path.join(root, sub), os.path.join(WORK, sub)
            if os.path.isdir(source):
                for dirpath, _, files in os.walk(source):
                    for name in files:
                        src = os.path.join(dirpath, name)
                        dst = os.path.join(target, os.path.relpath(src, source))
                        if not os.path.exists(dst):
                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            shutil.copy2(src, dst)
                            restored.append(dst)
    return restored

restored = restore_previous_outputs()
print(f"restored {len(restored)} files from a previous run" if restored else "fresh run (nothing to restore)")

# ---- pinned dependencies (torch is NOT reinstalled; Kaggle's CUDA build is used as-is) ----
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
    print("installing:", requirements)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *requirements], check=True)
    importlib.invalidate_caches()
else:
    print("pinned dependencies already satisfied")

# ---- GPU check (authoritative) ----
import torch
if not torch.cuda.is_available():
    raise RuntimeError("PyTorch cannot see a CUDA GPU. Enable a GPU accelerator in Kaggle Settings and restart.")
props = torch.cuda.get_device_properties(0)
vram_gb = props.total_memory / 1024**3
if vram_gb < 14:
    raise RuntimeError(f"GPU has {vram_gb:.1f} GB; at least ~15 GB (T4/P100) is required for the 1.5B LoRA run.")
print(f"GPU: {props.name}  {vram_gb:.1f} GB  compute capability {props.major}.{props.minor}  "
      f"-> precision: {'bf16' if props.major >= 8 else 'fp16'}; training uses cuda:0 only "
      f"({torch.cuda.device_count()} GPU(s) visible)")

# ---- secrets (values are never printed) ----
def get_secret(name):
    try:
        from kaggle_secrets import UserSecretsClient
        value = UserSecretsClient().get_secret(name)
        return value or None
    except Exception:
        return os.environ.get(name) or None

HF_TOKEN = get_secret("HF_TOKEN")
TEACHER_API_KEY = get_secret("TEACHER_API_KEY")
for override_name, section_key in (("TEACHER_BASE_URL", "base_url"), ("TEACHER_MODEL", "model")):
    value = get_secret(override_name)
    if value:
        cfg["teacher"][section_key] = value            # not secret: recorded in the config
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN                 # used by huggingface_hub; never printed
print("secrets:", {"HF_TOKEN": "present" if HF_TOKEN else "MISSING", "TEACHER_API_KEY": "present" if TEACHER_API_KEY else "MISSING"})

# ---- network check ----
import requests
from urllib.parse import urlparse
for label, url in (("huggingface.co", "https://huggingface.co"), ("github.com", "https://github.com"),
                   ("teacher endpoint", cfg["teacher"]["base_url"])):
    try:
        status = requests.head(url, timeout=15, allow_redirects=True).status_code
        print(f"network {label:<17} reachable (HTTP {status})")
    except Exception as exc:
        print(f"network {label:<17} NOT reachable: {type(exc).__name__}  -> enable Internet in Kaggle Settings")

# ---- versions and hardware ----
versions = {p: md.version(p) for p in ["torch", "transformers", "peft", "datasets", "accelerate", "huggingface_hub", "openai"]}
ENV_RECORD = {"python": platform.python_version(), "gpu": props.name, "vram_gb": round(vram_gb, 1),
              "cpu_count": os.cpu_count(), "versions": versions, "seed": SEED}
print(json.dumps(ENV_RECORD, indent=2))
""")
code("""
# Plot style helper (validated reference palette: slot 1 blue, slot 2 orange; recessive grid, thin marks,
# one y-axis, direct value labels). A0 is always blue and A1 always orange.
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display, Markdown

COLORS = {"A0": "#257de0", "A1": "#f47230", "single": "#257de0", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": COLORS["muted"], "axes.labelcolor": COLORS["text"],
                     "text.color": COLORS["text"], "xtick.color": COLORS["muted"], "ytick.color": COLORS["muted"],
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})

def hbar(counts, title, filename, top=12):
    items = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    fig, ax = plt.subplots(figsize=(8, 0.42 * max(3, len(items)) + 1))
    names, values = [k for k, _ in items], [v for _, v in items]
    ax.barh(range(len(items)), values, color=COLORS["single"], height=0.55)
    ax.set_yticks(range(len(items)), names)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=COLORS["grid"]); ax.set_axisbelow(True)
    for i, v in enumerate(values):
        ax.text(v, i, f" {v:,}", va="center", color=COLORS["text"])
    ax.set_title(title, loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(paths["figures"] / filename); plt.show()
""")

# ===========================================================================
md("""
## 2. Dataset acquisition (cached, pinned, hashed)
| Source | How | Pin |
|---|---|---|
| FinQA (official train/dev/test) | `git clone` of the official repo | commit in `configs/a1.yaml`, asserted |
| Fino1 reasoning paths (gated) | `hf_hub_download` with `HF_TOKEN` | dataset revision in config |
| SmolTalk (language core) | streamed in Section 3 | dataset revision in config |
| IFEval prompts | decontamination reference only | dataset revision in config |

Cached files are reused on re-run; a failed gated download is recorded and the layer is skipped (never silently).
""")
code("""
FINQA_DIR = paths["raw"] / "FinQA"
if not (FINQA_DIR / "dataset" / "train.json").exists():
    subprocess.run(["git", "clone", "--quiet", cfg["finqa"]["repo_url"], str(FINQA_DIR)], check=True)
subprocess.run(["git", "-C", str(FINQA_DIR), "checkout", "--quiet", cfg["finqa"]["commit"]], check=True)
head = subprocess.check_output(["git", "-C", str(FINQA_DIR), "rev-parse", "HEAD"], text=True).strip()
assert head == cfg["finqa"]["commit"], f"FinQA checkout {head} != pinned {cfg['finqa']['commit']}"

# Existing project pipeline: enforces the official split sizes (6251 / 883 / 1147) and writes the test split
# to processed/sealed/test.jsonl. Nothing below reads that file except the leakage-exclusion code.
finqa_manifest = P.prepare_finqa_stage(paths, FINQA_DIR / "dataset")
for split, stats in finqa_manifest["statistics"].items():
    expected = cfg["finqa"]["expected_counts"][split]
    assert stats["count"] == expected, (split, stats["count"], expected)
    print(f"{split:<5} {stats['count']:>5} examples   sha256={stats['output_sha256'][:16]}...")
print("cross-split id overlap:", finqa_manifest["cross_split_id_overlap"], "| test sealed:", finqa_manifest["test_sealed"])
""")
code("""
from huggingface_hub import hf_hub_download, HfApi
api = HfApi(token=HF_TOKEN)

def try_download(repo_id, filename, revision, repo_type="dataset"):
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, repo_type=repo_type, revision=revision, token=HF_TOKEN), None
    except Exception as exc:                       # gated / not granted / offline: recorded, never swallowed silently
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
fino1_rows, fino1_status = None, "disabled in config"
fino1_path = None
if dm["domain_reasoning"]["enabled"]:
    fino1_path, error = try_download(dm["domain_reasoning"]["repo"], "data/train.parquet", dm["domain_reasoning"]["revision"])
    if fino1_path:
        frame = pd.read_parquet(fino1_path)
        fino1_rows = frame.to_dict("records")
        fino1_status = f"downloaded {len(fino1_rows)} rows; columns={list(frame.columns)}"
    else:
        fino1_status = f"NOT AVAILABLE -> domain layer will be skipped. {error}. Request access on the dataset page and ensure HF_TOKEN belongs to that account."
print("Fino1:", fino1_status)

ifeval_path, ifeval_error = try_download("google/IFEval", "ifeval_input_data.jsonl", dm["language_core"]["ifeval_revision"])
ifeval_prompts = P.load_ifeval_prompts(ifeval_path) if ifeval_path else []
print("IFEval decontamination prompts:", len(ifeval_prompts) if ifeval_prompts else f"unavailable ({ifeval_error})")

PROVENANCE = {
    "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "finqa": {"repo": cfg["finqa"]["repo_url"], "commit": head, "source_sha256": finqa_manifest["source_sha256"],
              "license": "code MIT; data CC-BY-4.0 (HF mirror ibm-research/finqa)"},
    "fino1": {"repo": dm["domain_reasoning"]["repo"], "requested_revision": dm["domain_reasoning"]["revision"],
              "resolved_revision": actual_revision(dm["domain_reasoning"]["repo"], dm["domain_reasoning"]["revision"]) if fino1_path else None,
              "file_sha256": sha256_of(fino1_path) if fino1_path else None, "status": fino1_status,
              "license": "CC-BY-4.0 listed; gated; GPT-4o generated -> OpenAI terms; do not redistribute"},
    "smoltalk": {"repo": "HuggingFaceTB/smoltalk", "requested_revision": dm["language_core"]["revision"],
                 "resolved_revision": actual_revision("HuggingFaceTB/smoltalk", dm["language_core"]["revision"]),
                 "license": "Apache-2.0 for the new subsets used; magpie-ultra generated with Llama-3.1-405B-Instruct (Llama licence terms apply to outputs)"},
    "ifeval": {"repo": "google/IFEval", "revision": dm["language_core"]["ifeval_revision"], "used_for": "decontamination only",
               "available": bool(ifeval_prompts)},
    "student": {"name": cfg["student"]["name"], "resolved_revision": actual_revision(cfg["student"]["name"], repo_type="model"),
                "license": "Apache-2.0"},
    "teacher": {"provider": cfg["teacher"]["provider"], "model": cfg["teacher"]["model"], "base_url": cfg["teacher"]["base_url"]},
    "environment": ENV_RECORD,
}
P.write_json(paths["audit"] / "provenance.json", PROVENANCE)
print(json.dumps({k: v for k, v in PROVENANCE.items() if k != "environment"}, indent=2)[:2500])
""")

# ===========================================================================
md("""
## 3. Dataset audit and filtering
Every rejection is counted with its reason (nothing is silently dropped). Filters are deterministic: fixed seed, fixed
revisions, fixed thresholds from the config.
""")
md("### 3.1 FinQA label audit and cross-split leakage audit")
code("""
finqa_summary = P.finqa_audit_stage(paths, SEED)
""")
code("""
from a1.finqa_data import read_jsonl
train_records = read_jsonl(paths["processed"] / "train.jsonl")
dev_records_all = read_jsonl(paths["processed"] / "dev.jsonl")
train_by_id = {r["id"]: r for r in train_records}
guards = P.load_guards(paths)       # hash-only guards + label-stripped test records (exclusion matching only)
pool_ids = json.loads((paths["audit"] / "train_pool_ids.json").read_text())

labels = pd.DataFrame(finqa_summary["labels"]).T["status"].apply(pd.Series).fillna(0).astype(int)
display(labels)
print("Leakage (train/dev vs dev/test, hashed fingerprints):")
print(json.dumps(finqa_summary["leakage"], indent=2))
print("Clean, unflagged train pool:", finqa_summary["train_pool_size"], "|", finqa_summary["train_pool_definition"])
print("Retrieval with the question as the query (top-5):", finqa_summary["retrieval_question_as_query"])
hbar(finqa_summary["labels"]["train"]["reasons"], "FinQA train: label-audit outcome (program executed vs answer field)", "finqa_label_audit.png")
""")
md("""
### 3.2 Fino1 audit (nothing trusted)
Each row must (1) align to **exactly one** FinQA record by question **and** report numbers, (2) be in the official **train**
split (dev/test matches are rejected and counted), (3) have clean FinQA labels, (4) agree with the **executed program** in
its ground-truth answer, Response and CoT conclusion, (5) cite the program's operands, (6) not be a duplicate.
Test records are used only to detect overlap (labels stripped).
""")
code("""
all_records = train_records + dev_records_all + guards["test_shadow"]
fino_entries, fino_summary = P.fino1_stage(paths, fino1_rows, all_records, cfg, SEED)
print(json.dumps({k: v for k, v in fino_summary.items() if k != "outcomes"}, indent=2))
if fino_summary.get("outcomes"):
    hbar(fino_summary["outcomes"], "Fino1: audit outcome per row", "fino1_audit.png", top=14)
""")
md("### 3.3 Language core (SmolTalk) — filter, deduplicate, decontaminate")
code("""
from a1.assemble import config_hash
from a1.language_core import build_blocklist, stream_subset

lang_blocklist = set(guards["question_blocklist"]) | build_blocklist(ifeval_prompts)
digest = config_hash({"lang": dm["language_core"], "seed": SEED, "ifeval": bool(ifeval_prompts)})

def compute_language():
    examples, summary = P.language_stage(
        paths, cfg, lambda subset, seed, revision, limit: stream_subset(subset, seed, revision, limit=limit),
        lang_blocklist, SEED)
    return {"examples": examples, "summary": summary}

lang_result, from_cache = P.with_stage_cache(paths, "language_core", digest, compute_language)
language_examples, language_summary = lang_result["examples"], lang_result["summary"]
print("(loaded from stage cache)" if from_cache else "(computed)")
display(pd.DataFrame({k: {"target": v["target"], "accepted": v["accepted"], **v["filter_outcomes"]}
                      for k, v in language_summary.items()}).T.fillna(0).astype(int))
""")
md("""
### 3.4 UltraData-SFT-Agent Tool-Use — schema audit only (**not used for training**)
Reads a bounded byte range from each of the 9 Tool_Use shards (the Arrow loader fails on this dataset because the `tools`
field has inconsistent types). It separates tools that are merely **defined** from tools that are actually **called**.
""")
code("""
from a1.ultradata_audit import fetch_head
ud_digest = config_hash({"ud": dm["ultradata"]})
ud_summary, _ = P.with_stage_cache(paths, "ultradata_audit", ud_digest,
                                   lambda: P.ultradata_stage(paths, cfg, lambda url, n: fetch_head(url, n, token=HF_TOKEN)))
overall = ud_summary["overall"] or {}
print(json.dumps({k: overall.get(k) for k in [
    "rows", "sources", "calculator_like_tool_defined_rows", "calculator_like_tool_called_rows",
    "finance_keyword_rows_in_user_turns", "n_messages_p50_p90_max", "json_chars_p50_p90_max"]}, indent=2))
print("decision:", ud_summary["decision"])
""")
md("### 3.5 Dataset decision ledger (generated from the audit files above)")
code("""
def ledger_row(name, inspected, accepted, reason):
    return {"dataset": name, "inspected": inspected, "accepted": accepted, "rejected": inspected - accepted, "main outcomes": reason}

lang_in = sum(sum(v["filter_outcomes"].values()) for v in language_summary.values())
lang_out = sum(v["accepted"] for v in language_summary.values())
fino_outcomes = fino_summary.get("outcomes", {})
ledger = pd.DataFrame([
    ledger_row("FinQA train (clean pool)", finqa_summary["labels"]["train"]["n"], finqa_summary["train_pool_size"],
               "label conflicts / empty answers / dev-test report overlap"),
    ledger_row("Fino1 reasoning paths (gated)", fino_summary.get("rows_inspected", 0), fino_summary.get("accepted_after_cap", 0),
               ", ".join(f"{k}={v}" for k, v in list(fino_outcomes.items())[:4]) or fino_summary.get("status", "")),
    ledger_row("SmolTalk subsets", lang_in, lang_out, "role structure, length, non-English, duplicates, decontamination"),
    ledger_row("UltraData Tool-Use (audit only)", (ud_summary["overall"] or {}).get("rows", 0), 0,
               "not used: defined-not-called calculators, non-finance sources, very long trajectories"),
])
display(ledger)
try:
    ledger_text = ledger.to_markdown(index=False)
except ImportError:                      # tabulate not installed
    ledger_text = ledger.to_string(index=False)
(paths["audit"] / "DATASET_LEDGER.md").write_text(ledger_text)
""")

# ===========================================================================
md("""
## 4. Tool implementation check
`search_report` (BM25 over the report's text and table rows) and `calculate` (AST-whitelisted arithmetic) are the
**existing tested implementations**. `a1/tools.py` binds one report to them, validates arguments (the model may only supply
`query` / `expression`, never the report), and formats deterministic observations. The cell below runs them on real
FinQA records and asserts the safety properties.
""")
code("""
from a1.tools import ToolSession
sample = train_by_id[pool_ids[0]]
session = ToolSession(sample)
print("Question:", sample["question"])
hit = session.execute("search_report", {"query": sample["question"]})
print("search_report ->", hit["observation"][:600])
assert hit["success"]
assert session.execute("search_report", {"query": "x", "table": [["leak"]]})["error_type"] == "bad_arguments"
assert session.execute("calculate", {"expression": "__import__('os').system('id')"})["success"] is False
assert session.execute("calculate", {"expression": "2 ** 999"})["success"] is False
calc = session.execute("calculate", {"expression": "(120 - 100) / 100 * 100"})
print("calculate ->", calc["observation"])
assert calc["success"]
print("tool safety checks passed")
""")

# ===========================================================================
md("""
## 5. Tool-trajectory top-up (teacher, real tool loop, fully cached)
**Why a top-up exists:** no public dataset contains execution-verified `search_report`/`calculate` trajectories over FinQA reports
(UltraData's tool trajectories are customer-service and synthetic-API dialogues; Fino1 has no tool calls). So the teacher
solves a capped number of clean **train** questions itself: it sees only the question and tool schemas, every tool call is
executed by our real tools, and a trajectory is kept only if the independent verifier accepts it (re-execution, numeric
grounding, answer derived from `calculate`, final answer == program-executed value).

**Cost control:** hard request budget (`teacher.max_requests`), every request/response cached to an append-only JSONL, and a rerun after
interruption makes **zero** repeated API calls. The key comes from the Kaggle secret `TEACHER_API_KEY` only.
""")
code("""
from a1.teacher import CachedChat, make_openai_chat_fn

cache_path = paths["teacher"] / "cache" / "teacher_requests.jsonl"
cache_has_entries = cache_path.exists() and cache_path.stat().st_size > 0

if TEACHER_API_KEY:
    live_chat_fn = make_openai_chat_fn(cfg["teacher"]["base_url"], TEACHER_API_KEY)
else:
    def live_chat_fn(request):
        raise RuntimeError("TEACHER_API_KEY secret is missing and this request is not in the cache.")

if not TEACHER_API_KEY and not cache_has_entries and not ALLOW_MISSING_TEACHER:
    raise RuntimeError(
        "No TEACHER_API_KEY secret and no cached teacher responses. The tool layer needs a teacher. Add the secret "
        "(Add-ons -> Secrets), or set ALLOW_MISSING_TEACHER=True for a smoke test that is NOT a valid A1 run.")

chat = CachedChat(live_chat_fn, str(cache_path), max_requests=cfg["teacher"]["max_requests"],
                  min_interval_s=cfg["teacher"]["min_interval_s"])

def progress(done, total, verified):
    if done % 10 == 0 or done == total:
        print(f"  attempted {done}/{total}  verified {verified}  api_calls {chat.api_calls}  cache_hits {chat.cache_hits}", flush=True)

try:
    teacher_accepted, teacher_summary = P.teacher_stage(paths, cfg, train_by_id, pool_ids, chat, SEED, progress=progress)
except RuntimeError as exc:
    if ALLOW_MISSING_TEACHER:
        teacher_accepted, teacher_summary = [], {"error": str(exc), "verified": 0}
        print("Teacher unavailable; continuing WITHOUT a tool layer:", exc)
    else:
        raise
print(json.dumps(teacher_summary, indent=2))
if teacher_summary.get("rejection_reasons"):
    hbar(teacher_summary["rejection_reasons"], "Teacher trajectories: rejection reasons (verifier)", "teacher_rejections.png")
""")

# ===========================================================================
md("""
## 6. A1 dataset assembly, integrity assertions and loss-mask preflight
Assembly **raises** (does not warn) if any example is sourced from a dev/test FinQA record, if a FinQA-derived example is
outside the clean, unflagged train pool, if ids repeat, or if a language example overlaps a dev/test question.
B1 files are written separately and are never read by the A1 training cell.
""")
code("""
PROVENANCE["fino1"]["accepted_after_audit"] = len(fino_entries)
manifest, outputs = P.assemble_stage(paths, cfg, SEED, language_examples, fino_entries, teacher_accepted,
                                     train_by_id, pool_ids, guards, PROVENANCE)
print(pd.DataFrame(manifest["layer_counts"]).fillna(0).astype(int))
for label, info in manifest["files"].items():
    print(f"{label:<16} {info['records']:>6} records  sha256={info['sha256'][:16]}...")
a1_train, a1_val = outputs["a1_train"], outputs["a1_val"]
n_tool = sum(e["layer"] == "tool_trajectory" for e in a1_train + a1_val)
print("verified tool trajectories in A1:", n_tool)
if n_tool < MIN_TOOL_EXAMPLES and not ALLOW_MISSING_TEACHER:
    raise RuntimeError(f"Only {n_tool} verified tool trajectories (< MIN_TOOL_EXAMPLES={MIN_TOOL_EXAMPLES}). "
                       "Raise teacher.max_questions / max_requests (cache makes reruns free), then rerun from Section 5.")
""")
code("""
# ---- preflight with the REAL tokenizer (CPU only; no model weights are loaded) ----
from transformers import AutoTokenizer
from a1.chatdata import assistant_spans, assert_mask_invariants, render_with_mask
from a1.protocol import parse_tool_calls

tok = AutoTokenizer.from_pretrained(cfg["student"]["name"], token=HF_TOKEN)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
assert tok.is_fast, "a fast tokenizer is required for offset-based loss masks"

lengths, too_long = {"language_core": [], "domain_reasoning": [], "tool_trajectory": []}, []
for example in a1_train + a1_val:
    rendered = render_with_mask(tok, example["messages"], example["tools"], cfg["student"]["max_seq_len"])
    assert_mask_invariants(tok, example, rendered, check_user_text=example["layer"] != "language_core")  # raises on any supervised user/system/tool-observation token
    lengths[example["layer"]].append(rendered["n_tokens"])
    if rendered["too_long"]:
        too_long.append(example["id"])

# training-format == evaluation-parser: every supervised tool call must parse back to the stored call
checked = 0
for example in [e for e in a1_train if e["layer"] == "tool_trajectory"][:100]:
    full, spans = assistant_spans(tok, example["messages"], example["tools"])
    assistant_messages = [m for m in example["messages"] if m["role"] == "assistant"]
    for (start, end), message in zip(spans, assistant_messages):
        calls, errors = parse_tool_calls(full[start:end])
        expected = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in message.get("tool_calls", [])]
        assert calls == expected and not errors, (example["id"], calls, expected)
        checked += 1
print(f"loss-mask invariants hold for {len(a1_train) + len(a1_val)} examples; {checked} assistant turns round-trip through the eval parser")
print("examples longer than max_seq_len (will be dropped, not truncated):", len(too_long))

example = next(e for e in a1_train if e["layer"] == "tool_trajectory") if n_tool else a1_train[0]
rendered = render_with_mask(tok, example["messages"], example["tools"])
print("\\n===== SUPERVISED TOKENS ONLY (everything else has label -100) =====")
run, runs = [], []
for token, label in zip(rendered["input_ids"], rendered["labels"]):
    if label != -100: run.append(token)
    elif run: runs.append(tok.decode(run)); run = []
if run: runs.append(tok.decode(run))
for segment in runs: print("[TRAIN]", segment.replace("\\n", "\\\\n")[:300])

fig, ax = plt.subplots(figsize=(8, 3.2))
for layer, color in zip(lengths, ["#257de0", "#f47230", "#00b894"]):
    if lengths[layer]:
        ax.hist(lengths[layer], bins=30, alpha=0.8, color=color, label=f"{layer} (n={len(lengths[layer])})")
ax.axvline(cfg["student"]["max_seq_len"], color=COLORS["muted"], lw=1); ax.set_xlabel("tokens per example"); ax.legend(frameon=False)
ax.set_title("Token length by layer (vertical line = max_seq_len)", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(paths["figures"] / "token_lengths.png"); plt.show()
""")

# ===========================================================================
md("""
## 7. A1 training (LoRA, restartable)
Qwen2.5-1.5B-Instruct, LoRA on all linear projections, fp16 on T4/P100 (bf16 on Ampere+), gradient checkpointing, gradient
accumulation, token-averaged loss over **assistant tokens only**. Checkpoints (adapter + optimizer + scaler) are written atomically
every `save_every` steps; re-running this cell resumes from the latest one and refuses to resume if the config or data digest changed.
A falling loss alone is **not** evidence that A1 works — Section 8 is the evidence.
""")
code("""
from a1.train import train

train_cfg = {**cfg["training"], "student": cfg["student"]["name"], "seed": SEED, "max_seq_len": cfg["student"]["max_seq_len"]}
train_digest = config_hash({"train": train_cfg, "train_sha": manifest["files"]["a1_train"]["sha256"],
                            "val_sha": manifest["files"]["a1_val"]["sha256"]})
result_path = paths["train"] / "train_result.json"
adapter_dir = paths["train"] / "adapter_final"

if RUN_TRAINING:
    if result_path.exists() and adapter_dir.exists() and P.read_json(result_path).get("digest") == train_digest:
        train_result = P.read_json(result_path)
        print("training already completed for this config/data digest; skipping")
    else:
        train_result = train(train_cfg, a1_train, a1_val, str(paths["train"]), train_digest, hf_token=HF_TOKEN, log=print)
        train_result["digest"] = train_digest
        P.write_json(result_path, train_result)
        gc.collect(); torch.cuda.empty_cache()
    print(json.dumps({k: v for k, v in train_result.items() if k != "dropped"}, indent=2))
    print("examples dropped at encoding:", len(train_result["dropped"]))
    if train_result["status"] != "completed":
        raise SystemExit("Training paused at the time budget. Re-run this cell (or a new session with this output attached) to resume.")
else:
    print("RUN_TRAINING=False: skipping")
""")
code("""
log_path = paths["train"] / "train_log.jsonl"
if log_path.exists():
    log = pd.read_json(log_path, lines=True)
    log.to_csv(paths["train"] / "train_log.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(log["step"], log["train_loss"], color=COLORS["A0"], lw=2, label="train loss (token-avg, assistant tokens)")
    val = log.dropna(subset=["val_loss"]) if "val_loss" in log else log.iloc[0:0]
    if len(val): ax.plot(val["step"], val["val_loss"], color=COLORS["A1"], lw=2, marker="o", ms=4, label="validation loss")
    ax.set_xlabel("optimizer step"); ax.set_ylabel("loss"); ax.yaxis.grid(True, color=COLORS["grid"]); ax.legend(frameon=False)
    ax.set_title("Training and validation loss (necessary, not sufficient: see Section 8)", loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(paths["figures"] / "loss_curves.png"); plt.show()
    print(log.tail(3).to_string(index=False))
""")

# ===========================================================================
md("""
## 8. Evaluation: A0 (untrained) vs A1 (trained), same harness, dev split
Both arms use **identical** code: same system prompt and tool schemas, real tool execution against each question's report,
greedy decoding, same turn limit and scoring. **Accuracy and tool-use success are reported separately** — a model that
answers from memory without tools can be correct but is not tool-using.

Dev is for decisions; the sealed test split is not touched here. Metrics are measured on a seeded random subset of the 883 dev
questions (`evaluation.dev_subset_size`); wide Wilson intervals on small subsets are expected, so read differences with
the paired sign test, not the point estimates alone.
""")
code("""
from a1.eval_harness import make_hf_generate_fn, render_prompt_factory
from a1.train import load_for_eval

dev_records = P.select_dev_subset(dev_records_all, cfg["evaluation"]["dev_subset_size"], SEED)
subset_digest = config_hash({"ids": [r["id"] for r in dev_records], "eval": cfg["evaluation"], "student": cfg["student"]["name"]})
P.write_json(paths["eval"] / "dev_subset_ids.json", {"digest": subset_digest, "ids": [r["id"] for r in dev_records]})
print("dev questions evaluated:", len(dev_records), "of", len(dev_records_all))

def run_arm(label, adapter):
    metrics_path = paths["eval"] / f"{label}_metrics.json"
    if metrics_path.exists() and P.read_json(metrics_path).get("subset_digest") == subset_digest and \\
            (label == "A0" or P.read_json(metrics_path).get("adapter_sha256") == P.adapter_digest(adapter)):
        print(f"{label}: metrics already computed for this subset/config; loading")
        return P.read_json(metrics_path), read_jsonl(paths["eval"] / f"{label}_scores.jsonl")
    model, tokenizer = load_for_eval(cfg["student"]["name"], str(adapter) if adapter else None, HF_TOKEN)
    generate = make_hf_generate_fn(model, tokenizer, cfg["evaluation"]["max_new_tokens"], cfg["evaluation"]["batch_size"])
    started = time.time()
    metrics, scores, states = P.evaluate_arm(
        label, generate, render_prompt_factory(tokenizer), dev_records, cfg, paths["eval"],
        progress=lambda turn, finished, total: print(f"  {label} turn {turn}: {finished}/{total} episodes finished", flush=True))
    metrics["subset_digest"] = subset_digest
    metrics["eval_seconds"] = round(time.time() - started, 1)
    if adapter:
        metrics["adapter_sha256"] = P.adapter_digest(adapter)
    P.write_json(metrics_path, metrics)
    (paths["eval"] / f"{label}_failures.md").write_text(P.failure_report(label, scores, states))
    del model, generate; gc.collect(); torch.cuda.empty_cache()
    return metrics, scores

if RUN_EVAL:
    metrics_a0, scores_a0 = run_arm("A0", None)
    print(json.dumps({"accuracy": metrics_a0["accuracy"]["label_clean_strict"], "tool_use": metrics_a0["tool_use"]}, indent=2)[:1500])
""")
code("""
if RUN_EVAL:
    if not adapter_dir.exists():
        raise RuntimeError("No trained adapter found. Run Section 7 first (RUN_TRAINING=True).")
    metrics_a1, scores_a1 = run_arm("A1", adapter_dir)
    print(json.dumps({"accuracy": metrics_a1["accuracy"]["label_clean_strict"], "tool_use": metrics_a1["tool_use"]}, indent=2)[:1500])
""")
code("""
if RUN_EVAL:
    rows = P.write_metrics_table({"A0": metrics_a0, "A1": metrics_a1}, paths["eval"] / "metrics_dev.csv")
    table = pd.DataFrame(rows)
    display(table[table.group != "error_taxonomy"].pivot_table(index=["group", "metric"], columns="arm", values="value").round(4))

    # -- accuracy and tool use, shown separately --
    panels = [("Final-answer accuracy (dev, label-clean, strict format)",
               [("accuracy", "label_clean_strict"), ("accuracy", "label_clean_lenient"), ("accuracy", "all_dev_strict")],
               ["clean strict", "clean lenient", "all strict"]),
              ("Tool-use success (dev)",
               [("tool_use", k) for k in ["any_tool_call_rate", "tool_selection_ok_rate", "call_validity_rate",
                                           "call_execution_success_rate", "fully_verified_trajectory_rate"]],
               ["any call", "both tools", "valid calls", "executed ok", "fully verified"])]
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
    for ax, (title, keys, names) in zip(axes, panels):
        width = 0.36
        for offset, (label, metrics) in zip((-width / 2, width / 2), (("A0", metrics_a0), ("A1", metrics_a1))):
            values = []
            for group, key in keys:
                node = metrics[group][key]
                values.append((node["accuracy"] if isinstance(node, dict) else node) or 0)
            bars = ax.bar([i + offset for i in range(len(values))], values, width=width, color=COLORS[label], label=label)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(names)), names, fontsize=8); ax.set_ylim(0, 1.1)
        ax.yaxis.grid(True, color=COLORS["grid"]); ax.set_axisbelow(True); ax.legend(frameon=False)
        ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(paths["figures"] / "a0_vs_a1.png"); plt.show()

    paired = [P.paired_comparison(scores_a0, scores_a1, key) for key in ("correct_strict", "trajectory_verified")]
    display(pd.DataFrame(paired))
    P.write_json(paths["eval"] / "paired_comparison.json", paired)
    hbar(metrics_a1["error_taxonomy"], "A1 dev error taxonomy (questions)", "a1_error_taxonomy.png")
    hbar(metrics_a0["error_taxonomy"], "A0 dev error taxonomy (questions)", "a0_error_taxonomy.png")
""")
code("""
if RUN_EVAL:
    display(Markdown((paths["eval"] / "A1_failures.md").read_text()[:6000]))
""")

# ===========================================================================
md("""
## 9. Sealed test split (disabled by default)
Do **not** enable this until the data, config, hyperparameters and adapter are final — opening the test split and then changing
anything invalidates it as a held-out measurement. Procedure: set `FREEZE_NOW=True` and run the cell (writes `FREEZE.json` with the
hashes of the config, training data and adapter); then set `RUN_SEALED_TEST=True` in `cfg` via the run flags and re-run. The cell
refuses to run if any frozen artifact changed. Run it **once**.
""")
code("""
if FREEZE_NOW:
    freeze = P.write_freeze(paths, cfg, adapter_dir, note="frozen before sealed-test evaluation")
    print("FREEZE.json written:", json.dumps(freeze, indent=2))

if RUN_SEALED_TEST:
    cfg["sealed_test"]["run"] = True
    freeze = P.check_freeze(paths, cfg, adapter_dir)          # raises PermissionError unless frozen and unchanged
    test_records = read_jsonl(paths["sealed_test"])
    print("OPENING SEALED TEST:", len(test_records), "questions; freeze from", freeze["frozen_utc"])
    test_metrics = {}
    for label, adapter in (("A0", None), ("A1", adapter_dir)):
        model, tokenizer = load_for_eval(cfg["student"]["name"], str(adapter) if adapter else None, HF_TOKEN)
        generate = make_hf_generate_fn(model, tokenizer, cfg["evaluation"]["max_new_tokens"], cfg["evaluation"]["batch_size"])
        metrics, _, _ = P.evaluate_arm(f"TEST_{label}", generate, render_prompt_factory(tokenizer), test_records, cfg, paths["eval"])
        test_metrics[label] = metrics
        del model, generate; gc.collect(); torch.cuda.empty_cache()
    P.write_metrics_table(test_metrics, paths["eval"] / "metrics_test.csv")
else:
    print("Sealed test split NOT opened (RUN_SEALED_TEST=False).")
""")

# ===========================================================================
md("""
## 10. Reproducibility export and acceptance checks
""")
code("""
# ---- acceptance checks: each is computed from artifacts, not asserted by prose ----
checks = {}
dev_ids, test_ids = guards["dev_ids"], guards["test_ids"]
all_a1 = a1_train + a1_val
checks["no A1 example sourced from FinQA dev/test"] = not any(e.get("finqa_id") in (dev_ids | test_ids) for e in all_a1)
checks["B1 examples absent from A1 files"] = not any(e["arm"] != "A1" for e in all_a1)
checks["all tool trajectories verified by re-execution"] = all(
    e["verification"]["status"] == "verified_tools_executed" for e in all_a1 if e["layer"] == "tool_trajectory")
checks[f"verified tool trajectories >= {MIN_TOOL_EXAMPLES}"] = n_tool >= MIN_TOOL_EXAMPLES
checks["loss-mask invariants (preflight)"] = True            # the preflight cell raises otherwise
checks["manifest checksums match files"] = all(P.sha256_file(i["path"]) == i["sha256"] for i in manifest["files"].values())
checks["adapter saved"] = adapter_dir.exists()
checks["sealed test unopened"] = not RUN_SEALED_TEST
if RUN_EVAL:
    checks["A0 and A1 evaluated on the same dev subset"] = metrics_a0["subset_digest"] == metrics_a1["subset_digest"]
display(pd.Series(checks, name="passed").to_frame())
assert all(checks.values()), [k for k, v in checks.items() if not v]
""")
code("""
export = paths["export"]
(export / "config_used.yaml").write_text(__import__("yaml").safe_dump(cfg, sort_keys=False))
subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=open(export / "pip_freeze.txt", "w"), check=False)
P.write_json(export / "env.json", ENV_RECORD)
P.write_json(export / "provenance.json", PROVENANCE)
P.write_json(export / "EXPERIMENT_RECORD.json", {
    "experiment": cfg["experiment"], "config_digest": config_hash(cfg), "seed": SEED,
    "data_manifest": {k: v["sha256"] for k, v in manifest["files"].items()},
    "adapter_sha256": P.adapter_digest(adapter_dir) if adapter_dir.exists() else None,
    "checks": checks,
    "measured_results": "see eval/metrics_dev.csv (produced by this run); nothing in docs/ is a result until this run completes",
})
if CLEAN_CHECKPOINTS_AT_END:
    shutil.rmtree(paths["train"] / "checkpoints", ignore_errors=True)

# Private bundle: everything small and useful, EXCLUDING gated-derived text (a1_train/a1_val, _private_gated).
import zipfile
bundle = "/kaggle/working/a1_artifacts_shareable.zip"
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
    for folder in ("export", "eval", "audit", "figures", "state"):
        for file in (paths["work"] / folder).rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(paths["work"]))
    for name in ("b1_full.jsonl", "b1_size_matched.jsonl", "manifest.json", "SHA256SUMS"):
        archive.write(paths["data"] / name, f"data/{name}")
    for file in adapter_dir.rglob("*") if adapter_dir.exists() else []:
        archive.write(file, file.relative_to(paths["work"]))
    if (paths["train"] / "train_log.jsonl").exists():
        archive.write(paths["train"] / "train_log.jsonl", "train/train_log.jsonl")

total = sum(f.stat().st_size for f in paths["work"].rglob("*") if f.is_file()) / 1024**3
print(f"/kaggle/working/a1_work is {total:.2f} GB (Kaggle keeps up to ~20 GB of output)")
print("shareable bundle:", bundle, f"({os.path.getsize(bundle) / 1e6:.1f} MB)")
""")
md("""
### Downloading the outputs
After **Save Version → Save & Run All** finishes, open the notebook's *Output* tab:
- `a1_artifacts_shareable.zip` — adapter, metrics (JSON/CSV), audit files, figures, logs, config, manifest, B1 data. Contains **no** gated Fino1-derived text.
- `a1_work/data/` — the full A1 train/val JSONL (contains gated/Llama-generated text: **keep private**), `manifest.json`, `SHA256SUMS`.
- `a1_work/train/adapter_final/` — the LoRA adapter (+ tokenizer files). Load with `PeftModel.from_pretrained(base, adapter_dir)`.
- `a1_work/eval/` — per-question scores, full traces, `metrics_dev.csv`, failure analyses.

To **resume or continue** in a new session: *Add Input → Your Datasets/Notebook output* and attach this version; Section 1 restores `a1_work/` automatically.
Never publish the output as a public Kaggle dataset without removing `a1_work/data/a1_*.jsonl` and `_private_gated/`.
""")

# ===========================================================================
notebook = {
    "cells": [{**cell, "id": f"a1-{index:03d}"} for index, cell in enumerate(cells)],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {"accelerator": "gpu", "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
for cell in notebook["cells"]:
    cell["source"] = cell["source"].splitlines(keepends=True)


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(notebook['cells'])} cells)")


if __name__ == "__main__":
    sys.exit(main())
