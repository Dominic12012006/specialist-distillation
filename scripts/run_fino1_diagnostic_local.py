#!/usr/bin/env python3
"""Run the privacy-safe Fino1 diagnostic locally using HF_TOKEN from the repo's .env.

    python3 scripts/run_fino1_diagnostic_local.py <repo_root> <finqa_processed_dir> <out_json> [--check-only]

* The token is read from ``.env`` (or the environment) and is NEVER printed or written.
* The gated parquet is downloaded to ``~/.cache/a1_fino1/`` (outside the repository) and only
  aggregate statistics from ``scripts/diagnose_fino1_alignment.py`` are printed or saved.
* Only FinQA train.jsonl and dev.jsonl are read; the sealed test file is never opened.
* ``--check-only`` verifies token validity and gated access via HTTP status codes only.
"""
import os
import subprocess
import sys

REPO, FINQA_DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
CHECK_ONLY = "--check-only" in sys.argv


def load_env(path):
    values = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


env = load_env(os.path.join(REPO, ".env"))
token = os.environ.get("HF_TOKEN") or env.get("HF_TOKEN")
print("HF_TOKEN available:", bool(token))
if not token:
    raise SystemExit("no HF_TOKEN in environment or .env")

import requests  # noqa: E402

H = {"Authorization": f"Bearer {token}"}
r = requests.get("https://huggingface.co/api/whoami-v2", headers=H, timeout=30)
print("token valid (whoami HTTP status):", r.status_code)
URL = "https://huggingface.co/datasets/TheFinAI/Fino1_Reasoning_Path_FinQA/resolve/main/data/train.parquet"
head = requests.head(URL, headers=H, timeout=30, allow_redirects=True)
print("gated dataset access (HEAD HTTP status):", head.status_code, "| size bytes:", head.headers.get("Content-Length"))
if CHECK_ONLY or head.status_code != 200:
    raise SystemExit(0 if head.status_code == 200 else 2)

cache = os.path.expanduser("~/.cache/a1_fino1")
os.makedirs(cache, exist_ok=True)
path = os.path.join(cache, "train.parquet")
if not os.path.exists(path):
    with requests.get(URL, headers=H, timeout=120, stream=True) as resp:
        resp.raise_for_status()
        with open(path + ".part", "wb") as handle:
            for chunk in resp.iter_content(1 << 20):
                handle.write(chunk)
    os.replace(path + ".part", path)
print("downloaded to (outside repo):", cache)

child = dict(os.environ)  # token is not passed on: the diagnostic reads a local parquet
child.pop("HF_TOKEN", None)
subprocess.run([sys.executable, os.path.join(REPO, "scripts", "diagnose_fino1_alignment.py"), "--repo", REPO,
                "--finqa-dir", FINQA_DIR, "--parquet", path, "--out", OUT], check=True, env=child)
