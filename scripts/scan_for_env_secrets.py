#!/usr/bin/env python3
"""Search the repository for the ACTUAL secret values stored in .env (values are never printed).

    python3 scripts/scan_for_env_secrets.py <repo_root>

Reports only file names and counts. Skips .git, the .env file itself, and files > 80 MB. Binary files are scanned as bytes.
Exit code 1 if any value is found anywhere except .env.
"""
import os
import sys

root = sys.argv[1]
secrets = {}
for line in open(os.path.join(root, ".env"), encoding="utf-8"):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if len(value) >= 8 and key.upper().endswith(("KEY", "TOKEN", "SECRET")) or "KEY" in key.upper() or "TOKEN" in key.upper():
            if len(value) >= 8:
                secrets[key.strip()] = value.encode()
print("secret values loaded from .env:", sorted(secrets))      # names only
hits, scanned = [], 0
for dirpath, dirnames, filenames in os.walk(root):
    dirnames[:] = [d for d in dirnames if d != ".git"]
    for name in filenames:
        path = os.path.join(dirpath, name)
        if os.path.abspath(path) == os.path.abspath(os.path.join(root, ".env")):
            continue
        try:
            if os.path.getsize(path) > 80_000_000:
                continue
            data = open(path, "rb").read()
        except OSError:
            continue
        scanned += 1
        for key, value in secrets.items():
            if value in data:
                hits.append((os.path.relpath(path, root), key))
print("files scanned:", scanned)
print("files containing a secret value:", len(hits))
for rel, key in hits:
    print("  FOUND", key, "in", rel)
sys.exit(1 if hits else 0)
