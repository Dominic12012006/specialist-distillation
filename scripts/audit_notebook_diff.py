#!/usr/bin/env python3
"""Diff the executed notebook (from Kaggle outputs) against the delivered notebook. Read-only.

    python3 -I scripts/audit_notebook_diff.py <executed.ipynb> <delivered.ipynb>

Prints cell-level differences for non-%%writefile cells. Does not print outputs.
"""
import difflib
import json
import sys


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"], c["cell_type"]) for c in nb["cells"]]


a, b = cells(sys.argv[1]), cells(sys.argv[2])
print("cells executed:", len(a), "delivered:", len(b))
da = [s for s, t in a if not s.startswith("%%writefile")]
db = [s for s, t in b if not s.startswith("%%writefile")]
print("non-writefile cells executed:", len(da), "delivered:", len(db))
wa = {s.split("\n", 1)[0]: s for s, t in a if s.startswith("%%writefile")}
wb = {s.split("\n", 1)[0]: s for s, t in b if s.startswith("%%writefile")}
print("writefile cells identical:", sum(wa.get(k) == v for k, v in wb.items()), "of", len(wb))
n = 0
for i, (x, y) in enumerate(zip(da, db)):
    if x != y:
        n += 1
        print(f"--- cell {i} differs")
        for line in difflib.unified_diff(y.splitlines(), x.splitlines(), "delivered", "executed", lineterm="", n=0):
            if not line.startswith(("---", "+++", "@@")):
                print("   ", line[:200])
print("differing non-writefile cells:", n)
