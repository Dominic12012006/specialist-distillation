"""The committed confidence, typo and quantization results pass their audit, and the derived files are current."""
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_reliability_report", ROOT / "scripts" / "build_reliability_report.py")
B = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = B
spec.loader.exec_module(B)
TABLES = ("reliability_summary.csv", "reliability_comparisons.csv")
SMALL = 200


@pytest.fixture
def out(tmp_path, monkeypatch):
    for name in ("raw_audit.json", "per_question.csv", "run_log_redacted.txt"):
        shutil.copy(B.OUT / name, tmp_path)
    monkeypatch.setattr(B, "OUT", tmp_path)
    B.table.cache_clear()
    yield tmp_path
    B.table.cache_clear()


def test_audit_and_tables_are_current(out):
    committed = ROOT / "results" / "followup" / "reliability"
    audit = B.run_audit()
    assert audit["ok"], [c for c in audit["checks"] if not c["ok"]]
    assert json.loads((committed / "reliability_audit.json").read_text()) == json.loads(json.dumps(audit))
    B.write_tables(audit)
    assert all((out / n).read_text() == (committed / n).read_text() for n in TABLES)


@pytest.mark.parametrize("column,check", [("correct:A1:42", "per_question.csv reproduces"), ("typo:B1_full:123", "clean and typo accuracy"), ("flags:A1_Q8_0:456", "per_question.csv reproduces"), ("confidence:B2:42", "calibration metrics")])
def test_audit_detects_tampering(column, check, out):
    header, *rows = [line.split(",") for line in (out / "per_question.csv").read_text().splitlines()]
    k = header.index(column)
    row = next(r for r in rows if r[k] != "")
    row[k] = "0.001" if column.startswith("confidence") else str(int(row[k]) ^ (1 if column.startswith("correct") else B.A.CORRECT))
    (out / "per_question.csv").write_text("\n".join(map(",".join, [header, *rows])) + "\n")
    failed = [c["check"] for c in B.run_audit(SMALL)["checks"] if not c["ok"]]
    assert any(check in c for c in failed), failed


def test_nothing_private_or_licensed_is_published():
    header, *rows = (B.OUT / "per_question.csv").read_text().splitlines()
    assert len(rows) == 883 and all(re.fullmatch(r"[A-Z.]+/\d{4}/page_\d+\.pdf-\d+(,[\d.e-]*){43}", r) for r in rows)
    assert set(re.findall(r"/kaggle/input/notebooks/([^/]+)/", (B.OUT / "run_log_redacted.txt").read_text())) == {"<account>"}


def test_raw_audit_is_reproducible_when_the_traces_are_present(out):
    if not (B.RAW / "runs/A1_Q8_0/seed_42/eval/dev883/traces.jsonl").exists():
        pytest.skip("raw traces are not in the repository")
    committed = {n: (out / n).read_text() for n in ("raw_audit.json", "per_question.csv")}
    B.run_raw_audit(workers=2)
    assert committed == {n: (out / n).read_text() for n in committed}
