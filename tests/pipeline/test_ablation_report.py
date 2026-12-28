"""The committed ablation results pass their audit, and the derived files match what the script builds."""
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_ablation_report", ROOT / "scripts" / "build_ablation_report.py")
A = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = A          # the raw audit's worker processes import it by name
spec.loader.exec_module(A)
TABLES = ("ablation_summary.csv", "ablation_comparisons.csv", "exploratory_comparisons.csv")
DERIVED = (*TABLES, "raw_audit.json", "per_question_outcomes.csv")
SMALL = 200          # bootstrap resamples in the tamper tests, which look at other checks


@pytest.fixture
def copy(tmp_path, monkeypatch):
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir(), out.mkdir()
    for name in ("followup_results.json", "status.json", "environment.json"):
        shutil.copy(A.RAW / name, raw)
    for name in DERIVED:
        shutil.copy(A.OUT / name, out)
    monkeypatch.setattr(A, "RAW", raw)
    monkeypatch.setattr(A, "OUT", out)
    A.outcomes.cache_clear()
    yield raw, out
    A.outcomes.cache_clear()


def test_audit_passes_and_is_current():
    A.outcomes.cache_clear()
    audit = A.run_audit()
    assert audit["ok"], [c for c in audit["checks"] if not c["ok"]]
    assert json.loads((A.OUT / "ablation_audit.json").read_text()) == json.loads(json.dumps(audit))


def test_committed_tables_are_current(copy):
    committed = {n: (copy[1] / n).read_text() for n in TABLES}
    A.write_tables()
    assert committed == {n: (copy[1] / n).read_text() for n in TABLES}


def test_shared_bootstrap_equals_the_project_bootstrap():
    result = A.read_json(A.RAW / "followup_results.json")
    a, b = [A.S.seed_average([f[s] for s in sorted(f)]) for f in (A.flags(result, "L0", "correct"), A.flags(result, "X5_staged", "correct"))]
    assert A.shared_bootstrap([(a, b)], 500)[0] == A.S.bootstrap_mean_diff(a, b, 500, 0)


@pytest.mark.parametrize("tamper,check", [("metric", "ablations: "), ("label", "whole-family Holm"), ("job", "status.json"), ("sealed", "sealed test"), ("outcome", "per_question_outcomes.csv")])
def test_audit_detects_tampering(tamper, check, copy):
    raw, out = copy
    name = {"metric": "followup_results.json", "label": "followup_results.json", "job": "status.json", "sealed": "environment.json"}.get(tamper)
    if tamper == "outcome":
        lines = (out / "per_question_outcomes.csv").read_text().splitlines()
        cells = lines[1].split(",")
        cells[-1] = str(int(cells[-1]) ^ A.CORRECT)
        (out / "per_question_outcomes.csv").write_text("\n".join([lines[0], ",".join(cells), *lines[2:]]) + "\n")
    else:
        data = A.read_json(raw / name)
        if tamper == "metric":
            data["arms"]["1.5b"]["X4_unverified"]["metrics"][A.ACC]["per_seed"]["42"] += 0.01
        elif tamper == "label":
            data["families"]["x3_factorial"]["comparisons"][1]["evidence"]["label"] = "supported (second arm better)"
        elif tamper == "job":
            data["already done"].pop()
        else:
            data["sealed_test_access"]["final_evaluation_reads"] = 1
        (raw / name).write_text(json.dumps(data))
    failed = [c["check"] for c in A.run_audit(SMALL)["checks"] if not c["ok"]]
    assert any(check in c for c in failed), failed


def test_nothing_private_or_licensed_is_published():
    """Only ids and flags per question, and no Kaggle account name."""
    header, *rows = (A.OUT / "per_question_outcomes.csv").read_text().splitlines()
    assert len(rows) == 883 and all(re.fullmatch(r"[A-Z.]+/\d{4}/page_\d+\.pdf-\d+(,\d{1,2}){35}", r) for r in rows)
    assert set(re.findall(r"/kaggle/input/notebooks/([^/]+)/", (A.OUT / "run_log_redacted.txt").read_text())) == {"<account>"}


def test_raw_audit_is_reproducible_when_the_traces_are_present(copy, monkeypatch):
    source = ROOT / "results" / "followup" / "ablations_results"
    if not (source / "runs/X1_no_domain/seed_42/eval/dev883/traces.jsonl").exists():
        pytest.skip("raw traces are not in the repository")
    monkeypatch.setattr(A, "RAW", source)
    committed = {n: (copy[1] / n).read_text() for n in ("raw_audit.json", "per_question_outcomes.csv")}
    A.run_raw_audit(workers=2)
    assert committed == {n: (copy[1] / n).read_text() for n in committed}
