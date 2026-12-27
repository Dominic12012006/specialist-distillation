"""The committed follow-up results pass their audit, and the derived files match what the script builds."""
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_followup_report", ROOT / "scripts" / "build_followup_report.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
INPUTS = ("followup_results.json", "diagnosis_a1_b2.json", "status.json", "environment.json")
TABLES = ("followup_summary.csv", "followup_comparisons.csv", "language_probes.csv", "probe_contrasts_exploratory.csv")


def test_audit_passes_and_committed_files_are_current(tmp_path, monkeypatch):
    audit = F.run_audit()
    assert audit["ok"], [c for c in audit["checks"] if not c["ok"]]
    assert json.loads((F.OUT / "followup_audit.json").read_text()) == json.loads(json.dumps(audit))
    committed = {n: (F.OUT / n).read_text() for n in TABLES}
    shutil.copy(F.OUT / "followup_results.json", tmp_path)
    monkeypatch.setattr(F, "OUT", tmp_path)
    F.write_tables()
    assert committed == {n: (tmp_path / n).read_text() for n in TABLES}


@pytest.mark.parametrize("tamper", ["b2_value", "unanswered", "probe", "job", "sealed"])
def test_audit_detects_tampering(tamper, tmp_path, monkeypatch):
    data = {n: F.load(n) for n in INPUTS}
    r = data["followup_results.json"]
    if tamper == "b2_value":
        r["arms"]["1.5b"]["B2"]["metrics"]["tool_use.answered_rate"]["per_seed"]["42"] += 0.01
    elif tamper == "unanswered":
        r["diagnosis"]["L0"]["seeds"]["42"]["unanswered_ids"].pop()
    elif tamper == "probe":
        r["probes"]["L1"]["42"]["squad_em"] = 0.5555
    elif tamper == "job":
        data["status.json"]["already done"].remove("eval-1.5b-L1-seed42-dev883")
    else:
        data["environment.json"]["sealed_test_access"]["final_evaluation_reads"] = 1
    for name, value in data.items():
        (tmp_path / name).write_text(json.dumps(value))
    monkeypatch.setattr(F, "OUT", tmp_path)
    assert not F.run_audit()["ok"]


def test_student_t_matches_published_values():
    for df, critical in ((2, 4.3027), (4, 2.7764), (10, 2.2281)):
        assert F.t_critical(df) == pytest.approx(critical, abs=1e-3)


def test_analysis_states_the_gate_and_no_account_name_is_published():
    text = (F.OUT / "FOLLOWUP_ANALYSIS.md").read_text()
    assert "**not passed**" in text and "exploratory" in text
    log = (F.OUT / "run_log_redacted.txt").read_text()
    assert set(re.findall(r"/kaggle/input/notebooks/([^/]+)/", log)) == {"<account>"}
