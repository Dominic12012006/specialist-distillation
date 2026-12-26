"""The committed B2 results pass their audit, and the committed derived files match what the script builds from them."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_b2_report", ROOT / "scripts" / "build_b2_report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


@pytest.fixture(scope="module")
def audit():
    return R.run_audit()


def test_every_audit_check_passes(audit):
    assert audit["ok"], [c for c in audit["checks"] if not c["ok"]]


def test_committed_audit_report_and_tables_are_current(audit, tmp_path, monkeypatch):
    assert json.loads((R.B2_DIR / "b2_audit.json").read_text()) == audit
    assert (R.B2_DIR / "B2_FINAL_REPORT.md").read_text() == R.build_report(audit)
    committed = {n: (R.B2_DIR / n).read_text() for n in ("b2_summary.csv", "b2_comparisons.csv")}
    (tmp_path / "b2_results.json").write_text((R.B2_DIR / "b2_results.json").read_text())
    monkeypatch.setattr(R, "B2_DIR", tmp_path)
    R.write_tables()
    assert committed == {n: (tmp_path / n).read_text() for n in committed}


def test_no_claim_of_superiority_over_a1_or_b1():
    text = (R.B2_DIR / "B2_FINAL_REPORT.md").read_text()
    assert "outperform" not in text and text.count("**Evidence: supported (second arm better).**") == 4      # the two A0 arms x two metrics
    assert text.count("**Evidence: not supported.**") == 8


@pytest.mark.parametrize("tamper", ["accuracy", "pvalue", "table", "ci", "taxonomy", "label"])
def test_audit_detects_tampering(tamper):
    block = copy.deepcopy(R.load("b2_results.json")["dev883"])
    c = block["comparisons"][0]
    if tamper == "accuracy":
        block["arms"]["B2"]["metrics"]["accuracy.all_dev_strict"]["per_seed"]["42"] = 0.4345
    elif tamper == "pvalue":
        c["per_seed"][2]["p_sign"] = 0.0066
    elif tamper == "table":
        c["per_seed"][0]["only_b"] += 5
    elif tamper == "ci":
        c["seed_averaged_difference_b_minus_a"].update(ci_low=0.0072, ci_high=0.0094)
    elif tamper == "taxonomy":
        block["arms"]["A1"]["failure_taxonomy_mean"]["retrieval_failure"] += 1
    else:
        c["evidence"]["label"] = "supported (second arm better)"
    audit = R.Audit()
    R.audit_block(audit, block, "dev883", 883)
    assert not all(x["ok"] for x in audit.checks)
