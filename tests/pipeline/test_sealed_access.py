import pytest
import yaml
from pathlib import Path

from a1 import pipeline as P
from domain.finqa.data.prepare_dataset import write_jsonl
from tests.pipeline.helpers import make_record

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def env(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
    paths = P.make_paths(tmp_path / "work")
    table = lambda tag: [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["uid", tag, "1"]]  # noqa: E731
    train = [make_record(f"TR{i}/2020/page_1.pdf-1", table=table(f"tr{i}")) for i in range(3)]
    dev = [make_record("DV0/2020/page_1.pdf-1", split="dev", table=table("dv"))]
    test = [make_record("TS0/2020/page_1.pdf-1", split="test", table=table("ts"))]
    write_jsonl(paths["processed"] / "train.jsonl", train)
    write_jsonl(paths["processed"] / "dev.jsonl", dev)
    write_jsonl(paths["sealed_test"], test)
    return cfg, paths


def test_every_sealed_read_is_logged_with_purpose_caller_and_hash(env):
    cfg, paths = env
    P.finqa_audit_stage(paths, 42, 3)
    P.load_guards(paths)
    summary = P.audit_sealed_log(paths)
    assert summary["reads"] == 2 and summary["by_purpose"] == {"exclusion_fingerprints_only": 2}
    assert set(summary["callers"]) == {"finqa_audit_stage", "load_guards"}
    assert summary["violations"] == [] and summary["file_hash_stable"] and summary["final_evaluation_reads"] == 0


def test_final_evaluation_read_needs_a_verified_freeze_and_unknown_purposes_fail(env):
    _, paths = env
    with pytest.raises(PermissionError):
        P.read_sealed(paths, "final_evaluation")
    with pytest.raises(PermissionError):
        P.read_sealed(paths, "curiosity", freeze_verified=True)
    assert not (paths["export"] / "SEALED_ACCESS_LOG.jsonl").exists()          # refused reads leave no trace of access
    rows = P.read_sealed(paths, "final_evaluation", freeze_verified=True)
    assert rows[0]["id"] == "TS0/2020/page_1.pdf-1"
    assert P.audit_sealed_log(paths)["final_evaluation_reads"] == 1


def test_exclusion_stage_never_keeps_test_labels(env):
    _, paths = env
    guards = P.load_guards(paths)
    assert all("program" not in r and "execution_answer" not in r and "gold_answer" not in r for r in guards["test_shadow"])


def adapters(tmp_path):
    out = {}
    for name in ("A1/seed_42", "A1/seed_123"):
        d = tmp_path / "ad" / name.replace("/", "_")
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(name.encode())
        out[name] = d
    return out


def test_multi_adapter_freeze_and_sealed_gate(env, tmp_path):
    cfg, paths = env
    write_jsonl(paths["data"] / "a1_train.jsonl", [{"id": "x"}])
    ads = adapters(tmp_path)
    selection = {"A1": [42, 123]}
    # not frozen / wrong confirmation / run flag off: all refuse
    with pytest.raises(PermissionError):
        P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")                 # run flag false
    cfg["sealed_test"]["run"] = True
    with pytest.raises(PermissionError):
        P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")                 # no FREEZE.json
    cfg["sealed_test"]["run"] = False
    freeze = P.write_freeze_multi(paths, cfg, ads, selection, "final")
    assert freeze["selection"] == selection and set(freeze["adapters"]) == set(ads) and "a1_train.jsonl" in freeze["data_sha256"]
    cfg["sealed_test"]["run"] = True                                                    # flipping the switch must not unfreeze
    with pytest.raises(PermissionError):
        P.check_freeze_multi(paths, cfg, ads, "yes")                                    # wrong confirmation string
    assert P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")["selection"] == selection
    # any later change is detected
    (ads["A1/seed_42"] / "adapter_model.safetensors").write_bytes(b"retrained")
    with pytest.raises(PermissionError, match="adapter:A1/seed_42"):
        P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")
    (ads["A1/seed_42"] / "adapter_model.safetensors").write_bytes(b"A1/seed_42")
    write_jsonl(paths["data"] / "a1_train.jsonl", [{"id": "changed"}])
    with pytest.raises(PermissionError, match="data:a1_train.jsonl"):
        P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")
    write_jsonl(paths["data"] / "a1_train.jsonl", [{"id": "x"}])
    with pytest.raises(PermissionError, match="adapter set"):
        P.check_freeze_multi(paths, cfg, {"A1/seed_42": ads["A1/seed_42"]}, "I_CONFIRM_FINAL_FREEZE")
    # the sealed test can be opened exactly once
    P.read_sealed(paths, "final_evaluation", freeze_verified=True)
    with pytest.raises(PermissionError, match="already opened"):
        P.check_freeze_multi(paths, cfg, ads, "I_CONFIRM_FINAL_FREEZE")


def test_notebook_final_never_reads_sealed_path_directly():
    text = (ROOT / "scripts" / "build_a1_final_notebook.py").read_text() if (ROOT / "scripts" / "build_a1_final_notebook.py").exists() else ""
    if not text:
        pytest.skip("final notebook builder not present yet")
    assert 'read_jsonl(paths["sealed_test"])' not in text
