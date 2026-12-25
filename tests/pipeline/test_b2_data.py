import json
import os

import pytest

from a1 import b2_data as D
from a1.finqa_data import read_jsonl
from domain.finqa.data.prepare_dataset import write_jsonl
from tests.pipeline.b2_helpers import SEEDS, b2_cfg_small, build_a1_output, tree_snapshot


@pytest.fixture(scope="module")
def a1out(tmp_path_factory):
    return build_a1_output(tmp_path_factory.mktemp("b2data"))


def validate(a1out, **kw):
    cfg = b2_cfg_small(a1out["b2cfg"])
    return D.validate_a1_output(str(a1out["root"]), cfg, SEEDS, **kw)


def failed(report):
    return {c["name"] for c in report["failed"]}


def test_valid_a1_output_passes_every_check_and_is_not_modified(a1out):
    before = tree_snapshot(a1out["input_dir"])
    report = validate(a1out)
    assert report["ok"], report["failed"]
    assert len(report["checks"]) >= 30 and report["facts"]["n_tool_questions"] == 8
    assert report["facts"]["a1_candidate_temperature"] == 0.6
    assert tree_snapshot(a1out["input_dir"]) == before                   # read-only: the A1 input is never modified


def test_locate_a1_output_finds_the_attached_notebook_output(a1out):
    found = D.locate_a1_output(search_roots=(str(a1out["input_dir"]),))
    assert found == str(a1out["root"])
    assert D.locate_a1_output(search_roots=("/nonexistent",), override="/x/y") == "/x/y"


def test_locate_reports_missing_and_ambiguous_inputs(tmp_path, a1out):
    with pytest.raises(FileNotFoundError, match="Add Input"):
        D.locate_a1_output(search_roots=(str(tmp_path),))
    for name in ("one", "two"):
        (tmp_path / name / "a1_final" / "work").mkdir(parents=True)
        (tmp_path / name / "a1_final" / "runs").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="Several A1 outputs"):
        D.locate_a1_output(search_roots=(str(tmp_path),))


def test_locate_prior_b2_output(tmp_path):
    (tmp_path / "b2-session1" / "b2_smartad" / "work").mkdir(parents=True)
    (tmp_path / "other" / "b2_smartad").mkdir(parents=True)               # empty: not a usable previous output
    assert D.locate_prior_b2_output((str(tmp_path),)) == [str(tmp_path / "b2-session1" / "b2_smartad")]


def test_missing_required_file_fails_fast(a1out, tmp_path):
    import shutil
    copy = tmp_path / "a1_final"
    shutil.copytree(a1out["root"], copy)
    os.remove(copy / "work" / "teacher" / "accepted.jsonl")
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert not report["ok"] and "file present: work/teacher/accepted.jsonl" in failed(report)


def mutate_copy(a1out, tmp_path):
    import shutil
    copy = tmp_path / "a1_final"
    shutil.copytree(a1out["root"], copy)
    return copy


def test_hash_mismatch_of_a1_training_data_is_detected(a1out, tmp_path):
    copy = mutate_copy(a1out, tmp_path)
    rows = read_jsonl(copy / "work" / "data" / "a1_train.jsonl")
    rows[0]["messages"][-1]["content"] += " tampered"
    write_jsonl(copy / "work" / "data" / "a1_train.jsonl", rows)
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert "a1_train: SHA-256 equals the A1 data manifest" in failed(report)


def test_a_tampered_teacher_trajectory_fails_reverification(a1out, tmp_path):
    copy = mutate_copy(a1out, tmp_path)
    rows = read_jsonl(copy / "work" / "teacher" / "accepted.jsonl")
    rows[0]["messages"][1]["content"] = '{"results": []}'                    # an observation the real tool would never return
    write_jsonl(copy / "work" / "teacher" / "accepted.jsonl", rows)
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert "every A1 trajectory re-verifies (real tool re-execution)" in failed(report)


def test_different_training_recipe_or_protocol_in_a1_is_detected(a1out, tmp_path):
    copy = mutate_copy(a1out, tmp_path)
    cfg_path = copy / "runs" / "A1" / "seed_42" / "config.json"
    data = json.loads(cfg_path.read_text())
    data["config"]["training"]["lr"] = 0.001
    cfg_path.write_text(json.dumps(data))
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert "A1 seed 42: recorded training recipe equals B2's recipe" in failed(report)
    data["config"]["training"]["lr"] = a1out["b2cfg"]["training"]["lr"]
    data["config"]["protocol_digest"] = "0" * 64
    cfg_path.write_text(json.dumps(data))
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert "A1 seed 42: prompt/tool protocol digest equals the current one" in failed(report)


def test_missing_a1_adapter_matters_only_when_re_evaluation_is_requested(a1out, tmp_path):
    copy = mutate_copy(a1out, tmp_path)
    os.remove(copy / "runs" / "A1" / "seed_123" / "adapter_final" / "adapter_model.safetensors")
    cfg = b2_cfg_small(a1out["b2cfg"])
    assert not D.validate_a1_output(str(copy), cfg, SEEDS, require_adapters=True)["ok"]
    assert D.validate_a1_output(str(copy), cfg, SEEDS, require_adapters=False)["ok"]


def test_leakage_and_pool_violations_are_detected(a1out, tmp_path):
    copy = mutate_copy(a1out, tmp_path)
    pool = json.loads((copy / "work" / "audit" / "train_pool_ids.json").read_text())
    accepted = read_jsonl(copy / "work" / "teacher" / "accepted.jsonl")
    (copy / "work" / "audit" / "train_pool_ids.json").write_text(json.dumps([p for p in pool if p != accepted[0]["id"]]))
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert "accepted questions are in the clean train pool, in train, and not in dev" in failed(report)


def test_wrong_temperature_note_is_a_warning_not_a_failure(a1out, tmp_path):
    import yaml
    copy = mutate_copy(a1out, tmp_path)
    (copy / "config_used.yaml").write_text(yaml.safe_dump({"teacher": {"request_params": {"temperature": 0.9}}}))
    report = D.validate_a1_output(str(copy), b2_cfg_small(a1out["b2cfg"]), SEEDS)
    assert report["ok"] and any("temperature" in w["name"] for w in report["warnings"])


def test_pinned_source_hash_and_counts_are_enforced(a1out):
    cfg = b2_cfg_small(a1out["b2cfg"])
    cfg["finqa"]["expected_source_sha256"] = {**cfg["finqa"]["expected_source_sha256"], "train": "f" * 64}
    cfg["finqa"]["expected_counts"] = {**cfg["finqa"]["expected_counts"], "dev": 999}
    report = D.validate_a1_output(str(a1out["root"]), cfg, SEEDS)
    assert {"train: source SHA-256 equals the pinned value", "dev: count 6 == 999"} <= failed(report)
