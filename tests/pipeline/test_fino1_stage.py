import yaml
from pathlib import Path

from a1 import pipeline as P
from tests.pipeline.test_fino1_audit import RECORDS, TRAIN, row

ROOT = Path(__file__).resolve().parents[2]


def real_layout(record):
    r = row(record)
    r["Open-ended Verifiable Question"] += "\nAnswer:"          # the real Fino1 prompt layout
    return r


def test_fino1_stage_excludes_records_outside_the_clean_pool_and_logs_it(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
    paths = P.make_paths(tmp_path / "w")
    entries, summary = P.fino1_stage(paths, [real_layout(TRAIN)], RECORDS, cfg, 42, pool_ids=[TRAIN["id"]])
    assert len(entries) == 1 and summary["excluded_outside_clean_unflagged_pool"] == 0 and summary["accepted"] == 1
    entries, summary = P.fino1_stage(paths, [real_layout(TRAIN)], RECORDS, cfg, 42, pool_ids=["something-else"])
    assert entries == [] and summary["excluded_outside_clean_unflagged_pool"] == 1 and summary["accepted_after_cap"] == 0


def test_fino1_stage_skips_cleanly_when_dataset_is_unavailable(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
    paths = P.make_paths(tmp_path / "w")
    entries, summary = P.fino1_stage(paths, None, RECORDS, cfg, 42, pool_ids=[])
    assert entries == [] and summary["status"] == "skipped_dataset_unavailable"
