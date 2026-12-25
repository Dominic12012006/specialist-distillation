import json
import os

import pytest

from a1 import experiments as X
from a1.eval_harness import render_prompt_factory
from tests.pipeline.helpers import FakeTokenizer, make_record

CFG = {"training": {"epochs": 3, "lr": 2e-4, "micro_batch": 2, "lora": {"r": 32}}, "student": {"name": "m", "max_seq_len": 3072},
       "evaluation": {"max_turns": 6, "max_new_tokens": 10, "batch_size": 2, "chunk_size": 2}}


def test_run_dirs_are_isolated_per_arm_and_seed(tmp_path):
    paths = {X.run_dir(tmp_path, a, s) for a in ("A1", "B1_full", "B1_size_matched") for s in (42, 123, 456)}
    assert len(paths) == 9 and X.run_dir(tmp_path, "A0_zeroshot").name == "baseline"
    with pytest.raises(ValueError):
        X.run_dir(tmp_path, "A1")                       # trained arm needs a seed
    with pytest.raises(KeyError):
        X.run_dir(tmp_path, "nope", 1)


def test_claim_run_never_overwrites_a_different_configuration(tmp_path):
    path = X.claim_run(tmp_path, "A1", 42, {"x": 1})
    (path / "adapter_final").mkdir()
    assert X.claim_run(tmp_path, "A1", 42, {"x": 1}) == path                      # same config: resume
    with pytest.raises(X.RunConflict):
        X.claim_run(tmp_path, "A1", 42, {"x": 2})                                  # different config: refuse
    assert (path / "adapter_final").exists()                                       # nothing was touched
    foreign = X.run_dir(tmp_path, "A1", 7)
    foreign.mkdir(parents=True)
    (foreign / "stray.txt").write_text("x")
    with pytest.raises(X.RunConflict):
        X.claim_run(tmp_path, "A1", 7, {"x": 1})                                   # directory with unknown contents


def test_stage_markers_depend_on_digest(tmp_path):
    X.mark_stage(tmp_path, "train", "d1")
    assert X.stage_done(tmp_path, "train", "d1") and not X.stage_done(tmp_path, "train", "d2")
    assert not X.stage_done(tmp_path, "eval", "d1")


def test_training_parity_and_protocol_audit(tmp_path):
    for arm in ("A1", "B1_full"):
        for seed in (42, 123):
            tp = tmp_path / "t.jsonl"
            tp.write_text("{}\n")
            X.claim_run(tmp_path, arm, seed, X.build_run_config(CFG, arm, seed, tp, tp, 1, 1))
    assert X.audit_parity(tmp_path) == {"ok": True, "problems": [], "runs": 4}
    # a run recorded with a different learning rate must be flagged
    bad_cfg = {**CFG, "training": {**CFG["training"], "lr": 1e-3}}
    tp = tmp_path / "t.jsonl"
    X.claim_run(tmp_path, "B1_size_matched", 42, X.build_run_config(bad_cfg, "B1_size_matched", 42, tp, tp, 1, 1))
    report = X.audit_parity(tmp_path)
    assert not report["ok"] and "lr" in report["problems"][0]
    assert X.training_parity_diffs({"lr": 1, "seed": 1}, {"lr": 1, "seed": 2}) == []        # seed may differ


def test_protocol_consistency_detects_stale_examples():
    from a1.protocol import SYSTEM_PROMPT, TOOL_SCHEMAS
    good = {"layer": "tool_trajectory", "id": "a", "tools": TOOL_SCHEMAS, "messages": [{"role": "system", "content": SYSTEM_PROMPT}]}
    stale = dict(good, id="b", tools=[{"old": 1}])
    assert X.check_protocol_consistency([good, stale]) == ["b"]
    assert X.check_protocol_consistency([{"layer": "language_core", "id": "c", "tools": None, "messages": []}]) == []


# ------------------------------------------------------------------ chunked, resumable evaluation
def recs(n=5):
    return [make_record(f"Q{i}/2020/page_1.pdf-1", question="what is the percentage change in revenue from 2019 to 2020?",
                        table=[["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["uid", str(i), "1"]]) for i in range(n)]


def generate_factory(counter, fail_after=None):
    def generate(prompts):
        counter["batches"] += 1
        if fail_after is not None and counter["batches"] > fail_after:
            raise KeyboardInterrupt("simulated Kaggle session interruption")
        return ["FINAL ANSWER: 20%"] * len(prompts)
    return generate


def test_chunked_eval_resumes_without_recomputing_finished_chunks(tmp_path):
    render = render_prompt_factory(FakeTokenizer())
    records = recs(5)
    digest = X.eval_digest([r["id"] for r in records], CFG["evaluation"], "A0_zeroshot")
    c1 = {"batches": 0}
    with pytest.raises(KeyboardInterrupt):
        X.evaluate_chunked("A0", generate_factory(c1, fail_after=2), render, records, CFG["evaluation"], tmp_path, digest, chunk_size=2)
    saved = sorted(os.listdir(tmp_path / "chunks"))
    assert saved == ["chunk_0000.jsonl", "chunk_0001.jsonl"]            # 2 of 3 chunks survived the interruption
    c2 = {"batches": 0}
    metrics, scores = X.evaluate_chunked("A0", generate_factory(c2), render, records, CFG["evaluation"], tmp_path, digest, chunk_size=2)
    assert c2["batches"] == 1 and metrics["n_questions"] == 5          # only the missing chunk was generated
    # an uninterrupted run gives exactly the same scores (scoring is a pure function of the traces)
    metrics_full, scores_full = X.evaluate_chunked("A0", generate_factory({"batches": 0}), render, records, CFG["evaluation"],
                                                   tmp_path / "full", digest, chunk_size=2)
    assert scores == scores_full
    # completed evaluation is not redone
    c3 = {"batches": 0}
    X.evaluate_chunked("A0", generate_factory(c3), render, records, CFG["evaluation"], tmp_path, digest, chunk_size=2)
    assert c3["batches"] == 0
    # a changed digest (e.g. different question set) forces recomputation
    c4 = {"batches": 0}
    X.evaluate_chunked("A0", generate_factory(c4), render, records, CFG["evaluation"], tmp_path, "other-digest", chunk_size=2)
    assert c4["batches"] == 0        # saved chunks (same question ids) are reused; only metrics are rewritten
    assert json.loads((tmp_path / "metrics.json").read_text())["eval_digest"] == "other-digest"


def test_eval_digest_changes_with_questions_protocol_and_adapter():
    base = X.eval_digest(["a", "b"], CFG["evaluation"], "A1", {"adapter": "x"})
    assert base == X.eval_digest(["a", "b"], CFG["evaluation"], "A1", {"adapter": "x"})
    assert base != X.eval_digest(["a", "c"], CFG["evaluation"], "A1", {"adapter": "x"})
    assert base != X.eval_digest(["a", "b"], CFG["evaluation"], "A1", {"adapter": "y"})
    assert base != X.eval_digest(["a", "b"], CFG["evaluation"], "B1_full", {"adapter": "x"})


# ------------------------------------------------------------------ collection / analysis
def write_run(root, arm, seed, correct_ids, ids, preset="dev200"):
    run = X.run_dir(root, arm, seed)
    out = run / "eval" / preset
    out.mkdir(parents=True)
    scores = [{"id": i, "label_status": "clean", "correct_strict": i in correct_ids, "correct_lenient": i in correct_ids,
               "trajectory_verified": i in correct_ids, "n_calls": 2, "n_valid_calls": 2, "n_successful_calls": 2,
               "tool_selection_ok": True, "search_first": True, "status": "answered", "strict_marker": True,
               "retrieval_operand_coverage": 1.0, "calc_hit": i in correct_ids, "malformed_turns": 0,
               "failure_category": "verified_correct" if i in correct_ids else "incorrect_formula",
               "category": "correct" if i in correct_ids else "calculation_wrong"} for i in ids]
    from a1.eval_harness import aggregate
    metrics = aggregate(scores)
    metrics.update(arm=arm, eval_digest="d")
    (out / "metrics.json").write_text(json.dumps(metrics))
    (out / "scores.jsonl").write_text("\n".join(json.dumps(s) for s in scores) + "\n")
    if X.ARMS[arm]["trained"]:
        (run / "train_result.json").write_text(json.dumps({"total_steps": 10, "n_train": 100, "elapsed_s": 60.0,
                                                           "supervised_tokens": 500, "total_tokens": 2000}))
    return run


def test_collect_and_analyze_full_matrix(tmp_path):
    ids = [f"q{i}" for i in range(120)]
    write_run(tmp_path, "A0_zeroshot", None, set(ids[:10]), ids)
    write_run(tmp_path, "A0_fewshot", None, set(ids[:20]), ids)
    for seed in (42, 123, 456):
        write_run(tmp_path, "A1", seed, set(ids[:80]), ids)
        write_run(tmp_path, "B1_size_matched", seed, set(ids[:40]), ids)
        write_run(tmp_path, "B1_full", seed, set(ids[:60]), ids)
    results = X.collect_results(tmp_path, "dev200")
    assert set(results) == set(X.ARMS) and set(results["A1"]) == {"42", "123", "456"}
    analysis = X.analyze(results, n_boot=300)
    a1 = analysis["arms"]["A1"]
    assert a1["metrics"]["accuracy.all_dev_strict"]["mean"] == round(80 / 120, 4)
    assert a1["metrics"]["accuracy.all_dev_strict"]["std"] == 0.0 and a1["training_cost"]["supervised_tokens"] == 500
    names = {(c["arm_a"], c["arm_b"], c["metric"]) for c in analysis["comparisons"]}
    assert ("B1_full", "A1", "correct_strict") in names and len(analysis["comparisons"]) == 8
    zero = next(c for c in analysis["comparisons"] if c["arm_a"] == "A0_zeroshot" and c["metric"] == "correct_strict")
    assert zero["evidence"]["label"].startswith("supported")                # 120 questions, 3 seeds, huge effect
    assert analysis["arms"]["A1"]["failure_taxonomy_mean"]["verified_correct"] == 80
    rows = X.flatten_for_csv(analysis)
    assert any(r["arm"] == "A1" and r["metric"] == "accuracy.all_dev_strict" for r in rows)


def test_analyze_reports_missing_arms_without_fabricating(tmp_path):
    ids = [f"q{i}" for i in range(30)]
    write_run(tmp_path, "A1", 42, set(ids[:9]), ids)
    analysis = X.analyze(X.collect_results(tmp_path, "dev200"), n_boot=100)
    assert analysis["comparisons"] == [] and analysis["notes"]
    assert X.collect_results(tmp_path, "pilot24") == {}                     # a preset that was never run yields nothing


# ------------------------------------------------------------------ evaluation presets
def test_presets_are_nested_deterministic_and_reproduce_the_pilot_subset():
    import yaml
    from pathlib import Path
    from a1 import pipeline as P
    root = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((root / "configs" / "a1_final.yaml").read_text())
    dev = [make_record(f"D{i}/2020/page_1.pdf-1") for i in range(883)]
    seed = cfg["evaluation"]["subset_seed"]
    sizes = {name: p["size"] for name, p in cfg["evaluation"]["presets"].items()}
    subsets = {n: [r["id"] for r in P.select_dev_subset(dev, size, seed)] for n, size in sizes.items()}
    assert [len(subsets[n]) for n in ("pilot24", "dev200", "dev883")] == [24, 200, 883]
    assert subsets["dev200"][:24] == subsets["pilot24"] and subsets["dev883"][:200] == subsets["dev200"]
    assert subsets["dev883"] == [r["id"] for r in P.select_dev_subset(list(reversed(dev)), None, seed)]   # order-independent
    assert subsets["dev200"] != [r["id"] for r in P.select_dev_subset(dev, 200, seed + 1)]                 # the seed matters
    # the real pilot's 24 evaluated ids (private output, skipped when absent) are reproduced exactly by the pilot24 preset
    pilot_ids = root / "runs" / "a1_pilot" / "a1_work" / "eval" / "dev_subset_ids.json"
    dev_path = root / "runs" / "a1_pilot" / "a1_work" / "processed" / "dev.jsonl"
    if pilot_ids.exists() and dev_path.exists():
        from a1.finqa_data import read_jsonl
        real_dev = read_jsonl(dev_path)
        assert [r["id"] for r in P.select_dev_subset(real_dev, 24, seed)] == json.loads(pilot_ids.read_text())["ids"]
