import copy
import json

import pytest

from a1 import b2_data as D
from a1 import b2_flow as B
from a1 import b2_select as S
from a1 import experiments as X
from a1.eval_harness import render_prompt_factory
from a1.finqa_data import read_jsonl
from tests.pipeline.b2_helpers import SEEDS, b2_cfg_small, build_a1_output, fake_train, make_fakes, tree_snapshot
from tests.pipeline.test_experiments import write_run


@pytest.fixture(autouse=True)
def _b2_arm():
    B.register_b2_arm()          # the registry is restored after every test by tests/pipeline/conftest.py


@pytest.fixture(scope="module")
def a1out(tmp_path_factory):
    return build_a1_output(tmp_path_factory.mktemp("b2flow"))


# ------------------------------------------------------------------ SmartAD score and selection
def test_macro_average_over_turns_not_over_tokens():
    # one long easy turn and one short hard turn: macro-average weighs the TURNS equally
    nlls, turns = [1.0, 1.0, 1.0, 9.0], [0, 0, 0, 1]
    score, per_turn = S.macro_turn_nll(nlls, turns)
    assert per_turn == [1.0, 9.0] and score == 5.0 and sum(nlls) / 4 == 3.0       # token mean would be 3.0
    assert S.macro_turn_nll([5.0, 7.0], [-1, 0])[0] == 7.0                          # unsupervised tokens (-1) are ignored
    with pytest.raises(ValueError):
        S.macro_turn_nll([1.0], [-1])


def pool_for(a1out, extra_k=2):
    """Candidates per question: k=0 = A1's trajectory, k>=1 = copies with a changed reason text (still verified)."""
    pool = {}
    for item in a1out["accepted"]:
        cands = [{"finqa_id": item["id"], "k": 0, "source": "a1_reused", "messages": item["messages"]}]
        for k in range(1, extra_k + 1):
            messages = copy.deepcopy(item["messages"])
            messages[0]["content"] = f"Variant {k}: looking up the revenue figures."
            cands.append({"finqa_id": item["id"], "k": k, "source": "b2_new", "messages": messages})
        pool[item["id"]] = cands
    return pool


def test_scoring_is_resumable_and_selection_is_argmin_with_a1_winning_ties(a1out, tmp_path):
    pool = pool_for(a1out)
    calls = []

    def score_fn(messages, tools):
        calls.append(1)
        text = json.dumps(messages)
        # variant 2 is always best; variants 0/1 tie
        nll = 1.0 if "Variant 2" in text else 2.0
        return {"too_long": False, "nll": nll, "turn_nlls": [nll], "n_tokens": 10, "n_turns": 1}
    path = str(tmp_path / "nll.jsonl")
    rows = S.score_candidates(pool, a1out["train_by_id"], score_fn, path, log=lambda *_: None)
    n = sum(len(c) for c in pool.values())
    assert len(rows) == n == len(calls)
    S.score_candidates(pool, a1out["train_by_id"], score_fn, path, log=lambda *_: None)
    assert len(calls) == n                                                       # nothing re-scored on resume
    with open(path, "a") as handle:
        handle.write('{"finqa_id": "torn", "k"')                                  # a torn last line from a killed run
    assert len(S.read_scores(path)) == n
    selection, chosen = S.select_lowest_nll(pool, S.read_scores(path))
    assert all(s["selected_k"] == 2 and not s["a1_selected"] for s in selection) and len(chosen) == len(pool)
    # tie between k=0 and k=1 (variant 2 removed): the smaller k (A1's own trajectory) wins
    tied = [dict(r, nll=2.0) for r in S.read_scores(path)]
    selection, _ = S.select_lowest_nll(pool, tied)
    assert all(s["selected_k"] == 0 and s["a1_selected"] for s in selection)
    summary = S.selection_summary(S.select_lowest_nll(pool, S.read_scores(path))[0])
    assert summary["selected"] == len(pool) and summary["questions_where_a1_trajectory_was_replaced"] == len(pool)
    assert summary["mean_nll_gain_vs_a1"] == 1.0 and summary["selected_k_distribution"] == {2: len(pool)}


def test_too_long_candidates_cannot_be_selected_and_unscorable_questions_are_reported():
    pool = {"q1": [{"finqa_id": "q1", "k": 0, "source": "a1_reused", "messages": []}, {"finqa_id": "q1", "k": 1, "source": "b2_new", "messages": []}],
            "q2": [{"finqa_id": "q2", "k": 0, "source": "a1_reused", "messages": []}]}
    rows = [{"finqa_id": "q1", "k": 0, "nll": 3.0}, {"finqa_id": "q1", "k": 1, "nll": None, "too_long": True},
            {"finqa_id": "q2", "k": 0, "nll": None, "too_long": True}]
    selection, chosen = S.select_lowest_nll(pool, rows)
    assert chosen.keys() == {"q1"} and chosen["q1"]["k"] == 0
    assert [s["status"] for s in selection] == ["selected", "dropped_no_scorable_candidate"]
    assert S.selection_summary(selection)["dropped_no_scorable_candidate"] == 1


# ------------------------------------------------------------------ dataset assembly
def assembled(a1out, tmp_path, pick_new=True):
    a1_train, a1_val = (read_jsonl(a1out["paths"]["data"] / f"{n}.jsonl") for n in ("a1_train", "a1_val"))
    pool = pool_for(a1out)
    rows = [{"finqa_id": q, "k": c["k"], "source": c["source"], "nll": 2.0 - (c["k"] == 1 and pick_new) * 1.0, "too_long": False}
            for q, cs in pool.items() for c in cs]
    selection, selected = S.select_lowest_nll(pool, rows)
    b2_train, b2_val, report = D.assemble_b2_examples(a1_train, a1_val, selected, a1out["train_by_id"], selection, "m", 3)
    return a1_train, a1_val, b2_train, b2_val, report, selection


def test_b2_data_replaces_only_tool_examples_in_place(a1out, tmp_path):
    a1_train, a1_val, b2_train, b2_val, report, _ = assembled(a1out, tmp_path)
    dev_ids = {r["id"] for r in read_jsonl(a1out["paths"]["processed"] / "dev.jsonl")}
    check = D.check_b2_examples(b2_train, b2_val, a1_train, a1_val, dev_ids, a1out["pool"])
    assert check["ok"], check["problems"]
    assert check["non_tool_examples_identical_to_a1"] and check["tool_questions_a1"] == check["tool_questions_b2"] == 8
    assert [e["layer"] for e in b2_train] == [e["layer"] for e in a1_train]                     # same order, same layers
    assert [e["layer"] for e in b2_val] == [e["layer"] for e in a1_val]
    for old, new in zip(a1_train + a1_val, b2_train + b2_val):
        if old["layer"] == "tool_trajectory":
            assert new["arm"] == "B2" and new["finqa_id"] == old["finqa_id"] and new["id"] == "b2-tool-" + old["finqa_id"]
            assert new["verification"]["selection"]["k"] == 1 and "Variant 1" in json.dumps(new["messages"])
            assert new["tools"] == old["tools"] and new["messages"][0] == old["messages"][0]       # same protocol and system prompt
        else:
            assert new == old
    assert report["replaced"] == 8 and report["replaced_by_new_sample"] == 8 and report["kept_a1_candidate"] == 0


def test_b2_check_catches_a_moved_question_dev_leakage_and_changed_language_examples(a1out, tmp_path):
    a1_train, a1_val, b2_train, b2_val, _, _ = assembled(a1out, tmp_path)
    dev_ids = {r["id"] for r in read_jsonl(a1out["paths"]["processed"] / "dev.jsonl")}
    # a tool example moved from train to val
    moved = next(e for e in b2_train if e["layer"] == "tool_trajectory")
    bad = D.check_b2_examples([e for e in b2_train if e is not moved], b2_val + [moved], a1_train, a1_val, dev_ids, a1out["pool"])
    assert not bad["ok"] and any("moved between train and validation" in p for p in bad["problems"])
    # a language example changed
    tampered = copy.deepcopy(b2_train)
    lang = next(e for e in tampered if e["layer"] == "language_core")
    lang["messages"][-1]["content"] += " x"
    assert not D.check_b2_examples(tampered, b2_val, a1_train, a1_val, dev_ids, a1out["pool"])["ok"]
    # a pool violation
    assert not D.check_b2_examples(b2_train, b2_val, a1_train, a1_val, dev_ids, [])["ok"]


def test_write_b2_data_records_checksums(a1out, tmp_path):
    _, _, b2_train, b2_val, _, _ = assembled(a1out, tmp_path)
    manifest = D.write_b2_data(str(tmp_path / "data"), b2_train, b2_val, {"x": 1})
    from domain.finqa.data.prepare_dataset import sha256_file
    assert all(sha256_file(v["path"]) == v["sha256"] for v in manifest["files"].values())
    assert (tmp_path / "data" / "SHA256SUMS").read_text().count("\n") == 2


# ------------------------------------------------------------------ runners
def test_run_train_b2_isolation_resume_conflict_and_parity_with_a1(a1out, tmp_path):
    cfg = b2_cfg_small(a1out["b2cfg"])
    a1_train, a1_val, b2_train, b2_val, _, _ = assembled(a1out, tmp_path)
    D.write_b2_data(str(tmp_path / "data"), b2_train, b2_val, {})
    runs, calls = tmp_path / "b2runs", []

    def counting_train(*args, **kwargs):
        calls.append(args[0]["seed"])
        return fake_train(*args, **kwargs)
    B.mirror_a1_records(a1out["root"], runs, SEEDS)
    for seed in SEEDS:
        assert B.run_train_b2(cfg, seed, runs, tmp_path / "data", train_fn=counting_train, log=lambda *_: None)["status"] == "completed"
    assert calls == SEEDS
    assert not list(runs.rglob("checkpoints"))
    B.run_train_b2(cfg, 42, runs, tmp_path / "data", train_fn=lambda *a, **k: pytest.fail("retrained"), log=lambda *_: None)      # resume = no-op
    # changed loss weights must NOT overwrite the finished run
    changed = copy.deepcopy(cfg)
    changed["b2"]["segment_weights"]["final"] = 3.0
    with pytest.raises(X.RunConflict):
        B.run_train_b2(changed, 42, runs, tmp_path / "data", train_fn=counting_train, log=lambda *_: None)
    assert X.audit_parity(runs) == {"ok": True, "problems": [], "runs": 6}                  # 3 mirrored A1 + 3 B2: identical recipe
    recorded = json.loads((X.run_dir(runs, "B2", 42) / "config.json").read_text())["config"]
    assert recorded["b2"]["loss"]["weights"] == {"reason": 1.0, "action": 1.5, "final": 2.0} and recorded["b2"]["k"] == 3


def test_a1_and_b2_are_evaluated_by_identical_code_and_the_a1_input_is_untouched(a1out, tmp_path):
    cfg = b2_cfg_small(a1out["b2cfg"])
    _, _, b2_train, b2_val, _, _ = assembled(a1out, tmp_path)
    D.write_b2_data(str(tmp_path / "data"), b2_train, b2_val, {})
    runs = tmp_path / "b2runs"
    for seed in SEEDS:
        B.run_train_b2(cfg, seed, runs, tmp_path / "data", train_fn=fake_train, log=lambda *_: None)
    load, gen = make_fakes(["b2runs", "/A1/"])
    dev = a1out["dev_records"]
    before = tree_snapshot(a1out["input_dir"])
    loads = []

    def counting_load(name, adapter, token):
        loads.append(adapter)
        return load(name, adapter, token)
    for seed in SEEDS:
        a1_adapter = a1out["root"] / "runs" / "A1" / f"seed_{seed}" / "adapter_final"
        b2_adapter = X.run_dir(runs, "B2", seed) / "adapter_final"
        m_a1, s_a1 = B.run_eval_adapter(cfg, "A1", seed, runs, "dev883", dev, a1_adapter, counting_load, gen, render_prompt_factory, log=lambda *_: None)
        m_b2, s_b2 = B.run_eval_adapter(cfg, "B2", seed, runs, "dev883", dev, b2_adapter, counting_load, gen, render_prompt_factory, log=lambda *_: None)
        assert [s["id"] for s in s_a1] == [s["id"] for s in s_b2] == [r["id"] for r in dev]
        assert m_a1["eval_digest"] != m_b2["eval_digest"] and m_a1["n_questions"] == m_b2["n_questions"]
    assert tree_snapshot(a1out["input_dir"]) == before                                   # the attached A1 output was only READ
    assert (X.run_dir(runs, "A1", 42) / "eval" / "dev883" / "metrics.json").exists()        # A1's re-evaluation lives in the B2 output
    n = len(loads)
    B.run_eval_adapter(cfg, "A1", 42, runs, "dev883", dev, a1out["root"] / "runs" / "A1" / "seed_42" / "adapter_final", counting_load, gen, render_prompt_factory, log=lambda *_: None)
    assert len(loads) == n                                                                # finished evaluation is not repeated
    with pytest.raises(FileNotFoundError):
        B.run_eval_adapter(cfg, "A1", 42, runs, "dev883", dev, tmp_path / "missing", counting_load, gen, render_prompt_factory)


def test_mirror_and_restore_never_overwrite(a1out, tmp_path):
    runs = tmp_path / "runs"
    copied = B.mirror_a1_records(a1out["root"], runs, SEEDS)
    assert len(copied) >= 3 * 3 and (X.run_dir(runs, "A1", 42) / "config.json").exists()
    marker = X.run_dir(runs, "A1", 42) / "config.json"
    marker.write_text("LOCAL EDIT")
    assert B.mirror_a1_records(a1out["root"], runs, SEEDS) == []
    assert marker.read_text() == "LOCAL EDIT"
    prior = tmp_path / "prior" / "b2_smartad"
    (prior / "work" / "candidates").mkdir(parents=True)
    (prior / "work" / "candidates" / "attempts.jsonl").write_text("A\n")
    out = tmp_path / "out"
    (out / "work" / "candidates").mkdir(parents=True)
    (out / "work" / "candidates" / "attempts.jsonl").write_text("CURRENT\n")
    (prior / "runs").mkdir()
    (prior / "runs" / "f.txt").write_text("x")
    restored = B.restore_prior_b2([str(prior)], str(out))
    assert restored == [str(out / "runs" / "f.txt")] and (out / "work" / "candidates" / "attempts.jsonl").read_text() == "CURRENT\n"


# ------------------------------------------------------------------ analysis
def test_family_correction_spans_every_comparison_and_metric(tmp_path):
    ids = [f"q{i}" for i in range(150)]
    for seed in SEEDS:
        write_run(tmp_path, "A1", seed, set(ids[:60]), ids, preset="dev883")
        write_run(tmp_path, "B2", seed, set(ids[:60]) | set(ids[60:75]), ids, preset="dev883")
    results = B.collect_runs(tmp_path, "dev883")
    analysis = B.analyze_family(results, (B.PRIMARY_COMPARISON,), n_boot=300)
    assert len(analysis["comparisons"]) == 2 and "6 per-seed tests" in analysis["family_correction"]
    primary = next(c for c in analysis["comparisons"] if c["metric"] == "correct_strict")
    assert primary["seed_averaged_difference_b_minus_a"]["mean_diff"] == 0.1 and primary["evidence"]["label"].startswith("supported")
    # independent Holm recomputation over ALL 6 per-seed tests (2 metrics x 3 seeds), not per metric
    flat = [r for c in analysis["comparisons"] for r in c["per_seed"]]
    order = sorted(range(len(flat)), key=lambda i: flat[i]["p_sign"])
    running, expected = 0.0, {}
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(flat) - rank) * flat[i]["p_sign"]))
        expected[i] = round(running, 6)
    assert all(abs(expected[i] - flat[i]["p_holm_family"]) < 1e-9 for i in range(len(flat)))
    assert len(flat) == 6


def test_restricting_results_recomputes_metrics_on_the_subset(tmp_path):
    ids = [f"q{i}" for i in range(20)]
    write_run(tmp_path, "B2", 42, set(ids[:10]), ids, preset="dev883")
    results = B.collect_runs(tmp_path, "dev883")
    subset = B.restrict_results(results, ids[:5])
    assert subset["B2"]["42"]["metrics"]["n_questions"] == 5 and subset["B2"]["42"]["metrics"]["accuracy"]["all_dev_strict"]["accuracy"] == 1.0
    assert results["B2"]["42"]["metrics"]["n_questions"] == 20                          # the original is not mutated
    assert B.restrict_results(results, ["nope"]) == {}


def test_score_agreement():
    a = [{"id": "1", "correct_strict": True}, {"id": "2", "correct_strict": False}, {"id": "3", "correct_strict": True}]
    b = [{"id": "1", "correct_strict": True}, {"id": "2", "correct_strict": True}, {"id": "4", "correct_strict": False}]
    r = B.score_agreement(a, b)
    assert r == {"n_common": 2, "agreement": 0.5, "only_first_correct": 0, "only_second_correct": 1}


def test_b2_arm_is_registered_with_the_experiment_registry():
    assert X.ARMS["B2"]["trained"] and X.run_dir("/x", "B2", 42).name == "seed_42"


def test_dropped_questions_are_named_with_the_number_of_too_long_candidates():
    """The Kaggle run reported 299 of 300 selected without recording why; the summary now carries the reason."""
    pool = {"q1": [{"finqa_id": "q1", "k": k, "messages": []} for k in range(2)], "q2": [{"finqa_id": "q2", "k": k, "messages": []} for k in range(3)]}
    rows = [{"finqa_id": "q1", "k": 0, "nll": 1.0}, {"finqa_id": "q1", "k": 1, "nll": None, "too_long": True}]
    rows += [{"finqa_id": "q2", "k": k, "nll": None, "too_long": True} for k in range(3)]
    summary = S.selection_summary(S.select_lowest_nll(pool, rows)[0])
    assert summary["dropped_questions"] == [{"finqa_id": "q2", "n_candidates": 3, "n_too_long": 3}]
    assert summary["candidates_not_scored"] == summary["candidates_too_long"] == 4 and summary["selected"] == 1
