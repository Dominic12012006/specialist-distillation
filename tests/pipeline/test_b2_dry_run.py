"""CPU dry run of the complete B2 notebook orchestration on a synthetic A1 output (fakes for GPU and teacher)."""
import json

import pytest

from a1 import b2_candidates as C
from a1 import b2_data as D
from a1 import b2_flow as B
from a1 import b2_select as S
from a1 import experiments as X
from a1 import pipeline as P
from a1.eval_harness import render_prompt_factory
from a1.finqa_data import read_jsonl
from tests.pipeline.b2_helpers import SEEDS, b2_cfg_small, build_a1_output, fake_train, make_fakes, teacher_script, tree_snapshot


def sampler_chat(counter):
    def chat_fn(request):
        counter["live"] += 1
        n_tools = sum(m["role"] == "tool" for m in request["messages"])
        if n_tools < 2:
            return teacher_script(request)
        # attempts with an odd seed give a wrong final answer (rejected by the verifier); even seeds are correct
        wrong = request.get("seed", 0) % 2 == 1
        return {"content": f"Grew by a fifth (attempt {request.get('seed')}).\nFINAL ANSWER: {'35%' if wrong else '20%'}", "tool_calls": []}
    return chat_fn


def test_complete_b2_orchestration_with_resume(tmp_path):
    a1out = build_a1_output(tmp_path)
    cfg = b2_cfg_small(a1out["b2cfg"], k=4, workers=4)
    K, root, runs_a1 = cfg["b2"]["k"], a1out["root"], a1out["runs"]
    out, work, b2_runs = tmp_path / "b2_smartad", tmp_path / "b2_smartad" / "work", tmp_path / "b2_smartad" / "runs"
    work.mkdir(parents=True)
    before_input = tree_snapshot(a1out["input_dir"])

    # ---- 1. validate the attached A1 output (read-only) ----
    found = D.locate_a1_output(search_roots=(str(a1out["input_dir"]),))
    validation = D.validate_a1_output(found, cfg, SEEDS, require_adapters=True)
    assert validation["ok"], validation["failed"]
    train_by_id = {r["id"]: r for r in read_jsonl(f"{found}/work/processed/train.jsonl")}
    dev_all = read_jsonl(f"{found}/work/processed/dev.jsonl")
    dev_ids = {r["id"] for r in dev_all}
    pool_ids = json.load(open(f"{found}/work/audit/train_pool_ids.json"))
    a1_train, a1_val = read_jsonl(f"{found}/work/data/a1_train.jsonl"), read_jsonl(f"{found}/work/data/a1_val.jsonl")
    a1_traj = {a["id"]: a for a in read_jsonl(f"{found}/work/teacher/accepted.jsonl")}
    qids = sorted(a1_traj)
    assert len(qids) == 8

    # ---- 2. candidate sampling: K-1 = 3 new attempts per question, concurrent, resumable ----
    counter = {"live": 0}
    attempts = str(work / "candidates" / "attempts.jsonl")
    (work / "candidates").mkdir()
    chat = C.ThreadSafeCachedChat(sampler_chat(counter), str(work / "teacher" / "cache" / "teacher_requests.jsonl"), max_requests=cfg["b2"]["max_requests"])
    summary = C.sample_candidates(train_by_id, qids, range(1, K), chat, "m", cfg["b2"]["candidate_request_params"], cfg["b2"]["sample_seed_base"],
                                  attempts, workers=cfg["b2"]["workers"])
    assert summary["tasks_total"] == 8 * 3 and summary["verified"] + summary["rejected"] == 24 and summary["verified"] > 0 and summary["rejected"] > 0
    pool, completeness = C.candidate_pool(a1_traj, C.read_attempts(attempts), qids, K)
    assert completeness["complete"]
    assert all(c[0]["k"] == 0 and c[0]["source"] == "a1_reused" and len(c) >= 1 for c in pool.values())
    assert any(len(c) > 1 for c in pool.values())
    # resume: nothing is sampled twice
    live_before = counter["live"]
    again = C.sample_candidates(train_by_id, qids, range(1, K), chat, "m", cfg["b2"]["candidate_request_params"], cfg["b2"]["sample_seed_base"], attempts)
    assert again["tasks_total"] == 0 and counter["live"] == live_before

    # ---- 3. NLL scoring and selection (fake scorer: attempt-dependent score, deterministic) ----
    def fake_score(messages, tools):
        text = json.dumps(messages)
        nll = 3.0 - 0.1 * (len(text) % 7) + (0.5 if "attempt" not in text else 0.0)
        return {"too_long": False, "nll": nll, "turn_nlls": [nll], "n_tokens": 10, "n_turns": 3}
    rows = S.score_candidates(pool, train_by_id, fake_score, str(work / "selection" / "nll_scores.jsonl"), log=lambda *_: None)
    assert len(rows) == sum(len(c) for c in pool.values())
    selection, selected = S.select_lowest_nll(pool, rows)
    sel_summary = S.selection_summary(selection)
    assert sel_summary["selected"] == 8 and len(selected) == 8

    # ---- 4. assemble B2 data and check it ----
    b2_train, b2_val, build_report = D.assemble_b2_examples(a1_train, a1_val, selected, train_by_id, selection, "m", K)
    check = D.check_b2_examples(b2_train, b2_val, a1_train, a1_val, dev_ids, pool_ids)
    assert check["ok"] and check["non_tool_examples_identical_to_a1"]
    manifest = D.write_b2_data(str(work / "data"), b2_train, b2_val, {"checks": check})

    # ---- 5. train 3 seeds (fake trainer), parity audit with A1 ----
    quiet = lambda *_: None  # noqa: E731
    B.mirror_a1_records(root, b2_runs, SEEDS)
    for seed in SEEDS:
        assert B.run_train_b2(cfg, seed, b2_runs, work / "data", train_fn=fake_train, log=quiet)["status"] == "completed"
    assert X.audit_parity(b2_runs)["ok"]

    # ---- 6. evaluate B2 and A1 (A1 from its ORIGINAL adapters in the input) on the same questions ----
    load, gen = make_fakes(["b2_smartad/runs/B2", "/A1/"])
    dev_records = P.select_dev_subset(dev_all, None, cfg["evaluation"]["subset_seed"])
    for seed in SEEDS:
        B.run_eval_adapter(cfg, "A1", seed, b2_runs, "dev883", dev_records, root / "runs" / "A1" / f"seed_{seed}" / "adapter_final", load, gen, render_prompt_factory, log=quiet)
        B.run_eval_adapter(cfg, "B2", seed, b2_runs, "dev883", dev_records, X.run_dir(b2_runs, "B2", seed) / "adapter_final", load, gen, render_prompt_factory, log=quiet)

    # ---- 7. analysis (primary dev883 + secondary dev200 against the A1 output's original scores) and report ----
    results = B.collect_runs(b2_runs, "dev883")
    assert set(results) == {"A1", "B2"} and all(len(v) == 3 for v in results.values())
    analysis = B.analyze_family(results, (B.PRIMARY_COMPARISON,), n_boot=200)
    assert len(analysis["comparisons"]) == 2 and all(c["evidence"]["label"].startswith("not supported") for c in analysis["comparisons"])      # 6 questions
    a1_results200 = X.collect_results(str(runs_a1), "dev200")
    dev200_ids = json.load(open(f"{found}/work/eval/question_ids_dev200.json"))
    results200 = dict(a1_results200)
    results200["B2"] = B.restrict_results({"B2": results["B2"]}, dev200_ids)["B2"]
    analysis200 = B.analyze_family(results200, B.DEV200_COMPARISONS, n_boot=200)
    assert {"A1", "B2", "A0_zeroshot"} <= set(analysis200["arms"]) and analysis200["notes"]          # A0 few-shot / B1 absent: reported, not invented
    agreement = {s: B.score_agreement(a1_results200["A1"][s]["scores"], results["A1"][s]["scores"]) for s in results["A1"]}
    assert all(v["agreement"] == 1.0 for v in agreement.values())          # same adapters + same harness => same scores
    text = B.render_b2_report(analysis, analysis200, {"preset": "dev883", "seeds_requested": SEEDS, "k": K, "a1_temperature": 0.6,
                                                      "selection": sel_summary, "consistency": {"agreement": agreement}})
    assert "B2 design implemented" in text and "Evidence: not supported" in text and "outperforms" not in text.lower()
    assert "Secondary" in text and "unopened" in text

    # ---- 8. safety properties of the whole run ----
    assert tree_snapshot(a1out["input_dir"]) == before_input                               # the A1 output was only read
    assert not list(out.rglob("*sealed*")) and not (out / "SEALED_ACCESS_LOG.jsonl").exists()
    assert not list(b2_runs.rglob("checkpoints"))
    adapters = {p.read_bytes() for p in b2_runs.rglob("adapter_model.safetensors")}
    assert len(adapters) == 3                                                               # B2's 3 adapters are distinct, isolated per seed (A1's stay in the input)

    # ---- 9. a second pass over everything is a no-op (restart safety) ----
    for seed in SEEDS:
        B.run_train_b2(cfg, seed, b2_runs, work / "data", train_fn=lambda *a, **k: pytest.fail("retrained"), log=quiet)
        B.run_eval_adapter(cfg, "B2", seed, b2_runs, "dev883", dev_records, X.run_dir(b2_runs, "B2", seed) / "adapter_final",
                           lambda *a: pytest.fail("model reloaded"), gen, render_prompt_factory, log=quiet)
    assert S.score_candidates(pool, train_by_id, lambda *a: pytest.fail("rescored"), str(work / "selection" / "nll_scores.jsonl"), log=quiet)
    assert manifest["files"]["b2_train"]["records"] == len(b2_train)
