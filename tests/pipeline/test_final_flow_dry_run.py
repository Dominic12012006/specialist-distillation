"""CPU dry run of the complete final-notebook orchestration (synthetic data, injected fake model/trainer).

It executes the same function calls, in the same order, that notebooks/A1_FINAL_COMPLETE.ipynb makes: stages ->
assembly -> every (arm, seed) -> A0 baselines -> evaluation -> collection -> statistics -> report -> freeze ->
guarded sealed evaluation. No GPU, no network, no API: GPU work and the teacher are replaced by fakes.
"""
import json
import os
from pathlib import Path

import pytest
import yaml

from a1 import experiments as X
from a1 import pipeline as P
from a1 import runner as R
from a1.eval_harness import render_prompt_factory
from a1.fewshot import fewshot_prefix, select_fewshot
from a1.finqa_data import read_jsonl
from a1.report import render_final_report
from a1.teacher import CachedChat
from domain.finqa.data.prepare_dataset import write_jsonl
from tests.pipeline.helpers import FakeTokenizer, make_record

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 123, 456]


def rec(split, i, tag=None):
    table = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["cost of sales", "$ 50", "$ 40"], ["uid", f"{split}{i}", "1"]]
    return make_record(f"{split.upper()}{i}/2020/page_1.pdf-1", table=table, split=split,
                       pre=[f"unique pre text for {split} {i} ."], question="what is the percentage change in revenue from 2019 to 2020?")


def chat_fn(request):
    n_tools = sum(m["role"] == "tool" for m in request["messages"])
    if n_tools == 0:
        return {"content": "Search.", "tool_calls": [{"name": "search_report", "arguments": json.dumps({"query": "revenue 2020 2019"})}]}
    if n_tools == 1:
        return {"content": "Compute.", "tool_calls": [{"name": "calculate", "arguments": json.dumps({"expression": "(120 - 100) / 100 * 100"})}]}
    return {"content": "Revenue grew 20%.\nFINAL ANSWER: 20%", "tool_calls": []}


def fake_train(cfg, train_ex, val_ex, out_dir, digest, hf_token=None, log=print):
    os.makedirs(f"{out_dir}/adapter_final")
    open(f"{out_dir}/adapter_final/adapter_model.safetensors", "wb").write(f"{out_dir}|{digest}".encode())
    os.makedirs(f"{out_dir}/checkpoints/step_1")
    open(f"{out_dir}/train_log.jsonl", "w").write(json.dumps({"step": 1, "train_loss": 1.0, "elapsed_s": 5.0}) + "\n")
    return {"status": "completed", "total_steps": 3, "n_train": len(train_ex), "n_val": len(val_ex), "final_val_loss": 0.9,
            "supervised_tokens": 100, "total_tokens": 400, "elapsed_s": 5.0, "dropped": []}


def make_fakes(accuracy_by_arm):
    """Fake model whose answers depend on which adapter is loaded (so arms differ)."""
    def load(name, adapter, token):
        return {"adapter": adapter}, FakeTokenizer()

    def gen_factory(model, tok, max_new, batch):
        adapter = model["adapter"] or "BASE"
        good = any(key in adapter for key in accuracy_by_arm["good"])

        def generate(prompts):
            return ["FINAL ANSWER: 20%" if good else "FINAL ANSWER: 99%"] * len(prompts)
        return generate
    return load, gen_factory


@pytest.fixture()
def flow(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
    cfg["teacher"].update(max_questions=8, min_interval_s=0, stop_after_verified=None)
    cfg["data"]["language_core"]["subsets"] = {"smol-rewrite": 2}
    cfg["evaluation"].update(chunk_size=3)
    paths = P.make_paths(tmp_path / "work")
    train = [rec("train", i) for i in range(10)]
    dev = [rec("dev", i) for i in range(6)]
    test = [rec("test", i) for i in range(4)]
    write_jsonl(paths["processed"] / "train.jsonl", train)
    write_jsonl(paths["processed"] / "dev.jsonl", dev)
    write_jsonl(paths["sealed_test"], test)
    return cfg, paths, tmp_path / "runs"


def test_complete_final_orchestration_on_cpu(flow):
    cfg, paths, runs = flow
    seed = cfg["experiment"]["seed"]

    # ---- sections 4 / 6 / 7: audits, teacher (scripted), B1, assembly ----
    audit = P.finqa_audit_stage(paths, seed, retrieval_sample=5)
    guards = P.load_guards(paths)
    train_by_id = {r["id"]: r for r in read_jsonl(paths["processed"] / "train.jsonl")}
    pool = json.loads((paths["audit"] / "train_pool_ids.json").read_text())
    assert len(pool) == 10 and audit["train_pool_size"] == 10

    chat = CachedChat(chat_fn, str(paths["teacher"] / "cache" / "teacher_requests.jsonl"), max_requests=200)
    accepted, tsum = P.teacher_stage(paths, cfg, train_by_id, pool, chat, seed)
    assert tsum["verified"] == 8 and tsum["cache_integrity"]["ok"]
    prov = tsum["request_provenance"]
    assert prov["with_provenance"] == chat.api_calls > 0 and prov["without_provenance_legacy"] == 0   # every live request is recorded
    assert prov["models_requested"] == {cfg["teacher"]["model"]: chat.api_calls}

    b1_examples, b1_ledger = P.build_b1(train_by_id, pool, seed)
    from a1.b1_verify import verify_b1_dataset
    assert verify_b1_dataset(b1_examples, train_by_id, guards["dev_ids"], pool)["ok"]

    language = [{"id": f"a1-lang-x{i}", "layer": "language_core", "arm": "A1", "provenance": "p", "verification": {"status": "unverified_public"},
                 "source": {"subset": "smol-rewrite"}, "tools": None,
                 "messages": [{"role": "user", "content": f"Rewrite sentence number {i} nicely."}, {"role": "assistant", "content": f"Sentence {i}, nicely."}]}
                for i in range(6)]
    manifest, outputs = P.assemble_stage(paths, cfg, seed, language, [], accepted, train_by_id, pool, guards, {"note": "dry run"},
                                         b1_prebuilt=(b1_examples, b1_ledger))
    n_tool = sum(e["layer"] == "tool_trajectory" for e in outputs["a1_train"] + outputs["a1_val"])
    assert n_tool == 8 and len(outputs["b1_size_matched"]) == 8 and len(outputs["b1_full"]) == 10

    # ---- section 8: few-shot demos from verified trajectories (train questions only) ----
    candidates = [{"id": t["id"], "messages": t["messages"]} for t in accepted]
    demos = select_fewshot(candidates, train_by_id, k=2, seed=seed, max_chars=3500, forbidden_ids=guards["dev_ids"] | guards["test_ids"])
    # synthetic reports differ only by filename: distinct reports required -> ids are distinct
    assert len({d["finqa_id"] for d in demos}) == 2

    dev_records = P.select_dev_subset(read_jsonl(paths["processed"] / "dev.jsonl"), None, cfg["evaluation"]["subset_seed"])
    load, gen = make_fakes({"good": ["/A1/", "/B1_full/"]})
    quiet = lambda *_: None  # noqa: E731
    for arm in ("A0_zeroshot", "A0_fewshot"):
        R.run_eval(cfg, arm, None, runs, "dev200", dev_records, load, gen, render_prompt_factory,
                   prefix_messages=fewshot_prefix(demos) if arm == "A0_fewshot" else None,
                   fewshot_ids=[d["finqa_id"] for d in demos] if arm == "A0_fewshot" else None, log=quiet)

    # ---- sections 9-11: every trained arm x 3 seeds, isolated, then evaluated ----
    for arm in ("A1", "B1_size_matched", "B1_full"):
        for s in SEEDS:
            res = R.run_train(cfg, arm, s, runs, paths["data"], train_fn=fake_train, log=quiet)
            assert res["status"] == "completed"
            R.run_eval(cfg, arm, s, runs, "dev200", dev_records, load, gen, render_prompt_factory, log=quiet)
    adapters = {X.run_dir(runs, a, s) / "adapter_final" / "adapter_model.safetensors" for a in ("A1", "B1_size_matched", "B1_full") for s in SEEDS}
    assert len(adapters) == 9 and all(p.exists() for p in adapters)
    assert not list(runs.rglob("checkpoints"))                                        # optimizer checkpoints cleaned after completion
    assert X.audit_parity(runs) == {"ok": True, "problems": [], "runs": 9}

    # restart safety: re-running everything changes nothing and trains nothing
    before = {p: p.read_bytes() for p in adapters}
    for arm in ("A1", "B1_full"):
        R.run_train(cfg, arm, 42, runs, paths["data"], train_fn=lambda *a, **k: pytest.fail("retrained"), log=quiet)
    assert before == {p: p.read_bytes() for p in adapters}

    # ---- sections 12-15: statistics + report ----
    results = X.collect_results(runs, "dev200")
    assert set(results) == set(X.ARMS) and all(len(results[a]) == 3 for a in ("A1", "B1_size_matched", "B1_full"))
    assert {r["metrics"]["n_questions"] for runs_ in results.values() for r in runs_.values()} == {6}       # same questions everywhere
    ids = {tuple(sorted(s["id"] for s in r["scores"])) for runs_ in results.values() for r in runs_.values()}
    assert len(ids) == 1
    analysis = X.analyze(results, n_boot=200)
    assert len(analysis["comparisons"]) == 8
    acc = {a: e["metrics"]["accuracy.all_dev_strict"]["mean"] for a, e in analysis["arms"].items()}
    assert acc == {"A0_zeroshot": 0.0, "A0_fewshot": 0.0, "A1": 1.0, "B1_size_matched": 0.0, "B1_full": 1.0}   # arms really differ
    a0_vs_a1 = next(c for c in analysis["comparisons"] if (c["arm_a"], c["arm_b"], c["metric"]) == ("A0_zeroshot", "A1", "correct_strict"))
    assert a0_vs_a1["seed_averaged_difference_b_minus_a"]["mean_diff"] == 1.0 and all(r["only_b"] == 6 and r["only_a"] == 0 for r in a0_vs_a1["per_seed"])
    b1sm = next(c for c in analysis["comparisons"] if (c["arm_a"], c["arm_b"], c["metric"]) == ("B1_size_matched", "A1", "correct_strict"))
    assert b1sm["accuracy_a_mean_std"] == (0.0, 0.0)
    assert all("failure_category" in s for runs_ in results.values() for r in runs_.values() for s in r["scores"])    # corrected harness
    assert all(c["evidence"]["label"].startswith("not supported") for c in analysis["comparisons"])                 # 6 questions: never "supported"
    text = render_final_report(analysis, {"preset": "dev200", "seeds_requested": SEEDS})
    assert "NOT RUN" in text and "descriptive only" in text and "outperforms" not in text.lower()

    # ---- section 16: freeze -> guarded sealed evaluation ----
    cfg["sealed_test"]["run"] = False
    selection = {"A1": SEEDS, "B1_full": SEEDS}
    adapters_map = {f"{a}/seed_{s}": X.run_dir(runs, a, s) / "adapter_final" for a, ss in selection.items() for s in ss}
    freeze = P.write_freeze_multi(paths, cfg, adapters_map, selection, "dry run")
    assert set(freeze["adapters"]) == set(adapters_map)
    with pytest.raises(PermissionError):
        P.check_freeze_multi(paths, cfg, adapters_map, "I_CONFIRM_FINAL_FREEZE")                    # run flag still false
    cfg["sealed_test"]["run"] = True
    P.check_freeze_multi(paths, cfg, adapters_map, "I_CONFIRM_FINAL_FREEZE")
    test_records = P.read_sealed(paths, "final_evaluation", freeze_verified=True)
    assert len(test_records) == 4
    for a, ss in selection.items():
        for s in ss:
            R.run_eval(cfg, a, s, runs, "sealed_test", test_records, load, gen, render_prompt_factory, log=quiet)
    assert set(X.collect_results(runs, "sealed_test")) == {"A1", "B1_full"}
    log = P.audit_sealed_log(paths)
    assert log["by_purpose"] == {"exclusion_fingerprints_only": 2, "final_evaluation": 1} and not log["violations"] and log["file_hash_stable"]
    with pytest.raises(PermissionError, match="already opened"):                                     # cannot be opened twice
        P.check_freeze_multi(paths, cfg, adapters_map, "I_CONFIRM_FINAL_FREEZE")
