import json

import pytest

from a1 import experiments as X
from a1 import runner as R
from a1.assemble import tool_trajectory_example
from a1.eval_harness import render_prompt_factory
from a1.finqa_data import build_b1_trajectory
from domain.finqa.data.prepare_dataset import write_jsonl
from tests.pipeline.helpers import FakeTokenizer, make_record

CFG = {"training": {"epochs": 1, "lr": 2e-4, "micro_batch": 2, "lora": {"r": 4}}, "student": {"name": "fake/model", "max_seq_len": 512},
       "evaluation": {"max_turns": 4, "max_new_tokens": 8, "batch_size": 2, "chunk_size": 2}}


def make_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    examples = []
    for i in range(4):
        rec = make_record(f"R{i}/2020/page_1.pdf-1", question="what is the percentage change in revenue 120 100?",
                          table=[["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["uid", str(i), "1"]])
        messages, _ = build_b1_trajectory(rec)
        examples.append(tool_trajectory_example(rec, messages, "B1", "human", {"status": "human_gold_program"}, {}))
    for name in ("a1_train", "a1_val", "b1_full_train", "b1_full_val", "b1_size_matched_train", "b1_size_matched_val"):
        write_jsonl(data / f"{name}.jsonl", [dict(e, arm="A1" if name.startswith("a1") else "B1") for e in examples[:3 if "train" in name else 1]])
    return data


def fake_train(calls):
    def train(cfg, train_ex, val_ex, out_dir, digest, hf_token=None, log=print):
        import os
        calls.append(cfg["seed"])
        os.makedirs(f"{out_dir}/adapter_final")
        open(f"{out_dir}/adapter_final/adapter_model.safetensors", "wb").write(b"w" + str(cfg["seed"]).encode())
        os.makedirs(f"{out_dir}/checkpoints/step_1")
        open(f"{out_dir}/checkpoints/step_1/trainer_state.pt", "wb").write(b"big")
        return {"status": "completed", "total_steps": 2, "n_train": len(train_ex), "n_val": len(val_ex), "final_val_loss": 1.0}
    return train


def test_run_train_isolation_resume_and_cleanup(tmp_path):
    data, runs, calls = make_data(tmp_path), tmp_path / "runs", []
    for seed in (42, 123):
        res = R.run_train(CFG, "A1", seed, runs, data, train_fn=fake_train(calls), log=lambda *_: None)
        assert res["status"] == "completed"
    assert calls == [42, 123]
    p42, p123 = X.run_dir(runs, "A1", 42), X.run_dir(runs, "A1", 123)
    assert (p42 / "adapter_final").exists() and (p123 / "adapter_final").exists() and p42 != p123
    assert not (p42 / "checkpoints").exists()                                    # cleaned after completion
    assert json.loads((p42 / "provenance.json").read_text())["adapter_sha256"] != json.loads((p123 / "provenance.json").read_text())["adapter_sha256"]
    # re-running is a no-op (resume): the training function is not called again
    R.run_train(CFG, "A1", 42, runs, data, train_fn=fake_train(calls), log=lambda *_: None)
    assert calls == [42, 123]
    # a changed configuration must NOT overwrite the existing run
    changed = {**CFG, "training": {**CFG["training"], "lr": 5e-4}}
    with pytest.raises(X.RunConflict):
        R.run_train(changed, "A1", 42, runs, data, train_fn=fake_train(calls), log=lambda *_: None)
    assert (p42 / "adapter_final").exists() and calls == [42, 123]
    # all trained arms share one recipe: the audit passes
    R.run_train(CFG, "B1_full", 42, runs, data, train_fn=fake_train(calls), log=lambda *_: None)
    assert X.audit_parity(runs)["ok"]


def test_run_train_paused_run_is_not_marked_complete(tmp_path):
    data, runs = make_data(tmp_path), tmp_path / "runs"

    def paused(cfg, tr, va, out_dir, digest, hf_token=None, log=print):
        return {"status": "paused_time_budget", "total_steps": 5, "n_train": 3, "n_val": 1}
    assert R.run_train(CFG, "A1", 42, runs, data, train_fn=paused, log=lambda *_: None)["status"] == "paused_time_budget"
    path = X.run_dir(runs, "A1", 42)
    assert not X.stage_done(path, "train", json.loads((path / "config.json").read_text())["digest"])
    calls = []
    R.run_train(CFG, "A1", 42, runs, data, train_fn=fake_train(calls), log=lambda *_: None)      # resumes: trains now
    assert calls == [42]


def test_run_train_refuses_stale_protocol_and_untrained_arms(tmp_path):
    data, runs = make_data(tmp_path), tmp_path / "runs"
    rows = [json.loads(l) for l in open(data / "a1_train.jsonl")]
    rows[0]["tools"] = [{"stale": True}]
    write_jsonl(data / "a1_train.jsonl", rows)
    with pytest.raises(AssertionError):
        R.run_train(CFG, "A1", 42, runs, data, train_fn=fake_train([]), log=lambda *_: None)
    with pytest.raises(ValueError):
        R.run_train(CFG, "A0_zeroshot", 42, runs, data, train_fn=fake_train([]))


def fakes(counter):
    def load(name, adapter, token):
        counter["loads"].append(adapter)
        return object(), FakeTokenizer()

    def gen_factory(model, tok, max_new, batch):
        def generate(prompts):
            return ["FINAL ANSWER: 20%"] * len(prompts)
        return generate
    return load, gen_factory


def test_run_eval_baseline_and_trained_and_idempotent(tmp_path):
    runs, data, calls = tmp_path / "runs", make_data(tmp_path), []
    counter = {"loads": []}
    load, gen = fakes(counter)
    dev = [make_record(f"D{i}/2020/page_1.pdf-1", question="what is the percentage change in revenue from 2019 to 2020?") for i in range(3)]
    m0, _ = R.run_eval(CFG, "A0_zeroshot", None, runs, "pilot24", dev, load, gen, render_prompt_factory, log=lambda *_: None)
    assert m0["n_questions"] == 3 and counter["loads"] == [None]
    R.run_eval(CFG, "A0_zeroshot", None, runs, "pilot24", dev, load, gen, render_prompt_factory, log=lambda *_: None)
    assert counter["loads"] == [None]                                          # second call did not reload the model
    with pytest.raises(FileNotFoundError):
        R.run_eval(CFG, "A1", 42, runs, "pilot24", dev, load, gen, render_prompt_factory)      # no adapter yet
    R.run_train(CFG, "A1", 42, runs, data, train_fn=fake_train(calls), log=lambda *_: None)
    m1, scores = R.run_eval(CFG, "A1", 42, runs, "pilot24", dev, load, gen, render_prompt_factory, log=lambda *_: None)
    assert counter["loads"][-1].endswith("adapter_final") and len(scores) == 3
    assert (X.run_dir(runs, "A1", 42) / "eval" / "pilot24" / "metrics.json").exists()
    # the same adapter evaluated on a different preset goes to its own directory
    R.run_eval(CFG, "A1", 42, runs, "dev200", dev, load, gen, render_prompt_factory, log=lambda *_: None)
    assert (X.run_dir(runs, "A1", 42) / "eval" / "dev200" / "metrics.json").exists()


def test_session_clock_and_estimates():
    t = {"now": 0.0}
    clock = R.SessionClock(budget_hours=2.0, margin_hours=0.5, now=lambda: t["now"])
    assert clock.can_start(3600) and not clock.can_start(2 * 3600)
    t["now"] = 3600.0
    assert not clock.can_start(3600) and clock.remaining_s() == 1800.0
    assert R.estimate_train_seconds(780_000, 3, 780.0) == 3000.0
