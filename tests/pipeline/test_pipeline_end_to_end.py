"""CPU-only end-to-end test of every non-GPU stage on tiny synthetic data."""
import json
from pathlib import Path

import pytest
import yaml

from a1 import pipeline as P
from a1.finqa_data import read_jsonl
from a1.teacher import CachedChat
from domain.finqa.data.prepare_dataset import sha256_file, write_jsonl
from tests.pipeline.helpers import make_record

ROOT = Path(__file__).resolve().parents[2]


def rec(split, i, program="subtract(120, 100), divide(#0, 100)", exe="0.2", answer="20%"):
    table = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["cost of sales", "$ 50", "$ 40"], ["uid", f"{split}{i}", "1"]]
    return make_record(f"{split.upper()}{i}/2020/page_1.pdf-1", table=table, split=split, program=program, exe=exe,
                       answer=answer, pre=[f"unique pre text for {split} {i} ."])


@pytest.fixture()
def env(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "a1.yaml").read_text())
    cfg["teacher"].update(max_questions=6, stop_after_verified=None, min_interval_s=0)
    cfg["data"]["language_core"]["subsets"] = {"smol-rewrite": 2}
    paths = P.make_paths(tmp_path / "work")
    train = [rec("train", i) for i in range(8)] + [rec("train", 8, answer="-20%"), rec("train", 9, answer="")]
    dev = [rec("dev", i) for i in range(3)]
    test = [rec("test", i) for i in range(3)]
    # one train record shares its report (table) with a dev record -> must be flagged and excluded
    train[0]["report"]["table"] = dev[0]["report"]["table"]
    write_jsonl(paths["processed"] / "train.jsonl", train)
    write_jsonl(paths["processed"] / "dev.jsonl", dev)
    write_jsonl(paths["sealed_test"], test)
    return cfg, paths, train


def chat_fn(request):
    n_tools = sum(m["role"] == "tool" for m in request["messages"])
    if n_tools == 0:
        return {"content": "Search.", "tool_calls": [{"name": "search_report", "arguments": json.dumps({"query": "revenue 2020 2019"})}]}
    if n_tools == 1:
        return {"content": "Compute.", "tool_calls": [{"name": "calculate", "arguments": json.dumps({"expression": "(120 - 100) / 100 * 100"})}]}
    return {"content": "Revenue grew 20%.\nFINAL ANSWER: 20%", "tool_calls": []}


def test_full_cpu_pipeline(env):
    cfg, paths, train = env
    seed = cfg["experiment"]["seed"]

    audit = P.finqa_audit_stage(paths, seed, retrieval_sample=5)
    assert audit["labels"]["train"]["status"] == {"clean": 8, "conflict": 1, "unlabeled_answer": 1}
    assert audit["leakage"]["train_examples_flagged_for_exclusion"] == 1
    pool = json.loads((paths["audit"] / "train_pool_ids.json").read_text())
    assert train[0]["id"] not in pool and len(pool) == 7

    guards = P.load_guards(paths)
    train_by_id = {r["id"]: r for r in read_jsonl(paths["processed"] / "train.jsonl")}
    chat = CachedChat(chat_fn, str(paths["teacher"] / "cache" / "req.jsonl"))
    accepted, tsum = P.teacher_stage(paths, cfg, train_by_id, pool, chat, seed)
    assert tsum["verified"] == 6 and tsum["pass_rate"] == 1.0 and tsum["api_calls_this_session"] == 3 and tsum["cache_hits_this_session"] == 15  # identical requests are deduplicated

    # resume: a fresh process with the same cache must make zero API calls
    chat2 = CachedChat(lambda r: pytest.fail("API call on resume"), str(paths["teacher"] / "cache" / "req.jsonl"))
    accepted2, tsum2 = P.teacher_stage(paths, cfg, train_by_id, pool, chat2, seed)
    assert tsum2["api_calls_this_session"] == 0 and len(accepted2) == 6

    language, lsum = P.language_stage(
        paths, cfg, lambda subset, seed, rev, limit: iter([
            {"id": "a", "messages": [{"role": "user", "content": "Make this friendlier: send the report now."},
                                      {"role": "assistant", "content": "Could you please send the report when you can?"}]},
            {"id": "b", "messages": [{"role": "user", "content": "Rewrite: the car is fast."},
                                      {"role": "assistant", "content": "The car moves quickly."}]}]),
        guards["question_blocklist"], seed)
    assert len(language) == 2

    manifest, outputs = P.assemble_stage(paths, cfg, seed, language, [], accepted, train_by_id, pool, guards, {"note": "test"})
    a1_ids = {e["finqa_id"] for e in outputs["a1_train"] + outputs["a1_val"] if "finqa_id" in e}
    assert not a1_ids & (guards["dev_ids"] | guards["test_ids"])
    assert all(e["arm"] == "A1" for e in outputs["a1_train"]) and all(e["arm"] == "B1" for e in outputs["b1_full"])
    assert not any("b1-" in e["id"] for e in outputs["a1_train"])  # B1 never mixed into A1
    for info in manifest["files"].values():
        assert sha256_file(info["path"]) == info["sha256"]
    names = sorted(line.split()[1] for line in (paths["data"] / "SHA256SUMS").read_text().splitlines())
    assert names == sorted(f"{n}.jsonl" for n in (
        "a1_train", "a1_val", "b1_full", "b1_full_train", "b1_full_val",
        "b1_size_matched", "b1_size_matched_train", "b1_size_matched_val"))
    tool_examples = [e for e in outputs["a1_train"] + outputs["a1_val"] if e["layer"] == "tool_trajectory"]
    assert len(tool_examples) == 6 and tool_examples[0]["verification"]["status"] == "verified_tools_executed"


def test_assembly_refuses_dev_or_test_sourced_examples(env):
    cfg, paths, train = env
    P.finqa_audit_stage(paths, 42, 5)
    guards = P.load_guards(paths)
    pool = json.loads((paths["audit"] / "train_pool_ids.json").read_text())
    by_id = {r["id"]: r for r in read_jsonl(paths["processed"] / "train.jsonl")}
    bad = dict(by_id[pool[0]], id="DEV0/2020/page_1.pdf-1")  # pretend a dev id leaked in
    chat = CachedChat(chat_fn, str(paths["teacher"] / "cache" / "req.jsonl"))
    accepted, _ = P.teacher_stage(paths, cfg, {**by_id, bad["id"]: bad}, pool[:1] + [bad["id"]], chat, 42)
    with pytest.raises(AssertionError):
        P.assemble_stage(paths, cfg, 42, [], [], accepted, {**by_id, bad["id"]: bad}, pool[:1] + [bad["id"]], guards, {})


def test_freeze_gate(env, tmp_path):
    cfg, paths, _ = env
    P.finqa_audit_stage(paths, 42, 5)
    write_jsonl(paths["data"] / "a1_train.jsonl", [{"id": "x"}])
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-v1")
    with pytest.raises(PermissionError):  # run flag false
        P.check_freeze(paths, cfg, adapter)
    cfg["sealed_test"]["run"] = True
    with pytest.raises(PermissionError):  # not frozen yet
        P.check_freeze(paths, cfg, adapter)
    cfg["sealed_test"]["run"] = False
    P.write_freeze(paths, cfg, adapter, "frozen for test")
    cfg["sealed_test"]["run"] = True  # opening the switch must not invalidate the freeze
    assert P.check_freeze(paths, cfg, adapter)["note"] == "frozen for test"
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-v2")  # retrained after freeze
    with pytest.raises(PermissionError):
        P.check_freeze(paths, cfg, adapter)


def test_ultradata_stage_records_failures_and_never_uses_for_training(env):
    cfg, paths, _ = env
    good = (json.dumps({"uuid": "1", "source": "s", "domain": "Tool_Use", "tools": [{"function": {"name": "calculate"}}],
                        "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "get_x"}}]}]}) + "\n").encode() + b'{"cut'
    def fetch(url, n):
        if "part-2-" in url:
            raise OSError("network down")
        return good
    summary = P.ultradata_stage(paths, cfg, fetch, parts=[1, 2])
    assert summary["per_shard"][2]["error"].startswith("OSError") and summary["used_for_training"] is False
    assert summary["overall"]["calculator_like_tool_defined_rows"] == 1
    assert summary["overall"]["calculator_like_tool_called_rows"] == 0


def test_metrics_csv(tmp_path):
    from a1.eval_harness import aggregate, run_episodes, score_episode
    from tests.pipeline.helpers import FakeTokenizer
    from a1.eval_harness import render_prompt_factory
    states = run_episodes([make_record()], lambda prompts: ["FINAL ANSWER: 20%"] * len(prompts), render_prompt_factory(FakeTokenizer()))
    metrics = aggregate([score_episode(s) for s in states])
    rows = P.write_metrics_table({"A0": metrics}, tmp_path / "m.csv")
    assert any(r["metric"] == "any_tool_call_rate" and r["value"] == 0.0 for r in rows)
    assert (tmp_path / "m.csv").read_text().startswith("arm,group,metric")


def test_stage_cache_and_paired_comparison(env):
    cfg, paths, _ = env
    calls = []
    compute = lambda: calls.append(1) or {"x": 1}
    assert P.with_stage_cache(paths, "s", "d1", compute) == ({"x": 1}, False)
    assert P.with_stage_cache(paths, "s", "d1", compute) == ({"x": 1}, True)
    P.with_stage_cache(paths, "s", "d2", compute)  # digest changed -> recompute
    assert len(calls) == 2
    base = [{"id": str(i), "ok": i < 2} for i in range(10)]
    treat = [{"id": str(i), "ok": i < 9} for i in range(10)]
    result = P.paired_comparison(base, treat, "ok")
    assert result["only_treatment_correct"] == 7 and result["only_base_correct"] == 0
    assert result["sign_test_p_two_sided"] == pytest.approx(2 * 0.5 ** 7)
