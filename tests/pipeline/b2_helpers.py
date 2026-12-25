"""Builds a small but structurally faithful A1 notebook OUTPUT (a1_final/{work,runs}) using the real A1 pipeline stages with
fakes for the GPU and the teacher, so B2 can be tested against exactly the layout and file formats it will meet on Kaggle."""
import copy
import json
import os
from pathlib import Path

import yaml

from a1 import pipeline as P
from a1 import runner as R
from a1.eval_harness import render_prompt_factory
from a1.finqa_data import read_jsonl
from a1.teacher import CachedChat
from domain.finqa.data.prepare_dataset import sha256_file, write_jsonl
from tests.pipeline.helpers import FakeTokenizer, make_record

ROOT = Path(__file__).resolve().parents[2]
SEEDS = [42, 123, 456]


def load_configs():
    a1cfg = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
    b2cfg = yaml.safe_load((ROOT / "configs" / "b2.yaml").read_text())
    return a1cfg, b2cfg


def rec(split, i):
    table = [["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["cost of sales", "$ 50", "$ 40"], ["uid", f"{split}{i}", "1"]]
    return make_record(f"{split.upper()}{i}/2020/page_1.pdf-1", table=table, split=split, pre=[f"unique pre text for {split} {i} ."],
                       question=f"what is the percentage change in revenue from 2019 to 2020 for segment {split} {i}?")


def teacher_script(request):
    n_tools = sum(m["role"] == "tool" for m in request["messages"])
    if n_tools == 0:
        return {"content": "Search.", "tool_calls": [{"name": "search_report", "arguments": json.dumps({"query": "revenue 2020 2019"})}]}
    if n_tools == 1:
        return {"content": "Compute.", "tool_calls": [{"name": "calculate", "arguments": json.dumps({"expression": "(120 - 100) / 100 * 100"})}]}
    return {"content": "Revenue grew 20%.\nFINAL ANSWER: 20%", "tool_calls": []}


def fake_train(cfg, train_ex, val_ex, out_dir, digest, hf_token=None, log=print, **kwargs):
    os.makedirs(f"{out_dir}/adapter_final", exist_ok=True)
    open(f"{out_dir}/adapter_final/adapter_model.safetensors", "wb").write(f"{out_dir}|{digest}".encode())
    os.makedirs(f"{out_dir}/checkpoints/step_1", exist_ok=True)
    open(f"{out_dir}/train_log.jsonl", "w").write(json.dumps({"step": 1, "train_loss": 1.0, "elapsed_s": 5.0}) + "\n")
    return {"status": "completed", "total_steps": 3, "n_train": len(train_ex), "n_val": len(val_ex), "final_val_loss": 0.9,
            "supervised_tokens": 100, "total_tokens": 400, "elapsed_s": 5.0, "dropped": []}


def make_fakes(good_markers=()):
    """Fake model: answers correctly iff the loaded adapter path contains one of ``good_markers`` (so arms can differ)."""
    def load(name, adapter, token):
        return {"adapter": str(adapter or "BASE")}, FakeTokenizer()

    def gen_factory(model, tok, max_new, batch):
        good = any(m in model["adapter"] for m in good_markers)

        def generate(prompts):
            return ["FINAL ANSWER: 20%" if good else "FINAL ANSWER: 99%"] * len(prompts)
        return generate
    return load, gen_factory


def build_a1_output(base, n_train=10, n_dev=6, n_test=4, teacher_questions=8, a1_good=True):
    """Create <base>/input/a1-notebook-output/a1_final/{work,runs,config_used.yaml}. Returns a dict of handles."""
    a1cfg, b2cfg = load_configs()
    a1cfg["teacher"].update(max_questions=teacher_questions, min_interval_s=0, stop_after_verified=None)
    a1cfg["data"]["language_core"]["subsets"] = {"smol-rewrite": 2}
    a1cfg["evaluation"].update(chunk_size=3)
    b2cfg["evaluation"].update(chunk_size=3)
    root = Path(base) / "input" / "a1-notebook-output" / "a1_final"
    paths = P.make_paths(root / "work")
    runs = root / "runs"
    train = [rec("train", i) for i in range(n_train)]
    dev = [rec("dev", i) for i in range(n_dev)]
    test = [rec("test", i) for i in range(n_test)]
    write_jsonl(paths["processed"] / "train.jsonl", train)
    write_jsonl(paths["processed"] / "dev.jsonl", dev)
    write_jsonl(paths["sealed_test"], test)
    source_sha = {"train": "a" * 64, "dev": "b" * 64, "test": "c" * 64}
    manifest = {"statistics": {"train": {"count": n_train, "output_sha256": sha256_file(paths["processed"] / "train.jsonl")},
                               "dev": {"count": n_dev, "output_sha256": sha256_file(paths["processed"] / "dev.jsonl")},
                               "test": {"count": n_test, "output_sha256": "x"}},
                "source_sha256": source_sha, "cross_split_id_overlap": 0, "test_sealed": True}
    P.write_json(paths["processed"] / "manifest.json", manifest)
    b2cfg["finqa"]["expected_counts"] = {"train": n_train, "dev": n_dev, "test": n_test}
    b2cfg["finqa"]["expected_source_sha256"] = source_sha

    P.finqa_audit_stage(paths, a1cfg["experiment"]["seed"], 5)
    guards = P.load_guards(paths)
    by_id = {r["id"]: r for r in read_jsonl(paths["processed"] / "train.jsonl")}
    pool = json.loads((paths["audit"] / "train_pool_ids.json").read_text())
    chat = CachedChat(teacher_script, str(paths["teacher"] / "cache" / "teacher_requests.jsonl"), max_requests=500)
    accepted, _ = P.teacher_stage(paths, a1cfg, by_id, pool, chat, a1cfg["experiment"]["seed"])
    language = [{"id": f"a1-lang-x{i}", "layer": "language_core", "arm": "A1", "provenance": "p", "verification": {"status": "unverified_public"},
                 "source": {"subset": "smol-rewrite"}, "tools": None,
                 "messages": [{"role": "user", "content": f"Rewrite sentence number {i} nicely."}, {"role": "assistant", "content": f"Sentence {i}, nicely."}]}
                for i in range(6)]
    P.assemble_stage(paths, a1cfg, a1cfg["experiment"]["seed"], language, [], accepted, by_id, pool, guards, {"note": "synthetic A1"})

    dev_records = P.select_dev_subset(read_jsonl(paths["processed"] / "dev.jsonl"), 200, a1cfg["evaluation"]["subset_seed"])
    P.write_json(paths["eval"] / "question_ids_dev200.json", [r["id"] for r in dev_records])
    load, gen = make_fakes(["/A1/"] if a1_good else [])
    for seed in SEEDS:
        R.run_train(a1cfg, "A1", seed, runs, paths["data"], train_fn=fake_train, log=lambda *_: None)
        R.run_eval(a1cfg, "A1", seed, runs, "dev200", dev_records, load, gen, render_prompt_factory, log=lambda *_: None)
    R.run_eval(a1cfg, "A0_zeroshot", None, runs, "dev200", dev_records, load, gen, render_prompt_factory, log=lambda *_: None)
    (root / "config_used.yaml").write_text(yaml.safe_dump({"teacher": {"model": a1cfg["teacher"]["model"],
                                                                      "request_params": {"temperature": 0.6, "max_tokens": 900}}}))
    return {"root": root, "input_dir": Path(base) / "input", "paths": paths, "runs": runs, "a1cfg": a1cfg, "b2cfg": b2cfg,
            "train_by_id": by_id, "accepted": accepted, "pool": pool, "dev_records": dev_records}


def tree_snapshot(directory):
    """{relative path: sha256} of every file: used to prove an input directory was not modified."""
    out = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            out[str(path.relative_to(directory))] = sha256_file(path)
    return out


def b2_cfg_small(b2cfg, k=3, workers=3):
    cfg = copy.deepcopy(b2cfg)
    cfg["b2"].update(k=k, workers=workers, min_interval_s=0, max_requests=2000, max_wall_s=600)
    return cfg
