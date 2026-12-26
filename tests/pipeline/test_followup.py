"""Follow-up experiments: unit tests, static notebook checks and a dry run that executes the notebook's real cells."""
import ast
import io
import json
import os
import shutil
import sys
import types
from pathlib import Path

import pytest
import yaml

from a1 import b2_flow, b2_select
from a1 import experiments as X
from a1 import pipeline as P
from a1 import runner as R
from a1.eval_harness import render_prompt_factory
from a1.finqa_data import read_jsonl
from domain.finqa.data.prepare_dataset import write_jsonl
from followup import analysis, arms, engine, probes
from tests.pipeline.b2_helpers import SEEDS, build_a1_output, fake_train, make_fakes, teacher_script, tree_snapshot
from tests.pipeline.helpers import FakeTokenizer

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "notebooks" / "FOLLOWUP_NO_API_COMPLETE.ipynb"
CONFIG = yaml.safe_load((ROOT / "configs" / "followup.yaml").read_text())
A1_CONFIG = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
QUIET = lambda *_: None      # noqa: E731


@pytest.fixture(autouse=True)
def restore_registry():
    saved = dict(X.ARMS)
    yield
    X.ARMS.clear()
    X.ARMS.update(saved)


def cells():
    return ["".join(c["source"]) for c in json.loads(NB.read_text())["cells"] if c["cell_type"] == "code"]


def glue():
    return [c for c in cells() if not c.startswith("%%writefile")]


# ---------------------------------------------------------------- static
def test_notebook_is_generated_from_the_current_sources():
    embedded = {c.split("\n", 1)[0].split()[1].replace("/kaggle/working/followup_project/", ""): c.split("\n", 1)[1] for c in cells() if c.startswith("%%writefile")}
    wanted = [f"a1/{p.name}" for p in (ROOT / "a1").glob("*.py")] + [f"followup/{p.name}" for p in (ROOT / "followup").glob("*.py")]
    for name in wanted + ["configs/b2.yaml", "configs/followup.yaml", "domain/finqa/tools/calculate.py"]:
        if (ROOT / name).read_text().strip():
            assert embedded[name].strip() == (ROOT / name).read_text().strip(), f"{name} is stale: run scripts/build_followup_notebook.py"


def test_notebook_code_parses_has_no_undefined_names_and_no_api_or_sealed_evaluation():
    flakes = pytest.importorskip("pyflakes.api")
    from pyflakes.reporter import Reporter
    text = "\n".join(glue())
    ast.parse(text)
    out = io.StringIO()
    flakes.check(text, "nb.py", Reporter(out, out))
    assert "undefined name" not in out.getvalue(), out.getvalue()
    for forbidden in ("make_openai_chat_fn", "TEACHER_API_KEY", "final_evaluation\"", "read_sealed", "write_freeze"):
        assert forbidden not in text
    for source in (ROOT / "followup").glob("*.py"):
        assert "read_sealed" not in source.read_text() and "openai" not in source.read_text()


def test_language_settings_equal_a1():
    ours, a1 = CONFIG["followup"]["language_core"], A1_CONFIG["data"]["language_core"]
    assert ours["mix"] == a1["subsets"] and all(ours[k] == a1[k] for k in ("revision", "ifeval_revision", "oversample_scan"))
    assert CONFIG["followup"]["val_fraction"] == A1_CONFIG["data"]["val_fraction"] and CONFIG["followup"]["data_seed"] == A1_CONFIG["experiment"]["seed"]


# ---------------------------------------------------------------- units
def test_shares_are_exact_and_nested():
    mix, previous = CONFIG["followup"]["language_core"]["mix"], {}
    for n in (0, 250, 1000, 5000, 20000):
        now = arms.shares(n, mix)
        assert sum(now.values()) == n and all(now[k] >= previous.get(k, 0) for k in now)
        previous = now


def test_typos_are_deterministic_and_never_touch_numbers():
    text = "what was the percentage change in revenue from 2019 to 2020 for unit a12b?"
    changed = probes.add_typos(text, 0.5, 1, "q")
    assert changed != text and changed == probes.add_typos(text, 0.5, 1, "q") and len(changed) == len(text)
    assert all(token in changed for token in ("2019", "2020", "a12b")) and probes.add_typos(text, 0, 1, "q") == text


def test_squad_and_calibration_math():
    assert probes.squad_scores("The Eiffel Tower.", ["eiffel tower"]) == {"em": 1.0, "f1": 1.0}
    assert probes.squad_scores("tower of london", ["eiffel tower"])["f1"] == pytest.approx(0.4)
    rows = [{"confidence": 0.95, "correct": True, "answered": True}, {"confidence": 0.95, "correct": False, "answered": True},
            {"confidence": None, "correct": False, "answered": False}, {"confidence": 0.15, "correct": False, "answered": True}]
    m = probes.calibration_metrics(rows)
    assert m["n"] == 4 and m["n_scored"] == 3 and m["ece"] == pytest.approx((2 * 0.45 + 0.15) / 3, abs=1e-4)
    assert m["accuracy_at_coverage"]["1.0"] == 0.25 and len(m["risk_curve"]) == 50
    assert probes.calibration_metrics([rows[2]]) is None


@pytest.mark.parametrize("calls,expected", [
    ([("search_report", {"query": "a"})] * 2, "repeats the same call"),
    ([("search_report", {"query": "a"}), ("search_report", {"query": "b"}), ("search_report", {"query": "a"})], "returns to an earlier call"),
    ([("search_report", {"query": "a"}), ("search_report", {"query": "b"})], "searches only"),
    ([("search_report", {"query": "a"}), ("calculate", {"expression": "1+1"})], "keeps calculating"),
    ([("calculate", {"expression": "1+1"}), ("search_report", {"query": "a"})], "searches again after calculating")])
def test_ending_patterns(calls, expected):
    assert analysis.ending_pattern({"status": "max_turns", "calls": [{"name": n, "arguments": a} for n, a in calls]}) == expected


def test_initial_adapter_patches_and_restores(monkeypatch):
    import a1.train as train
    original, loaded = train.attach_lora, []
    monkeypatch.setitem(sys.modules, "peft", types.SimpleNamespace(set_peft_model_state_dict=lambda m, s: loaded.append((m, s))))
    monkeypatch.setitem(sys.modules, "safetensors", types.ModuleType("safetensors"))
    monkeypatch.setitem(sys.modules, "safetensors.torch", types.SimpleNamespace(load_file=lambda p: p))
    monkeypatch.setattr(train, "attach_lora", lambda model, cfg: model)
    stub = train.attach_lora
    with engine.initial_adapter("/x"):
        assert train.attach_lora("model", {}) == "model" and loaded == [("model", "/x/adapter_model.safetensors")]
    assert train.attach_lora is stub and original is not stub


# ---------------------------------------------------------------- synthetic A1 and B2 outputs
LANG = ("smol-constraints", "smol-rewrite", "smol-summarize", "smol-magpie-ultra")


def generator(model, tok, max_new, batch):
    """A1-like adapters answer correctly, the base model does not; one question per evaluation loops until the turn limit."""
    good = "adapter_final" in model["adapter"]

    def generate(prompts):
        return ['<tool_call>\n{"name": "calculate", "arguments": {"expression": "(120 - 100) / 100 * 100"}}\n</tool_call>' if "segment dev 3" in p and good
                else "FINAL ANSWER: 20%" if good else "FINAL ANSWER: 99%" for p in prompts]
    return generate


@pytest.fixture()
def inputs(tmp_path):
    a1 = build_a1_output(tmp_path)
    cfg, a1cfg, root = a1["b2cfg"], a1["a1cfg"], a1["root"]
    write_jsonl(root / "work" / "fewshot.json", [])
    demo = a1["accepted"][0]
    (root / "work" / "fewshot.json").write_text(json.dumps([{"finqa_id": demo["id"], "question": "q", "messages": demo["messages"]}]))
    used = {"model": a1cfg["teacher"]["model"], "request_params": a1cfg["teacher"]["request_params"], "max_turns": 8}
    (root / "config_used.yaml").write_text(yaml.safe_dump({"teacher": used}))
    load, _ = make_fakes()
    for arm in ("B1_size_matched", "B1_full"):
        for seed in SEEDS:
            R.run_train(a1cfg, arm, seed, a1["runs"], a1["paths"]["data"], train_fn=fake_train, log=QUIET)
    b2 = tmp_path / "input" / "b2-output" / "b2_smartad"
    b2_flow.register_b2_arm()
    from a1.b2_data import write_b2_data
    write_b2_data(str(b2 / "work" / "data"), read_jsonl(root / "work/data/a1_train.jsonl"), read_jsonl(root / "work/data/a1_val.jsonl"), {})
    dev = P.select_dev_subset(read_jsonl(root / "work/processed/dev.jsonl"), None, 42)
    for seed in SEEDS:
        b2_flow.run_train_b2(cfg, seed, b2 / "runs", b2 / "work" / "data", train_fn=fake_train, log=QUIET)
        for arm, folder in (("A1", root / "runs" / "A1"), ("B2", b2 / "runs" / "B2")):
            b2_flow.run_eval_adapter(cfg, arm, seed, b2 / "runs", "dev883", dev, folder / f"seed_{seed}" / "adapter_final", load, generator, render_prompt_factory, log=QUIET)
    return {"a1": a1, "cfg": cfg, "b2": b2, "tmp": tmp_path}


def small_config():
    config = json.loads(json.dumps(CONFIG))
    config["followup"].update(sweep_sizes={"L0": 0, "L1": 1, "L2": 4, "L3": 8, "L4": 9}, composition_size=2)
    return config


def fake_stream(subset, seed, revision=None, limit=None):
    for i in range(30):
        yield {"id": i, "messages": [{"role": "user", "content": f"{subset} request number {i}, please do it with care"}, {"role": "assistant", "content": f"done {i}"}]}


def run_fake_job(ctx, job):
    load, _ = make_fakes()
    if job["kind"] == "train":
        engine.run_train(ctx, job, QUIET, train_fn=fake_train)
    elif job["kind"] == "eval":
        engine.run_eval(ctx, job, QUIET, load, generator)
    elif job["kind"] == "probe":
        engine.run_probe(ctx, job, QUIET, load, generator, registry={"x": Checker})
    elif job["kind"] == "calibrate":
        engine.run_calibrate(ctx, job, QUIET, scorer=lambda messages, tools: {"too_long": False, "turn_nlls": [0.3]})
    else:
        for kind in ctx.cfg["followup"]["quantization"]["types"]:
            engine.evaluate(ctx, f"A1_{kind}", job["seed"], "1.5b", job["preset"], generator({"adapter": "adapter_final"}, None, 0, 0),
                            render_prompt_factory(FakeTokenizer()), {"quantization": kind}, QUIET)
            X._write_json(ctx.run_dir(f"A1_{kind}", job["seed"], "1.5b") / "quantization.json",
                          {"file_bytes": 1, "f16_bytes": 2, "generated_tokens_per_second_per_slot": 3.0})


class Checker:
    def __init__(self, _):
        pass

    def build_description(self, **_):
        pass

    def get_instruction_args(self):
        return None

    def check_following(self, response):
        return "20%" in response


def execute_notebook(inputs, monkeypatch, tmp, groups, hours=11.0, fail=(), worker=None):
    """Run every glue cell in one namespace with /kaggle redirected to ``tmp``; GPU, network and installs are faked."""
    pd = pytest.importorskip("pandas")
    if pd is not None:
        pytest.importorskip("matplotlib").use("Agg")
    started = []
    project = tmp / "kaggle/working/followup_project"
    (project / "configs").mkdir(parents=True, exist_ok=True)
    (project / "configs/b2.yaml").write_text(yaml.safe_dump(inputs["cfg"]))
    (project / "configs/followup.yaml").write_text(yaml.safe_dump(small_config()))

    ifeval = tmp / "ifeval_src.jsonl"
    write_jsonl(ifeval, [{"key": 1, "prompt": "say something entirely unrelated to the training data here", "instruction_id_list": ["x"], "kwargs": [{}]}])
    squad = [{"id": f"s{i}", "context": "The answer is 20%.", "question": "What?", "answers": {"text": ["FINAL ANSWER: 20%"]}} for i in range(3)]
    fakes = {"huggingface_hub": types.SimpleNamespace(hf_hub_download=lambda *a, **k: str(ifeval), snapshot_download=lambda *a, **k: None),
             "datasets": types.SimpleNamespace(load_dataset=lambda *a, **k: squad), "nltk": types.SimpleNamespace(download=lambda *a, **k: True),
             "IPython": types.SimpleNamespace(get_ipython=lambda: None, version_info=(8, 24)), "IPython.display": types.SimpleNamespace(Markdown=str, display=QUIET, Image=str)}
    for name, module in fakes.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(probes, "fetch_ifeval_checkers", lambda folder: folder)
    monkeypatch.setattr(probes, "load_ifeval_registry", lambda folder: {"x": Checker})
    monkeypatch.setattr("a1.language_core.stream_subset", fake_stream)
    import importlib.metadata as metadata
    monkeypatch.setattr(metadata, "version", lambda package: "0")

    space = {"display": QUIET}

    class Done:
        def __init__(self, code):
            self.code = code

        def poll(self):
            return self.code

        def terminate(self):
            pass

    def popen(command, **kwargs):
        payload = json.load(open(command[-1]))
        started.append((payload["job"]["id"], kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        if payload["job"]["id"] in fail:
            return Done(1)
        run_fake_job(engine.Context(**payload["context"]), payload["job"])
        return Done(0)
    fake_subprocess = types.SimpleNamespace(
        run=lambda command, **k: types.SimpleNamespace(returncode=0, stdout="Tesla T4, 15360 MiB\nTesla T4, 15360 MiB\n"), Popen=popen, STDOUT=-2)
    for text in glue():
        text = text.replace("/kaggle/", f"{tmp}/kaggle/")
        if text.startswith("GROUPS"):
            text += f"\nGROUPS = {groups!r}\nSESSION_HOURS = {hours}"
        text = text.replace("import os, subprocess, time", "import os, time")
        space["subprocess"] = fake_subprocess
        text = text.replace("time.sleep(seconds)", "None").replace("sleep=nap", "sleep=lambda s: nap(0)").replace("find_dirs(name,", f"find_dirs(name, ('{tmp}/kaggle/input',),")
        exec(compile(text, "cell", "exec"), space)
    return space, started


ALL = ["gate_1.5b", "confidence", "robustness", "ablations", "student_3b", "language", "quantization"]


def test_dry_run_of_the_real_notebook_cells_and_resume(inputs, monkeypatch):
    first = inputs["tmp"] / "s1"
    (first / "kaggle").mkdir(parents=True)
    shutil.copytree(inputs["tmp"] / "input", first / "kaggle/input")
    for name in ("HF_HOME", "NLTK_DATA", "TOKENIZERS_PARALLELISM", "HF_TOKEN"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = tree_snapshot(first / "kaggle/input")
    broken = "train-1.5b-X2_no_tools-seed42"
    space, started = execute_notebook(inputs, monkeypatch, first, ALL, fail=(broken,))
    out = first / "kaggle/working/followup_no_api"
    assert not space["UNAVAILABLE"], space["UNAVAILABLE"]
    assert tree_snapshot(first / "kaggle/input") == before                                  # inputs are read-only
    ids = [i for i, _ in started]
    assert len(ids) == len(set(ids)) and {g for _, g in started} == {"0", "1"}
    # a failed job is reported, blocks only its dependants, and nothing else
    status = space["STATUS"]
    assert status["failed"] == [broken]
    assert set(status["waiting for an earlier job"]) == {"eval-1.5b-X2_no_tools-seed42-dev883", "train-1.5b-X5_staged-seed42", "eval-1.5b-X5_staged-seed42-dev883"}
    assert sum(map(len, status.values())) == len(space["JOBS"])
    # what the arms trained on
    data = {p.name: read_jsonl(p) for p in (out / "work/data").glob("*.jsonl")}
    layers = lambda name: {e["layer"] for e in data[name]}                                  # noqa: E731
    assert layers("X2_no_tools_train.jsonl") == {"language_core"} and layers("X5_staged_train.jsonl") == {"tool_trajectory"}
    language = {a: [e["id"] for e in data[f"{a}_train.jsonl"] if e["layer"] == "language_core"] for a in ("L0", "L1", "L2", "L3")}
    assert [len(v) for v in language.values()] == [0, 1, 4, 8] and set(language["L1"]) <= set(language["L2"]) <= set(language["L3"])
    assert {e["source"]["subset"] for e in data["C1_train.jsonl"] if e["layer"] == "language_core"} == {"smol-constraints"}
    config = lambda arm, root="runs": json.loads((out / root / arm / "seed_123" / "config.json").read_text())["config"]      # noqa: E731
    assert config("X3_weighting_only")["followup"]["loss"]["weights"]["final"] == 2.0 and config("X3_selection_only")["followup"]["loss"] == "uniform"
    assert config("X5_staged")["followup"]["initial_adapter_sha256"] == X.sha256_file(out / "runs/X2_no_tools/seed_123/adapter_final/adapter_model.safetensors")
    assert config("A1", "runs_3b")["training"]["student"].endswith("3B-Instruct") and config("A1", "runs_3b")["training"]["micro_batch"] == 1
    assert not X.training_parity_diffs(config("X1_no_domain")["training"], X.training_config(inputs["cfg"], 123))      # same recipe as A1
    # results and report
    result = json.loads((out / "followup_results.json").read_text())
    assert result["diagnosis"]["A1"]["seeds"]["42"]["unanswered"] == 1 and result["diagnosis"]["A1"]["seeds"]["42"]["had_correct_result"] == 1
    assert result["diagnosis"]["A1"]["seeds"]["42"]["patterns"] == {"repeats the same call": 1}
    assert len(result["families"]["gate_1.5b"]["comparisons"]) == 8 and result["quantization"] and result["calibration"]["B2"]
    assert result["robustness"]["A0_fewshot"] and result["probes"]["L3"]["42"]["squad_em"] == 1.0
    report = (out / "FOLLOWUP_REPORT.md").read_text()
    assert broken in report and "Gate not passed" in report and "outperforms" not in report
    assert {p.name for p in (out / "figures").iterdir()} == {"effects.png", "language_sweep.png", "risk_coverage.png"}
    # sealed test: only the logged fingerprint read
    log = [json.loads(line) for line in open(out / "work/export/SEALED_ACCESS_LOG.jsonl")]
    assert {e["purpose"] for e in log} == {"exclusion_fingerprints_only"}
    import zipfile
    names = zipfile.ZipFile(first / "kaggle/working/followup_results.zip").namelist()
    assert "FOLLOWUP_REPORT.md" in names and not [n for n in names if n.endswith(".safetensors") or n.startswith("work/data/")]

    # ---- next session: only the failed job and its dependants run; the finished language pool needs no stream ----
    second = inputs["tmp"] / "s2"
    shutil.copytree(first / "kaggle/input", second / "kaggle/input")
    shutil.copytree(out, second / "kaggle/input/followup/followup_no_api")
    space, started = execute_notebook(inputs, monkeypatch, second, ALL)
    assert {i for i, _ in started} == {broken, *status["waiting for an earlier job"]}
    assert set(space["STATUS"]) == {"already done", "finished"}
    log = second / "kaggle/working/followup_no_api/work/export/SEALED_ACCESS_LOG.jsonl"
    assert len(log.read_text().splitlines()) == 1                                            # no second read


def context(inputs, deadline=1e12):
    cfg = {**inputs["cfg"], **small_config()}
    return engine.Context(cfg, inputs["a1"]["root"], inputs["b2"], inputs["tmp"] / "out", deadline, inputs["tmp"] / "cache")


def test_input_check_finds_problems(inputs):
    ctx = context(inputs)
    assert engine.check_inputs(ctx, SEEDS) == []
    data = inputs["b2"] / "work/data/b2_train.jsonl"
    data.write_text(data.read_text() + data.read_text().splitlines()[0] + "\n")
    assert engine.check_inputs(ctx, SEEDS) == ["b2_train.jsonl differs from the B2 manifest"]
    os.remove(ctx.adapter("B2", 42, "1.5b") / "adapter_model.safetensors")
    assert len(engine.check_inputs(ctx, SEEDS)) == 1 and "missing file" in engine.check_inputs(ctx, SEEDS)[0]


def test_training_pauses_with_the_session_time_left_and_the_same_identity(inputs):
    seen = []

    def paused(settings, train, val, out_dir, digest, token, log):
        seen.append((settings["time_budget_s"], digest))
        return {"status": "paused_time_budget"}
    job = engine.make_job("train", "X3_weighting_only", 42)
    for left in (2000, 5000):
        with pytest.raises(engine.Paused):
            engine.run_train(context(inputs, deadline=left + engine.SAFETY_S), job, QUIET, train_fn=paused, now=lambda: 0)
    assert [s for s, _ in seen] == [2000, 5000] and seen[0][1] == seen[1][1]                # budget changes, run identity does not
    with pytest.raises(engine.Paused):
        engine.run_train(context(inputs, deadline=0), job, QUIET, train_fn=paused)
    assert not engine.is_done(context(inputs), job)


def test_evaluation_pauses_after_a_saved_chunk_and_resumes(inputs):
    load, _ = make_fakes()
    job = engine.make_job("eval", "B1_full", 42, preset="dev883")
    with pytest.raises(engine.Paused):
        engine.run_eval(context(inputs, deadline=0), job, QUIET, load, generator)
    ctx = context(inputs)
    chunks = ctx.eval_dir("B1_full", 42, "1.5b", "dev883") / "chunks"
    assert len(list(chunks.iterdir())) == 1 and not engine.is_done(ctx, job)
    engine.run_eval(ctx, job, QUIET, load, generator)
    assert engine.is_done(ctx, job)


def test_queue_near_the_deadline_starts_nothing(inputs):
    ctx = context(inputs, deadline=engine.SAFETY_S + 100)
    jobs = engine.build_jobs(["gate_1.5b"], SEEDS)
    status = engine.run_queue(ctx, jobs, [0, 1], lambda *_: pytest.fail("started"), QUIET, sleep=QUIET, now=lambda: 0)
    assert status == {"next session": [j["id"] for j in jobs]}


def test_unavailable_data_removes_the_arm_and_its_dependants():
    ids = [j["id"] for j in engine.build_jobs(["ablations"], [42], unavailable=("X2_no_tools",))]
    assert not [i for i in ids if "X2" in i or "X5" in i] and [i for i in ids if "X1" in i]
    with pytest.raises(ValueError):
        engine.build_jobs(["typo"], [42])


def test_x4_replay_keeps_rejected_trajectories_and_never_calls_the_teacher(inputs):
    from a1.teacher import CachedChat
    records = [inputs["a1"]["train_by_id"][i] for i in inputs["a1"]["pool"]][:4]

    def script(request):
        response = teacher_script(request)
        if response["content"].endswith("20%") and "train 1" in request["messages"][1]["content"]:
            response["content"] = "FINAL ANSWER: 35%"
        return response
    rows, report = arms.replay_unfiltered(records, script, "m", {}, 3)
    assert report["examples"] == 3 and report["unverified"] == sum("train 1" in inputs["a1"]["train_by_id"][r["id"]]["question"] for r in rows)

    def offline(_):
        raise RuntimeError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        arms.replay_unfiltered(records, CachedChat(offline, str(inputs["tmp"] / "c/none.jsonl"), max_retries=1), "m", {}, 3)


def test_confidence_uses_the_final_message_only(inputs):
    ctx = context(inputs)
    engine.run_calibrate(ctx, engine.make_job("calibrate", "B2", 42), QUIET, scorer=lambda m, t: {"too_long": False, "turn_nlls": [9.0, 0.0]})
    rows = read_jsonl(ctx.run_dir("B2", 42, "1.5b") / "calibration" / "confidence.jsonl")
    assert {r["confidence"] for r in rows if r["answered"]} == {1.0} and [r["confidence"] for r in rows if not r["answered"]] == [None]
    assert b2_select.macro_turn_nll([1.0, 3.0], [0, 1])[1] == [1.0, 3.0]                     # last entry = final message
