"""Static verification of the Kaggle notebooks (no notebook code is ever executed).

* ``A1_FINAL_COMPLETE.ipynb`` is the authoritative notebook: it must be generated from, and stay synchronized with,
  the tested sources, and gets every check below.
* ``A1_complete_kaggle.ipynb`` is the pilot notebook AS EXECUTED on Kaggle. It is frozen on purpose (its embedded
  sources are the pilot-era sources), so only the checks that stay meaningful for a frozen artifact apply to it.
"""
import ast
import importlib
import inspect
import io
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
FINAL = ROOT / "notebooks" / "A1_FINAL_COMPLETE.ipynb"
LEGACY = ROOT / "notebooks" / "A1_complete_kaggle.ipynb"
FINAL_CONFIG = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())
PILOT_CONFIG = yaml.safe_load((ROOT / "configs" / "a1.yaml").read_text())


def load(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def nb():
    return load(FINAL)


@pytest.fixture(scope="module", params=["final", "legacy"])
def either(request):
    return load(FINAL if request.param == "final" else LEGACY)


def source(cell):
    return "".join(cell["source"])


def code_cells(notebook):
    return [c for c in notebook["cells"] if c["cell_type"] == "code"]


def writefile_target(cell):
    first = source(cell).split("\n", 1)[0]
    return first.split(None, 1)[1].strip() if first.startswith("%%writefile") else None


def glue_text(notebook):
    return "\n".join(source(c) for c in code_cells(notebook) if not writefile_target(c))


# --------------------------------------------------------------------------- checks for both notebooks
def test_json_structure_and_clean_outputs(either):
    assert either["nbformat"] == 4 and either["nbformat_minor"] >= 5
    ids = [c["id"] for c in either["cells"]]
    assert len(ids) == len(set(ids))
    for cell in either["cells"]:
        assert cell["cell_type"] in ("code", "markdown") and isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None      # shipped clean: no fabricated outputs


def test_every_code_cell_is_syntactically_valid(either):
    for index, cell in enumerate(code_cells(either)):
        text = source(cell)
        target = writefile_target(cell)
        if target:
            text = text.split("\n", 1)[1]
            if target.endswith(".yaml"):
                yaml.safe_load(text)
                continue
        ast.parse(text, filename=f"cell-{index}")


def test_no_hardcoded_secrets_and_secrets_never_printed(either):
    blob = "\n".join(source(c) for c in either["cells"])
    for pattern in (r"hf_[A-Za-z0-9]{20,}", r"gsk_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9_\-]{20,}", r"AKIA[0-9A-Z]{16}",
                    r"(?i)(api_key|token|secret)\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]"):
        assert not re.search(pattern, blob), pattern
    assert "UserSecretsClient" in blob
    assert not re.search(r"print\(\s*(HF_TOKEN|TEACHER_API_KEY)\s*[,)]", blob)
    assert not re.search(r"\{(HF_TOKEN|TEACHER_API_KEY)[!:}]", blob)
    # secret VARIABLES must never be passed to a logging/writing sink. String literals are blanked first so a message that merely
    # names the variable ("TEACHER_API_KEY missing") is not flagged, while log(TEACHER_API_KEY) or json.dumps({"k": HF_TOKEN}) is.
    code_only = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", '""', blob)
    code_only = code_only.replace("bool(HF_TOKEN)", "").replace("bool(TEACHER_API_KEY)", "")
    code_only = re.sub(r"\bif (HF_TOKEN|TEACHER_API_KEY)\b", "", code_only)          # truthiness test (prints presence only)
    assert not re.search(r"(json\.dumps?|write_json|write_text|log|print)\([^)\n]*\b(HF_TOKEN|TEACHER_API_KEY)\b[^)\n]*\)", code_only)


def test_gpu_gate_is_the_first_code_cell(either):
    cells = code_cells(either)
    gate = source(cells[0])
    assert "/kaggle/working" in gate and "nvidia-smi" in gate and "raise RuntimeError" in gate
    assert next(i for i, c in enumerate(cells) if writefile_target(c)) > 0


def test_repository_modules_never_import_gpu_libraries_at_module_level():
    for module in list((ROOT / "a1").glob("*.py")):
        tree = ast.parse(module.read_text())
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [(node.module or "").split(".")[0]]
            assert not {"torch", "transformers", "peft", "datasets", "openai", "accelerate"} & set(names), module.name


def test_sealed_test_default_flags_keep_it_closed(either):
    flags = "\n".join(source(c) for c in code_cells(either))
    assert re.search(r"^RUN_SEALED_TEST = False", flags, re.M) and re.search(r"^FREEZE_NOW = False", flags, re.M)
    assert PILOT_CONFIG["sealed_test"]["run"] is False and FINAL_CONFIG["sealed_test"]["run"] is False


# --------------------------------------------------------------------------- FINAL notebook only
def test_final_embeds_every_module_and_is_synchronized_with_the_repository(nb):
    embedded = {}
    for cell in code_cells(nb):
        target = writefile_target(cell)
        if target:
            embedded[target.replace("/kaggle/working/a1_project/", "")] = source(cell).split("\n", 1)[1]
    for relative, body in embedded.items():
        assert body.strip() == (ROOT / relative).read_text().strip(), f"{relative} is stale: run scripts/build_a1_final_notebook.py"
    # B2's modules (a1/b2_*.py) were added AFTER this notebook was executed and are deliberately not part of it:
    # the A1 notebook stays frozen as executed. Every other module must be embedded.
    for module in (ROOT / "a1").glob("*.py"):
        if not module.name.startswith("b2_"):
            assert f"a1/{module.name}" in embedded, f"a1/{module.name} missing from the notebook"
    for required in ("a1/runner.py", "a1/experiments.py", "a1/stats.py", "a1/fewshot.py", "a1/report.py", "a1/b1_verify.py",
                     "domain/finqa/tools/calculate.py", "domain/finqa/verification/answer_verifier.py", "configs/a1_final.yaml"):
        assert required in embedded
    # the embedded harness is the corrected one
    assert "def calc_result_matches_gold" in embedded["a1/eval_harness.py"] and "FAILURE_CATEGORIES" in embedded["a1/eval_harness.py"]


def test_final_no_undefined_names_across_cells_in_execution_order(nb):
    pyflakes_api = pytest.importorskip("pyflakes.api")
    from pyflakes.reporter import Reporter

    script = "\n\n".join(source(c) for c in code_cells(nb) if not writefile_target(c))
    out, err = io.StringIO(), io.StringIO()
    pyflakes_api.check(script, "notebook_concat.py", Reporter(out, err))
    problems = [l for l in out.getvalue().splitlines() if "undefined name" in l or "referenced before assignment" in l]
    assert not problems, "\n".join(problems)


def test_final_section_order_and_required_sections(nb):
    markers = ["## 1. Scope and methodology", "## 2. Environment setup (part 1", "## Embedded project sources", "## EXPERIMENT CONFIGURATION",
               "## 2. Environment setup (part 2", "## 3. Dataset preparation", "## 4. Dataset audits", "## 5. Tool and verifier validation",
               "## 6. Teacher data preparation", "## 7. Dataset assembly", "## 8. A0 baselines", "## 9. A1 training", "## 10. B1 training",
               "## 11. Evaluation of the trained arms", "## 12. Statistical analysis", "## 13. Experiment comparison",
               "## 14. Artifact preservation", "## 15. Final research report", "## 16. Final freeze"]
    positions = []
    for marker in markers:
        hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and marker in source(c)]
        assert hits, marker
        positions.append(hits[0])
    assert positions == sorted(positions)


def _cfg_paths_used(text):
    return {tuple(re.findall(r'\["([A-Za-z0-9_\-]+)"\]', chain)) for chain in re.findall(r'\bcfg(?:\["[A-Za-z0-9_\-]+"\])+', text)}


def test_final_every_config_reference_exists(nb):
    text = glue_text(nb)
    for name in ("pipeline", "runner", "experiments"):
        text += (ROOT / "a1" / f"{name}.py").read_text()
    for path in _cfg_paths_used(text):
        node = FINAL_CONFIG
        for key in path:
            assert isinstance(node, dict) and key in node, f"cfg{list(path)} missing from configs/a1_final.yaml"
            node = node[key]
    required_training = {"epochs", "micro_batch", "grad_accum", "lr", "weight_decay", "warmup_ratio", "max_grad_norm", "eval_every",
                         "save_every", "keep_last", "time_budget_s", "lora"}
    assert required_training <= set(FINAL_CONFIG["training"])
    assert {"base_url", "model", "request_params", "extra_body", "max_questions", "max_requests", "max_turns", "min_interval_s",
            "stop_after_verified", "max_wall_s", "min_verified_for_full_run"} <= set(FINAL_CONFIG["teacher"])
    assert {"subset_seed", "default_preset", "presets", "max_turns", "max_new_tokens", "batch_size", "chunk_size"} <= set(FINAL_CONFIG["evaluation"])
    assert {"pilot24", "dev200", "dev883"} == set(FINAL_CONFIG["evaluation"]["presets"])
    assert FINAL_CONFIG["experiment"]["training_seeds"] == [42, 123, 456]


def test_final_calls_into_the_project_bind_to_real_signatures(nb):
    script = glue_text(nb)
    tree = ast.parse(script)
    pipeline = importlib.import_module("a1.pipeline")
    aliases = {"P": pipeline, "X": importlib.import_module("a1.experiments"), "R": importlib.import_module("a1.runner"),
               "S": importlib.import_module("a1.stats")}
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("a1", "domain"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name} does not exist"
                imported[alias.asname or alias.name] = getattr(module, alias.name)
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            assert hasattr(aliases[node.value.id], node.attr), f"{node.value.id}.{node.attr} does not exist"
        if not isinstance(node, ast.Call):
            continue
        target = None
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases:
            target = getattr(aliases[node.func.value.id], node.func.attr)
        elif isinstance(node.func, ast.Name) and node.func.id in imported:
            target = imported[node.func.id]
        if target is None or not callable(target):
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        try:
            inspect.signature(target).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})
        except TypeError as exc:
            raise AssertionError(f"line {node.lineno}: {ast.unparse(node.func)} does not match its signature: {exc}")
        checked += 1
    assert checked >= 40, f"only {checked} calls were checked"


def test_final_sealed_split_is_reachable_only_through_the_logged_reader(nb):
    glue = glue_text(nb)
    assert 'paths["sealed_test"]' not in glue and "sealed/test.jsonl" not in glue
    assert 'P.read_sealed(paths, "final_evaluation", freeze_verified=True)' in glue
    assert "P.check_freeze_multi(" in glue and "SEALED_CONFIRMATION" in glue
    # in the library only read_sealed (and path construction) may touch the sealed path
    for module in (ROOT / "a1").glob("*.py"):
        text = module.read_text()
        if module.name == "pipeline.py":
            reads = [l for l in text.splitlines() if 'paths["sealed_test"]' in l]
            assert len(reads) == 2, reads            # make_paths (assignment) + read_sealed (the single reader)
        else:
            assert 'paths["sealed_test"]' not in text, module.name


def test_final_has_every_required_experiment_stage(nb):
    glue = glue_text(nb)
    for needle in ("P.finqa_audit_stage", "P.fino1_stage", "P.language_stage", "P.teacher_stage", "P.assemble_stage", "verify_b1_dataset",
                   "verify_cache", "select_fewshot", "R.run_train", "R.run_eval", "X.audit_parity", "X.collect_results", "X.analyze",
                   "render_final_report", "P.write_freeze_multi", "P.check_freeze_multi", "P.audit_sealed_log", "SessionClock",
                   "assert_mask_invariants", "zipfile.ZipFile"):
        assert needle in glue, needle
    for flag in ("ARMS_TO_RUN", "SEEDS_TO_RUN", "EVAL_PRESET", "SESSION_BUDGET_HOURS", "RUN_TEACHER_GENERATION", "FINAL_SELECTION"):
        assert re.search(rf"^{flag} = ", glue, re.M), flag
    assert '"pilot24"' in glue and '"dev200"' in glue and '"dev883"' in glue


def test_final_resource_checks_and_secret_aliases(nb):
    glue = glue_text(nb)
    assert "min_free_disk_gb" in glue and "min_gpu_memory_gb" in glue and "MemTotal" in glue
    for alias in ("TEACHER_API_KEY_OPENROUTER", "TEACHER_BASE_URL_OR", "HF_TOKEN"):
        assert alias in glue
    # retry/Retry-After handling lives in a1/teacher.py and is covered by test_teacher_provenance.py
    assert "_retry_after_seconds" in (ROOT / "a1" / "teacher.py").read_text()


def test_final_default_seed_matrix_and_pins(nb):
    glue = glue_text(nb)
    assert re.search(r"^SEEDS_TO_RUN = \[42, 123, 456\]", glue, re.M)
    assert re.search(r'^ARMS_TO_RUN = \["A0_zeroshot", "A0_fewshot", "A1", "B1_size_matched", "B1_full"\]', glue, re.M)
    pins = FINAL_CONFIG["environment"]["pip_pins"]
    assert pins["transformers"] == "4.57.6" and pins["peft"] == "0.18.1"
    assert all(v[0].isdigit() or v.startswith(">=") for v in pins.values())


def test_single_source_of_truth_for_tool_protocol():
    protocol_text = (ROOT / "a1" / "protocol.py").read_text()
    assert "SYSTEM_PROMPT = (" in protocol_text and "TOOL_SCHEMAS = [" in protocol_text
    for name in ("assemble.py", "eval_harness.py"):
        text = (ROOT / "a1" / name).read_text()
        assert "from a1.protocol import" in text and "SYSTEM_PROMPT" in text and "TOOL_SCHEMAS" in text
        assert "You are a financial analysis assistant. You answer" not in text
    # the teacher deliberately keeps a frozen copy (cache validity); it must still use the shared system prompt
    teacher = (ROOT / "a1" / "teacher.py").read_text()
    assert "from a1.protocol import SYSTEM_PROMPT" in teacher and "TEACHER_TOOL_SCHEMAS" in teacher
    assert "You are a financial analysis assistant. You answer" not in teacher


# --------------------------------------------------------------------------- frozen pilot notebook
def test_legacy_pilot_notebook_is_the_frozen_as_executed_artifact():
    nb_legacy = load(LEGACY)
    glue = glue_text(nb_legacy)
    assert "configs/a1.yaml" in "\n".join(source(c) for c in code_cells(nb_legacy)) and "A1_final" not in glue
    # it embeds the pilot-era harness (before the metric correction): it must not be silently resynchronized
    harness = next(source(c) for c in code_cells(nb_legacy) if (writefile_target(c) or "").endswith("a1/eval_harness.py"))
    assert "def calc_result_matches_gold(" not in harness
