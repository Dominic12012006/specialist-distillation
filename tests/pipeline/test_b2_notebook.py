"""Static verification of notebooks/B2_SMARTAD_COMPLETE.ipynb (no notebook code is ever executed)."""
import ast
import hashlib
import importlib
import inspect
import io
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "notebooks" / "B2_SMARTAD_COMPLETE.ipynb"
CONFIG = yaml.safe_load((ROOT / "configs" / "b2.yaml").read_text())
A1_CONFIG = yaml.safe_load((ROOT / "configs" / "a1_final.yaml").read_text())

# The previous notebooks must stay exactly as they were executed. (Pinned SHA-256; update ONLY if you deliberately regenerate them.)
FROZEN = {"A1_FINAL_COMPLETE.ipynb": "a91809824225ac22dee92597ee3991e9c99d76a63d1f2bcfc3223cf19181f209",
          "A1_complete_kaggle.ipynb": "11683058a9f9bb48893b2e651b963c5ff61e39b3d97318865714662994b49157"}


@pytest.fixture(scope="module")
def nb():
    return json.loads(NB_PATH.read_text())


def source(cell):
    return "".join(cell["source"])


def code_cells(nb):
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def writefile_target(cell):
    first = source(cell).split("\n", 1)[0]
    return first.split(None, 1)[1].strip() if first.startswith("%%writefile") else None


def glue(nb):
    return "\n".join(source(c) for c in code_cells(nb) if not writefile_target(c))


def test_previous_notebooks_are_untouched():
    for name, digest in FROZEN.items():
        assert hashlib.sha256((ROOT / "notebooks" / name).read_bytes()).hexdigest() == digest, f"{name} was modified"


def test_json_structure_and_clean_outputs(nb):
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in nb["cells"]:
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


def test_every_code_cell_parses(nb):
    for index, cell in enumerate(code_cells(nb)):
        text, target = source(cell), writefile_target(cell)
        if target:
            text = text.split("\n", 1)[1]
            if target.endswith(".yaml"):
                yaml.safe_load(text)
                continue
        ast.parse(text, filename=f"cell-{index}")


def test_embedded_sources_are_synchronized_and_complete(nb):
    embedded = {writefile_target(c).replace("/kaggle/working/b2_project/", ""): source(c).split("\n", 1)[1] for c in code_cells(nb) if writefile_target(c)}
    for relative, body in embedded.items():
        assert body.strip() == (ROOT / relative).read_text().strip(), f"{relative} is stale: run scripts/build_b2_notebook.py"
    for module in (ROOT / "a1").glob("*.py"):
        assert f"a1/{module.name}" in embedded, f"a1/{module.name} missing"
    for required in ("a1/b2_segments.py", "a1/b2_candidates.py", "a1/b2_select.py", "a1/b2_data.py", "a1/b2_train.py", "a1/b2_flow.py",
                     "a1/teacher.py", "a1/verify_traj.py", "a1/train.py", "a1/experiments.py", "configs/b2.yaml",
                     "domain/finqa/tools/calculate.py", "domain/finqa/verification/answer_verifier.py"):
        assert required in embedded
    assert "configs/a1_final.yaml" not in embedded


def test_no_undefined_names_across_cells(nb):
    pyflakes_api = pytest.importorskip("pyflakes.api")
    from pyflakes.reporter import Reporter
    out, err = io.StringIO(), io.StringIO()
    pyflakes_api.check(glue(nb), "b2_concat.py", Reporter(out, err))
    problems = [l for l in out.getvalue().splitlines() if "undefined name" in l or "referenced before assignment" in l]
    assert not problems, "\n".join(problems)


def test_no_secrets_and_secrets_never_logged(nb):
    blob = "\n".join(source(c) for c in nb["cells"])
    for pattern in (r"hf_[A-Za-z0-9]{20,}", r"gsk_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9_\-]{20,}", r"AKIA[0-9A-Z]{16}",
                    r"(?i)(api_key|token|secret)\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]"):
        assert not re.search(pattern, blob), pattern
    assert "UserSecretsClient" in blob and "TEACHER_API_KEY_OPENROUTER" in blob and "TEACHER_BASE_URL_OR" in blob
    code_only = re.sub(r"\"[^\"\n]*\"|'[^'\n]*'", '""', blob)
    code_only = code_only.replace("bool(HF_TOKEN)", "").replace("bool(TEACHER_API_KEY)", "")
    code_only = re.sub(r"\bif (HF_TOKEN|TEACHER_API_KEY)\b", "", code_only)
    assert not re.search(r"(json\.dumps?|write_json|write_text|log|print)\([^)\n]*\b(HF_TOKEN|TEACHER_API_KEY)\b[^)\n]*\)", code_only)
    assert not re.search(r"\{(HF_TOKEN|TEACHER_API_KEY)[!:}]", blob)


def test_configuration_cell_is_first_and_gpu_gate_is_phase_aware(nb):
    cells = code_cells(nb)
    config = source(cells[0])
    for flag in ("PHASES", "SEEDS_TO_RUN", "EVAL_PRESET", "EVAL_A1_ON_SAME_QUESTIONS", "RUN_TEACHER_GENERATION", "ALLOW_INCOMPLETE_CANDIDATES",
                 "A1_INPUT_OVERRIDE", "SESSION_BUDGET_HOURS", "CFG_OVERRIDES"):
        assert re.search(rf"^{flag} = ", config, re.M), flag
    assert re.search(r'^PHASES = \["candidates", "nll", "assemble", "train", "eval", "analysis"\]', config, re.M)
    assert re.search(r"^SEEDS_TO_RUN = \[42, 123, 456\]", config, re.M) and re.search(r'^EVAL_PRESET = "dev883"', config, re.M)
    assert re.search(r"^ALLOW_INCOMPLETE_CANDIDATES = False", config, re.M) and re.search(r"^EVAL_A1_ON_SAME_QUESTIONS = True", config, re.M)
    gate = source(cells[1])
    assert "/kaggle/working" in gate and "nvidia-smi" in gate and "raise RuntimeError" in gate
    assert 'GPU_PHASES = {"nll", "train", "eval"}' in gate and "NEEDS_GPU" in gate and "CPU-only" in gate
    assert next(i for i, c in enumerate(cells) if writefile_target(c)) > 1          # the gate runs before any source is written


def test_sections_are_in_execution_order(nb):
    markers = ["# B2 — SmartAD-style baseline", "## Configuration", "## Environment part 1", "## Embedded project sources", "## Environment part 2",
               "## 1. Locate and validate the A1 output", "## 2. Candidate sampling", "## 3. Student-aware selection", "## 4. B2 dataset assembly",
               "## 5. B2 training", "## 6. Evaluation on all 883", "## 7. Analysis and report", "## 8. Acceptance checks"]
    positions = []
    for marker in markers:
        hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and marker in source(c)]
        assert hits, marker
        positions.append(hits[0])
    assert positions == sorted(positions)
    text = glue(nb)
    order = ["locate_a1_output(", "validate_a1_output(", "sample_candidates(", "candidate_pool(", "score_candidates(", "select_lowest_nll(",
             "assemble_b2_examples(", "check_b2_examples(", "selfcheck_weighted_loss(", "run_train_b2(", "run_eval_adapter(", "analyze_family(", "render_b2_report("]
    indices = [text.index(token) for token in order]
    assert indices == sorted(indices), "stage calls are out of order"


def test_validation_precedes_every_expensive_operation(nb):
    text = glue(nb)
    validation_at = text.index("validate_a1_output(")
    for expensive in ("sample_candidates(", "make_openai_chat_fn(", "load_for_eval(", "run_train_b2(", "run_eval_adapter(", "torch_scorer("):
        assert text.index(expensive) > validation_at, expensive
    assert 'raise RuntimeError("A1 output validation FAILED' in text


def test_each_expensive_stage_is_gated_by_its_phase(nb):
    text = glue(nb)
    for phase, call in (("candidates", "sample_candidates("), ("nll", "score_candidates("), ("assemble", "assemble_b2_examples("),
                        ("train", "run_train_b2("), ("eval", "run_eval_adapter(")):
        before = text[:text.index(call)]
        assert before.rfind(f'if "{phase}" in PHASES') > before.rfind("\n\n\n") - 10_000 and f'if "{phase}" in PHASES' in before


def test_config_references_exist_and_match_a1(nb):
    text = glue(nb)
    for module in ("b2_flow", "b2_data", "runner", "experiments"):     # modules B2 executes that take the TOP-LEVEL config (pipeline.assemble_stage is A1-only)
        text += (ROOT / "a1" / f"{module}.py").read_text()
    for chain in set(re.findall(r'\bcfg(?:\["[A-Za-z0-9_\-]+"\])+', text)):
        node = CONFIG
        for key in re.findall(r'\["([A-Za-z0-9_\-]+)"\]', chain):
            assert isinstance(node, dict) and key in node, f"{chain} missing from configs/b2.yaml"
            node = node[key]
    # b2_train's `cfg` is the TRAINING sub-config (as in a1.train.train): every key it reads must exist in the training recipe
    training_keys = set(CONFIG["training"]) | {"student", "seed", "max_seq_len"}
    used = set(re.findall(r'\bcfg\["([A-Za-z0-9_\-]+)"\]', (ROOT / "a1" / "b2_train.py").read_text()))
    assert used <= training_keys, used - training_keys
    for section in ("training", "student", "finqa"):
        assert CONFIG[section] == A1_CONFIG[section], f"{section} must be identical to A1's"
    assert {k: v for k, v in CONFIG["evaluation"].items() if k != "default_preset"} == {k: v for k, v in A1_CONFIG["evaluation"].items() if k != "default_preset"}
    b2 = CONFIG["b2"]
    assert b2["k"] == 10 and b2["reuse_a1_trajectory_as_candidate"] is True and b2["segment_weights"] == {"reason": 1.0, "action": 1.5, "final": 2.0}
    assert b2["weight_layers"] == ["tool_trajectory"] and b2["loss_normalisation"] == "batch_weighted_token_mean"
    assert b2["candidate_request_params"]["temperature"] == 1.0 and b2["allow_incomplete_candidates"] is False
    assert CONFIG["evaluation"]["presets"]["dev883"]["size"] is None and CONFIG["evaluation"]["default_preset"] == "dev883"
    assert CONFIG["teacher"]["model"] == A1_CONFIG["teacher"]["model"] and CONFIG["sealed_test"]["run"] is False


def test_calls_into_the_project_bind_to_real_signatures(nb):
    tree = ast.parse(glue(nb))
    aliases = {"P": importlib.import_module("a1.pipeline"), "X": importlib.import_module("a1.experiments"), "S": importlib.import_module("a1.stats"),
               "B": importlib.import_module("a1.b2_flow"), "R": importlib.import_module("a1.runner")}
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("a1", "domain"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name}"
                imported[alias.asname or alias.name] = getattr(module, alias.name)
    checked = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases:
            assert hasattr(aliases[node.value.id], node.attr), f"{node.value.id}.{node.attr}"
        if not isinstance(node, ast.Call):
            continue
        target = None
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id in aliases:
            target = getattr(aliases[node.func.value.id], node.func.attr)
        elif isinstance(node.func, ast.Name) and node.func.id in imported:
            target = imported[node.func.id]
        if target is None or not callable(target) or any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue
        try:
            inspect.signature(target).bind(*[None] * len(node.args), **{k.arg: None for k in node.keywords})
        except TypeError as exc:
            raise AssertionError(f"line {node.lineno}: {ast.unparse(node.func)} does not match its signature: {exc}")
        checked += 1
    assert checked >= 40, f"only {checked} calls checked"


def test_the_sealed_test_split_is_never_touched(nb):
    text = glue(nb)
    for forbidden in ("sealed_test", "read_sealed", "SEALED_ACCESS_LOG", "load_guards", "finqa_audit_stage", "processed/sealed", "test.jsonl"):
        assert forbidden not in text, forbidden
    for module in ROOT.glob("a1/b2_*.py"):
        body = module.read_text()
        assert "sealed_test" not in body and "read_sealed" not in body and "test.jsonl" not in body, module.name


def test_inputs_are_read_only_and_outputs_go_to_a_separate_b2_directory(nb):
    text = glue(nb)
    assert 'OUT = "/kaggle/working/b2_smartad"' in text and 'A1_ROOT = locate_a1_output(' in text
    # nothing is written below A1_ROOT (the attached input): every write target starts from OUT / WORK / B2_RUNS / FIG / data_dir
    for match in re.finditer(r"(open|write_json|write_text|write_jsonl|os\.makedirs|shutil\.copy2?)\(([^)\n]*)\)", text):
        arguments = match.group(2)
        if "A1_ROOT" in arguments and not re.search(r'"r"|\bread|open\(f"\{A1_ROOT\}[^"]*"\)|json\.load|yaml\.safe_load|os\.path\.exists', text[max(0, match.start() - 40):match.end() + 40]):
            raise AssertionError(f"possible write into the A1 input: {match.group(0)}")
    for token in ("restore_prior_b2", "mirror_a1_records", "locate_prior_b2_output", "audit_parity", "ThreadSafeCachedChat", "_shareable.zip", "acceptance_checks.json"):
        assert token in text, token


def test_candidate_design_matches_the_decisions(nb):
    text = glue(nb)
    assert "range(1, K)" in text and "candidate_pool(a1_traj, rows, QUESTION_IDS, K)" in text      # k=0 is A1's trajectory; k=1..K-1 are new
    assert "ALLOW_INCOMPLETE_CANDIDATES" in text and "Later phases refuse to select from a partial pool" in text
    assert "weighted=is_tool" in text and 'assert r["labels"] == a1_mask["labels"]' in text
    md = "\n".join(source(c) for c in nb["cells"] if c["cell_type"] == "markdown")
    for phrase in ("K = 10", "whole last assistant message", "tool trajectories only", "all-ones weights reproduce A1's loss exactly", "dev883"):
        assert phrase in md, phrase


def test_runtime_corrections_after_the_kaggle_run(nb):
    """Each assertion pins one correction listed in docs/B2_EXECUTION_NOTES.md."""
    text = glue(nb)
    assert 'cache_report["ok"]' not in text and text.count('CACHE_AUDIT["ok"]') == 2          # duplicates warn, corruption stops
    assert CONFIG["environment"]["min_free_disk_gb"] <= 19                                    # Kaggle offers ~20 GB
    assert "TEACHER_KEY_SECRET_NAME" in text and "describe_api_error(exc, [TEACHER_API_KEY])" in text
    assert 'if count}' in text and "has no effect in this run" in text                        # an empty 'reason' segment is legal
    assert text.index("B2_FINAL_REPORT.md") < text.index("zipfile.ZipFile(") < text.index("assert not FAILED_CHECKS")
    assert text.index('"acceptance_checks.json"') < text.index("render_b2_report(")


def test_executed_notebook_is_preserved_byte_for_byte():
    digest = hashlib.sha256((ROOT / "notebooks" / "B2_SMARTAD_KAGGLE_EXECUTED.ipynb").read_bytes()).hexdigest()
    assert digest == "55a745b6b9ff16b6f75fef19b1ed03620269e4032aa82326077c822d0ad4bdd8"
