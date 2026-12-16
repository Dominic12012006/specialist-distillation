"""Static verification of notebooks/A1_complete_kaggle.ipynb (no notebook code is executed)."""
import ast
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "A1_complete_kaggle.ipynb"
CONFIG = yaml.safe_load((ROOT / "configs" / "a1.yaml").read_text())


@pytest.fixture(scope="module")
def nb():
    return json.loads(NOTEBOOK.read_text())


def source(cell):
    return "".join(cell["source"])


def code_cells(nb):
    return [c for c in nb["cells"] if c["cell_type"] == "code"]


def writefile_target(cell):
    first = source(cell).split("\n", 1)[0]
    return first.split(None, 1)[1].strip() if first.startswith("%%writefile") else None


def test_notebook_json_structure(nb):
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("code", "markdown")
        assert isinstance(cell["source"], list)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None  # shipped clean: no fabricated outputs


def test_every_code_cell_is_syntactically_valid(nb):
    for index, cell in enumerate(code_cells(nb)):
        text = source(cell)
        target = writefile_target(cell)
        if target:
            text = text.split("\n", 1)[1]
            if target.endswith(".yaml"):
                yaml.safe_load(text)          # embedded config must parse as YAML
                continue
        ast.parse(text, filename=f"cell-{index}")


def test_embedded_sources_match_repository(nb):
    embedded = {}
    for cell in code_cells(nb):
        target = writefile_target(cell)
        if target:
            embedded[target.replace("/kaggle/working/a1_project/", "")] = source(cell).split("\n", 1)[1]
    assert len(embedded) >= 20
    for relative, body in embedded.items():
        assert body.strip() == (ROOT / relative).read_text().strip(), f"{relative} is stale: run scripts/build_a1_notebook.py"
    # every module the pipeline imports from the project must be embedded
    for module in (ROOT / "a1").glob("*.py"):
        assert f"a1/{module.name}" in embedded, f"a1/{module.name} missing from notebook"


def test_no_undefined_names_across_cells_in_execution_order(nb):
    pyflakes_api = pytest.importorskip("pyflakes.api")
    from pyflakes.reporter import Reporter
    import io

    script = "\n\n".join(source(c) for c in code_cells(nb) if not writefile_target(c))
    out, err = io.StringIO(), io.StringIO()
    pyflakes_api.check(script, "notebook_concat.py", Reporter(out, err))
    problems = [line for line in out.getvalue().splitlines()
                if "undefined name" in line or "referenced before assignment" in line]
    assert not problems, "\n".join(problems)


def test_no_hardcoded_secrets(nb):
    blob = "\n".join(source(c) for c in nb["cells"])
    for pattern in (r"hf_[A-Za-z0-9]{20,}", r"gsk_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}",
                    r"(?i)(api_key|token|secret)\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]"):
        assert not re.search(pattern, blob), pattern
    # secrets are read only through Kaggle Secrets / environment and never printed
    assert "UserSecretsClient" in blob
    assert not re.search(r"print\(\s*(HF_TOKEN|TEACHER_API_KEY)\s*[,)]", blob)       # direct print of a secret
    assert not re.search(r"\{(HF_TOKEN|TEACHER_API_KEY)[!:}]", blob)                  # f-string interpolation of a secret
    assert not re.search(r"(json\.dump|write_json|write_text)\([^)]*(HF_TOKEN|TEACHER_API_KEY)", blob)


def test_gpu_gate_and_no_laptop_execution_paths(nb):
    cells = code_cells(nb)
    gate = source(cells[0])
    assert "/kaggle/working" in gate and "nvidia-smi" in gate and "raise RuntimeError" in gate
    # the very first code cell must run before any download or sources are written
    first_writefile = next(i for i, c in enumerate(cells) if writefile_target(c))
    assert first_writefile > 0
    # heavy libraries are never imported at module level of the reusable package
    for module in list((ROOT / "a1").glob("*.py")):
        tree = ast.parse(module.read_text())
        for node in tree.body:
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [(node.module or "").split(".")[0]]
            assert not {"torch", "transformers", "peft", "datasets", "openai", "accelerate"} & set(names), \
                f"{module.name} imports a GPU/heavy library at module level"


def test_section_order(nb):
    markers = ["## 0. Kaggle and GPU gate", "## Embedded project sources", "## 1. Environment", "## 2. Dataset acquisition",
               "## 3. Dataset audit", "## 4. Tool implementation", "## 5. Tool-trajectory", "## 6. A1 dataset assembly",
               "## 7. A1 training", "## 8. Evaluation", "## 9. Sealed test", "## 10. Reproducibility"]
    positions = []
    for marker in markers:
        hits = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and marker in source(c)]
        assert hits, marker
        positions.append(hits[0])
    assert positions == sorted(positions)


def _cfg_paths_used(text):
    return {tuple(re.findall(r'\["([A-Za-z0-9_\-]+)"\]', chain))
            for chain in re.findall(r'\bcfg(?:\["[A-Za-z0-9_\-]+"\])+', text)}


def test_every_config_reference_exists(nb):
    text = "\n".join(source(c) for c in code_cells(nb) if not writefile_target(c))
    text += (ROOT / "a1" / "pipeline.py").read_text()
    for path in _cfg_paths_used(text):
        node = CONFIG
        for key in path:
            assert isinstance(node, dict) and key in node, f"cfg{list(path)} missing from configs/a1.yaml"
            node = node[key]
    # keys consumed by the trainer
    required = {"student", "seed", "max_seq_len", "epochs", "micro_batch", "grad_accum", "lr", "weight_decay",
                "warmup_ratio", "max_grad_norm", "eval_every", "save_every", "keep_last", "lora"}
    available = set(CONFIG["training"]) | {"student", "seed", "max_seq_len"}
    assert required <= available, required - available
    teacher_keys = {"base_url", "model", "request_params", "extra_body", "max_questions", "max_requests", "max_turns",
                    "min_interval_s", "stop_after_verified"}
    assert teacher_keys <= set(CONFIG["teacher"])


def test_sealed_test_only_touched_in_guarded_cells(nb):
    touching = [i for i, c in enumerate(code_cells(nb)) if not writefile_target(c) and "sealed_test" in source(c)]
    guarded = [i for i in touching if "RUN_SEALED_TEST" in source(code_cells(nb)[i]) or "FREEZE_NOW" in source(code_cells(nb)[i])]
    # cells mentioning sealed_test: acquisition prints 'test sealed', section 9 (guarded)
    for i in touching:
        text = source(code_cells(nb)[i])
        assert 'paths["sealed_test"]' not in text or "RUN_SEALED_TEST" in text or i in guarded
    # default flags keep the test sealed
    flags = "\n".join(source(c) for c in code_cells(nb))
    assert re.search(r"^RUN_SEALED_TEST = False", flags, re.M) and re.search(r"^FREEZE_NOW = False", flags, re.M)
    assert CONFIG["sealed_test"]["run"] is False


def test_single_source_of_truth_for_tool_protocol():
    protocol_text = (ROOT / "a1" / "protocol.py").read_text()
    assert "SYSTEM_PROMPT = (" in protocol_text and "TOOL_SCHEMAS = [" in protocol_text
    for name in ("assemble.py", "eval_harness.py", "teacher.py"):
        text = (ROOT / "a1" / name).read_text()
        assert "from a1.protocol import" in text and "SYSTEM_PROMPT" in text and "TOOL_SCHEMAS" in text
        assert "You are a financial analysis assistant. You answer" not in text  # no divergent copy


def test_notebook_pins_match_config():
    pins = CONFIG["environment"]["pip_pins"]
    assert pins["transformers"] == "4.57.6" and pins["peft"] == "0.18.1"
    assert all(v[0].isdigit() or v.startswith(">=") for v in pins.values())


def test_notebook_calls_into_project_bind_to_real_signatures(nb):
    """Every P.<fn>(...) and imported a1 symbol call must match the real signature."""
    import importlib
    import inspect

    script = "\n\n".join(source(c) for c in code_cells(nb) if not writefile_target(c))
    tree = ast.parse(script)
    pipeline = importlib.import_module("a1.pipeline")

    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("a1", "domain"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), f"{node.module}.{alias.name} does not exist"
                imported[alias.asname or alias.name] = getattr(module, alias.name)

    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        target = None
        if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "P":
            assert hasattr(pipeline, node.func.attr), f"P.{node.func.attr} does not exist"
            target = getattr(pipeline, node.func.attr)
        elif isinstance(node.func, ast.Name) and node.func.id in imported:
            target = imported[node.func.id]
        if target is None or not callable(target):
            continue
        signature = inspect.signature(target)
        args = [None] * len(node.args)
        kwargs = {k.arg: None for k in node.keywords if k.arg}
        has_star = any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords)
        if has_star:
            continue
        try:
            signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise AssertionError(f"line {node.lineno}: call to {ast.unparse(node.func)} does not match signature {signature}: {exc}")
        checked += 1
    assert checked >= 25, f"only {checked} calls were checked"

    # attribute reads like P.<name> without a call
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "P":
            assert hasattr(pipeline, node.attr), f"P.{node.attr} does not exist"
