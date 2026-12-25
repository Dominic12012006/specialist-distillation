"""B2: locate and validate the A1 notebook's output (a Kaggle input), and assemble the B2 training data.

B2 = A1 + (student-aware selection, segment-weighted loss). The B2 training set is A1's training set with ONLY the
tool-trajectory examples replaced, in place, by the selected candidate for the same question: same questions, same
train/validation membership, same position in the data order, same language-core and domain examples (byte-identical).
"""

import json
import os
import time
from pathlib import Path

import yaml

from a1.assemble import tool_trajectory_example, validate_example
from a1.experiments import check_protocol_consistency, protocol_digest, sha256_file, training_config
from a1.finqa_data import read_jsonl
from a1.pipeline import select_dev_subset
from a1.teacher import verify_cache
from a1.verify_traj import verify_trajectory
from domain.finqa.data.prepare_dataset import write_jsonl

A1_REQUIRED_FILES = (
    "work/processed/train.jsonl", "work/processed/dev.jsonl", "work/processed/manifest.json",
    "work/data/a1_train.jsonl", "work/data/a1_val.jsonl", "work/data/manifest.json",
    "work/teacher/accepted.jsonl", "work/audit/train_pool_ids.json",
)


# ---------------------------------------------------------------- locating Kaggle inputs
def find_dirs(name, search_roots=("/kaggle/input",), max_depth=4):
    """Directories called ``name`` below the search roots (bounded depth)."""
    found = []
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, _ in os.walk(root):
            depth = dirpath.count(os.sep) - base_depth
            if os.path.basename(dirpath) == name:
                found.append(dirpath)
                dirnames[:] = []
            elif depth >= max_depth:
                dirnames[:] = []
    return sorted(found)


def locate_a1_output(search_roots=("/kaggle/input",), override=None):
    """The attached A1 notebook output: a directory ``a1_final`` containing ``work`` and ``runs``."""
    if override:
        return override
    candidates = [d for d in find_dirs("a1_final", search_roots)
                  if os.path.isdir(os.path.join(d, "work")) and os.path.isdir(os.path.join(d, "runs"))]
    if len(candidates) == 1:
        return candidates[0]
    listing = {}
    for root in search_roots:
        if os.path.isdir(root):
            listing[root] = sorted(os.listdir(root))[:20]
    if not candidates:
        raise FileNotFoundError(
            "No attached A1 output found (expected a directory 'a1_final' with 'work' and 'runs' under /kaggle/input). "
            f"Add your A1 notebook's output via Add Input -> Notebook Output. Visible inputs: {listing}")
    raise RuntimeError(f"Several A1 outputs found {candidates}; attach only one or set A1_INPUT_OVERRIDE in the configuration cell.")


def locate_prior_b2_output(search_roots=("/kaggle/input",)):
    """A previous B2 session's output (for resuming): directories ``b2_smartad`` with ``work`` or ``runs``."""
    return [d for d in find_dirs("b2_smartad", search_roots)
            if os.path.isdir(os.path.join(d, "work")) or os.path.isdir(os.path.join(d, "runs"))]


# ---------------------------------------------------------------- validation of the A1 output
class Report:
    def __init__(self):
        self.checks, self.facts = [], {}

    def add(self, name, ok, detail="", severity="error"):
        self.checks.append({"name": name, "ok": bool(ok), "severity": severity, "detail": str(detail)[:400]})
        return ok

    @property
    def ok(self):
        return all(c["ok"] or c["severity"] != "error" for c in self.checks)

    def as_dict(self):
        return {"ok": self.ok, "checks": self.checks, "facts": self.facts,
                "failed": [c for c in self.checks if not c["ok"] and c["severity"] == "error"],
                "warnings": [c for c in self.checks if not c["ok"] and c["severity"] == "warn"]}


def validate_a1_output(a1_root, cfg, seeds, require_adapters=True, subset_seed=None):
    """Read-only validation of everything B2 needs from the A1 output. No model, no API, no GPU."""
    report = Report()
    root = a1_root
    for rel in A1_REQUIRED_FILES:
        report.add(f"file present: {rel}", os.path.isfile(os.path.join(root, rel)))
    if not report.ok:
        return report.as_dict()
    p = lambda *parts: os.path.join(root, *parts)  # noqa: E731

    # --- FinQA data integrity (hash + count + pinned source hashes). The sealed test file is never opened. ---
    manifest = json.load(open(p("work/processed/manifest.json"), encoding="utf-8"))
    expected = cfg["finqa"]["expected_counts"]
    for split in ("train", "dev"):
        stats = manifest["statistics"][split]
        report.add(f"{split}: count {stats['count']} == {expected[split]}", stats["count"] == expected[split])
        report.add(f"{split}: file SHA-256 equals the manifest", sha256_file(p(f"work/processed/{split}.jsonl")) == stats["output_sha256"])
    for split, digest in cfg["finqa"]["expected_source_sha256"].items():
        report.add(f"{split}: source SHA-256 equals the pinned value", manifest["source_sha256"].get(split) == digest)
    report.add("cross-split id overlap is 0 and the test is sealed", manifest.get("cross_split_id_overlap") == 0 and manifest.get("test_sealed") is True)

    # --- A1 data files ---
    data_manifest = json.load(open(p("work/data/manifest.json"), encoding="utf-8"))
    for label in ("a1_train", "a1_val"):
        report.add(f"{label}: SHA-256 equals the A1 data manifest",
                   sha256_file(p(f"work/data/{label}.jsonl")) == data_manifest["files"][label]["sha256"])
    a1_train, a1_val = read_jsonl(p("work/data/a1_train.jsonl")), read_jsonl(p("work/data/a1_val.jsonl"))
    accepted = read_jsonl(p("work/teacher/accepted.jsonl"))
    pool = set(json.load(open(p("work/audit/train_pool_ids.json"), encoding="utf-8")))
    train = {r["id"]: r for r in read_jsonl(p("work/processed/train.jsonl"))}
    dev = read_jsonl(p("work/processed/dev.jsonl"))
    dev_ids = {r["id"] for r in dev}

    tool_ids = [e["finqa_id"] for e in a1_train + a1_val if e["layer"] == "tool_trajectory"]
    accepted_ids = [a["id"] for a in accepted]
    report.add("A1 tool examples == teacher-accepted trajectories (same question ids)",
               set(tool_ids) == set(accepted_ids) and len(tool_ids) == len(set(tool_ids)) == len(accepted_ids),
               f"tool={len(tool_ids)} accepted={len(accepted_ids)}")
    report.add("accepted questions are in the clean train pool, in train, and not in dev",
               set(accepted_ids) <= pool and set(accepted_ids) <= set(train) and not set(accepted_ids) & dev_ids)
    stale = check_protocol_consistency(a1_train + a1_val)
    report.add("A1 tool examples carry the current system prompt and tool schemas", not stale, f"{len(stale)} stale")
    schema_bad = []
    for e in a1_train + a1_val:
        try:
            validate_example(e)
        except Exception:  # noqa: BLE001
            schema_bad.append(e.get("id"))
    report.add("A1 examples pass the schema validator", not schema_bad, schema_bad[:3])
    reverify_bad = [a["id"] for a in accepted if not verify_trajectory(train[a["id"]], a["messages"])["accepted"]]
    report.add("every A1 trajectory re-verifies (real tool re-execution)", not reverify_bad, f"{len(reverify_bad)} fail")
    report.facts.update(n_a1_train=len(a1_train), n_a1_val=len(a1_val), n_tool_questions=len(set(tool_ids)),
                        n_non_tool=sum(e["layer"] != "tool_trajectory" for e in a1_train + a1_val),
                        a1_data_sha256={k: v["sha256"] for k, v in data_manifest["files"].items() if k in ("a1_train", "a1_val")})

    # --- dev question ids (the dev883 set must contain A1's dev200 questions) ---
    ordered = [r["id"] for r in select_dev_subset(dev, None, subset_seed if subset_seed is not None else cfg["evaluation"]["subset_seed"])]
    report.add(f"the all-dev preset covers exactly the {expected['dev']} dev questions", len(ordered) == expected["dev"] and set(ordered) == dev_ids)
    ids200 = p("work/eval/question_ids_dev200.json")
    if os.path.isfile(ids200):
        report.add("A1's dev200 question ids are the first 200 of the dev883 order", json.load(open(ids200, encoding="utf-8")) == ordered[:200])
    else:
        report.add("A1 dev200 question-id file present", False, ids200, severity="warn")

    # --- A1 runs: same recipe, same protocol, adapters, existing dev200 evaluation ---
    for seed in seeds:
        run = p("runs", "A1", f"seed_{seed}")
        cfg_path = os.path.join(run, "config.json")
        if not report.add(f"A1 seed {seed}: run config present", os.path.isfile(cfg_path)):
            continue
        recorded = json.load(open(cfg_path, encoding="utf-8"))["config"]
        report.add(f"A1 seed {seed}: prompt/tool protocol digest equals the current one", recorded["protocol_digest"] == protocol_digest())
        report.add(f"A1 seed {seed}: recorded training recipe equals B2's recipe",
                   recorded["training"] == training_config(cfg, seed),
                   {k: (recorded["training"].get(k), v) for k, v in training_config(cfg, seed).items() if recorded["training"].get(k) != v})
        report.add(f"A1 seed {seed}: trained on the validated a1_train file", recorded["data"]["train_sha256"] == report.facts["a1_data_sha256"]["a1_train"])
        if require_adapters:
            report.add(f"A1 seed {seed}: adapter present (for dev883 re-evaluation)",
                       os.path.isfile(os.path.join(run, "adapter_final", "adapter_model.safetensors")))
        report.add(f"A1 seed {seed}: existing dev200 evaluation present (for the dev200 comparison)",
                   os.path.isfile(os.path.join(run, "eval", "dev200", "scores.jsonl")), severity="warn")

    # --- A1 teacher settings and cache ---
    cfg_used = p("config_used.yaml")        # written by the A1 notebook at the top of its output directory
    if os.path.isfile(cfg_used):
        used = yaml.safe_load(open(cfg_used, encoding="utf-8"))
        temperature = used["teacher"]["request_params"].get("temperature")
        report.facts["a1_candidate_temperature"] = temperature
        report.add("A1 trajectories were sampled at the temperature recorded for candidate k=0",
                   temperature == cfg["b2"]["a1_candidate_temperature_expected"], f"A1 used {temperature}", severity="warn")
    else:
        report.add("A1 config_used.yaml present (records the teacher temperature)", False, cfg_used, severity="warn")
    cache = p("work/teacher/cache/teacher_requests.jsonl")
    if os.path.isfile(cache):
        integrity = verify_cache(cache)
        report.add("A1 teacher cache integrity", integrity["ok"], {k: integrity[k] for k in ("entries", "key_mismatches", "duplicate_keys")}, severity="warn")
    return report.as_dict()


# ---------------------------------------------------------------- B2 dataset assembly
def assemble_b2_examples(a1_train, a1_val, selected, train_by_id, selection_rows, model_name, k_total):
    """Replace A1's tool examples (in place) by the selected candidates. Returns (b2_train, b2_val, report)."""
    by_question = {s["finqa_id"]: s for s in selection_rows}
    report = {"replaced": 0, "dropped_no_scorable_candidate": [], "kept_a1_candidate": 0, "replaced_by_new_sample": 0}

    def convert(example):
        if example["layer"] != "tool_trajectory":
            return example                                          # language-core / domain examples: untouched
        qid = example["finqa_id"]
        candidate = selected.get(qid)
        if candidate is None:
            report["dropped_no_scorable_candidate"].append(qid)
            return None
        info = by_question[qid]
        new = tool_trajectory_example(
            train_by_id[qid], candidate["messages"], "B2",
            f"teacher_generated:{model_name}; SmartAD-style student-aware selection (lowest untrained-student NLL of up to "
            f"{k_total} sampled candidates); every tool call re-executed",
            {"status": "verified_tools_executed",
             "selection": {"k": candidate["k"], "source": candidate["source"], "student_nll": info["selected_nll"],
                           "n_candidates_scored": info["n_scored"], "a1_nll": info["a1_nll"]}},
            {"dataset": "FinQA (questions/reports)", "teacher": model_name, "candidate": candidate["source"]})
        report["replaced"] += 1
        report["kept_a1_candidate" if candidate["k"] == 0 else "replaced_by_new_sample"] += 1
        return new

    out_train = [e for e in (convert(x) for x in a1_train) if e is not None]
    out_val = [e for e in (convert(x) for x in a1_val) if e is not None]
    return out_train, out_val, report


def check_b2_examples(b2_train, b2_val, a1_train, a1_val, dev_ids, pool_ids):
    """Hard integrity checks on the assembled B2 data. Returns a dict; ``ok`` is False if anything fails."""
    problems = []
    pool = set(pool_ids)
    ids = [e["id"] for e in b2_train + b2_val]
    if len(ids) != len(set(ids)):
        problems.append("duplicate example ids")
    for e in b2_train + b2_val:
        validate_example(e)
        if e.get("finqa_id") in dev_ids:
            problems.append(f"{e['id']} sourced from dev")
        if e["layer"] != "language_core" and e.get("finqa_id") not in pool:
            problems.append(f"{e['id']} outside the clean train pool")
    stale = check_protocol_consistency(b2_train + b2_val)
    if stale:
        problems.append(f"{len(stale)} examples with a different protocol")
    a1_split = {e["finqa_id"]: "train" for e in a1_train if e["layer"] == "tool_trajectory"}
    a1_split.update({e["finqa_id"]: "val" for e in a1_val if e["layer"] == "tool_trajectory"})
    b2_split = {e["finqa_id"]: "train" for e in b2_train if e["layer"] == "tool_trajectory"}
    b2_split.update({e["finqa_id"]: "val" for e in b2_val if e["layer"] == "tool_trajectory"})
    if any(a1_split[q] != s for q, s in b2_split.items()):
        problems.append("a question moved between train and validation relative to A1")
    unchanged_a1 = [json.dumps(e, sort_keys=True) for e in a1_train + a1_val if e["layer"] != "tool_trajectory"]
    unchanged_b2 = [json.dumps(e, sort_keys=True) for e in b2_train + b2_val if e["layer"] != "tool_trajectory"]
    if unchanged_a1 != unchanged_b2:
        problems.append("non-tool examples differ from A1's")
    return {"ok": not problems, "problems": problems[:10],
            "tool_questions_a1": len(a1_split), "tool_questions_b2": len(b2_split),
            "non_tool_examples_identical_to_a1": unchanged_a1 == unchanged_b2}


def write_b2_data(data_dir, b2_train, b2_val, extra):
    os.makedirs(data_dir, exist_ok=True)
    files = {}
    for label, examples in (("b2_train", b2_train), ("b2_val", b2_val)):
        path = os.path.join(data_dir, f"{label}.jsonl")
        write_jsonl(Path(path), examples)
        files[label] = {"path": path, "records": len(examples), "sha256": sha256_file(path)}
    manifest = {"name": "b2_smartad_datasets", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": files, **extra}
    with open(os.path.join(data_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, default=str)
    with open(os.path.join(data_dir, "SHA256SUMS"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(f"{v['sha256']}  {os.path.basename(v['path'])}" for v in files.values()) + "\n")
    return manifest
