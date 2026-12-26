"""Arm registry, training data and run configuration of the follow-up experiments.

Reference arm = A1 (its 1.5B adapters come from the attached A1 output). Every arm changes ONE thing relative to A1, except
where stated. Data are built from the attached A1 and B2 outputs; nothing calls the teacher.
"""

import hashlib
import json
import math
import os
from pathlib import Path

from a1 import experiments as X
from a1.assemble import language_example, seeded_order, split_train_val, tool_trajectory_example, validate_example
from a1.b2_flow import B2_ARM
from a1.language_core import sample_subset
from a1.teacher import run_teacher_episode
from a1.verify_traj import verify_trajectory
from domain.finqa.data.prepare_dataset import write_jsonl

# data: which files the arm trains on. loss: "uniform" (A1) or "segment" (B2). init: arm whose adapter is the starting point.
SPECS = {
    "X1_no_domain": {"data": "X1_no_domain", "text": "A1 without the domain-reasoning layer"},
    "X2_no_tools": {"data": "X2_no_tools", "text": "A1 without the tool-trajectory layer"},
    "X3_selection_only": {"data": "b2", "text": "B2's selected trajectories, A1's uniform loss (B2 without weighting)"},
    "X3_weighting_only": {"data": "a1", "loss": "segment", "text": "A1's trajectories, B2's weighted loss (B2 without selection)"},
    "X4_unverified": {"data": "X4_unverified", "text": "A1 with unfiltered teacher trajectories (same number, verifier ignored)"},
    "X5_staged": {"data": "X5_staged", "init": "X2_no_tools", "text": "staged: language + domain first (= X2), then the tool layer"},
    "A6_double_steps": {"data": "a1", "training": {"epochs": 6}, "text": "A1 with twice the optimizer steps"},
    **{name: {"data": name, "text": f"A1 with {n:,} language-core training examples"}
       for name, n in (("L0", 0), ("L1", 250), ("L2", 1000), ("L3", 5000), ("L4", 20000))},
    "C1": {"data": "C1", "text": "language core = instruction following only"},
    "C2": {"data": "C2", "text": "language core = summarisation only"},
    "C3": {"data": "C3", "text": "language core = rewriting only"},
}
EXISTING_DATA = {"A1": "a1", "B1_size_matched": "b1_size_matched", "B1_full": "b1_full", "B2": "b2"}
SUBSETS = ("smol-constraints", "smol-rewrite", "smol-summarize", "smol-magpie-ultra")


def register_arms():
    X.ARMS.setdefault("B2", dict(B2_ARM))
    for name, spec in SPECS.items():
        X.ARMS[name] = {"trained": True, "train": f"{spec['data']}_train", "val": f"{spec['data']}_val", "description": spec["text"]}
    return X.ARMS


def data_files(arm, a1_root, b2_root, data_dir):
    """(train, val) files of an arm. A1/B1/B2 data stay in the read-only inputs."""
    key = SPECS[arm]["data"] if arm in SPECS else EXISTING_DATA[arm]
    folder = {"a1": Path(a1_root) / "work" / "data", "b1_full": Path(a1_root) / "work" / "data",
              "b1_size_matched": Path(a1_root) / "work" / "data", "b2": Path(b2_root) / "work" / "data"}.get(key, Path(data_dir))
    return folder / f"{key}_train.jsonl", folder / f"{key}_val.jsonl"


# ---------------------------------------------------------------- language pools
def subset_of(example):
    return example["source"]["subset"]


def shares(n, mix):
    """Split ``n`` over the subsets in A1's proportions; largest remainders get the leftover, so the sum is exactly n."""
    total = sum(mix.values())
    exact = {k: n * v / total for k, v in mix.items()}
    out = {k: math.floor(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: (out[k] - exact[k], k))[: n - sum(out.values())]:
        out[k] += 1
    return out


def pool_targets(cfg, arms):
    """How many TRAINING examples of each subset the requested arms need."""
    f = cfg["followup"]
    need = {s: 0 for s in SUBSETS}
    for arm in arms:
        if arm in f["sweep_sizes"]:
            for subset, n in shares(f["sweep_sizes"][arm], f["language_core"]["mix"]).items():
                need[subset] = max(need[subset], n)
        elif arm in f["composition"]:
            need[f["composition"][arm]] = max(need[f["composition"][arm]], f["composition_size"])
    return need


def build_language_pool(cfg, a1_train, a1_val, targets, existing=None, stream_fn=None, blocklist=None):
    """Nested pools {subset: [examples]}: A1's own training rows first, then new rows from the same seeded stream.

    New rows pass A1's filters, never repeat an A1 or earlier pool prompt and are decontaminated against ``blocklist``.
    ``existing`` (a pool saved by an earlier session) is extended, never reordered, so finished arms keep their data.
    """
    f = cfg["followup"]
    seed, lang = f["data_seed"], f["language_core"]
    a1_language = [e for e in a1_train if e["layer"] == "language_core"]
    pool = {s: list((existing or {}).get(s) or seeded_order([e for e in a1_language if subset_of(e) == s], seed)) for s in SUBSETS}
    used = a1_language + [e for e in a1_val if e["layer"] == "language_core"] + [e for rows in pool.values() for e in rows]
    seen = {hashlib.sha1(next(m["content"] for m in e["messages"] if m["role"] == "user").strip().lower().encode()).hexdigest() for e in used}
    report = {}
    for subset, target in targets.items():
        missing = target - len(pool[subset])
        if missing <= 0:
            continue
        if stream_fn is None or not blocklist:
            raise RuntimeError(f"{subset}: {missing} new examples needed, but no stream or no decontamination blocklist is available")
        rows = stream_fn(subset, seed, lang["revision"], target * lang["oversample_scan"])
        accepted, counts = sample_subset(rows, missing, blocklist, seen)
        if len(accepted) < missing:
            raise RuntimeError(f"{subset}: only {len(accepted)} of {missing} new examples found")
        pool[subset] += [language_example(a, subset, lang["revision"]) for a in accepted]
        report[subset] = {"added": len(accepted), "filter_outcomes": counts}
    return pool, report


def language_rows(cfg, arm, pool):
    f = cfg["followup"]
    if arm in f["composition"]:
        want = {f["composition"][arm]: f["composition_size"]}
    else:
        want = shares(f["sweep_sizes"][arm], f["language_core"]["mix"])
    rows = []
    for subset, n in want.items():
        if len(pool[subset]) < n:
            raise RuntimeError(f"{arm}: pool {subset} has {len(pool[subset])} < {n} examples")
        rows += pool[subset][:n]
    return rows


# ---------------------------------------------------------------- X4: the same teacher run without the verification filter
def replay_unfiltered(records, chat, model, params, n_wanted, max_turns=8):
    """First ``n_wanted`` COMPLETED teacher episodes in A1's question order, whether or not the verifier accepts them.

    ``chat`` must replay A1's request cache only. Episodes without a final answer cannot be training examples and are skipped.
    """
    rows, skipped = [], {}
    for record in records:
        if len(rows) == n_wanted:
            break
        episode = run_teacher_episode(record, chat, model, params, max_turns)
        reason = episode["reason"]
        if episode["status"] == "completed" and not episode["messages"][-1]["content"].strip():
            reason = "empty_final_message"
        if reason:
            skipped[reason.split(":")[0]] = skipped.get(reason.split(":")[0], 0) + 1
            continue
        rows.append({"id": record["id"], "messages": episode["messages"],
                     "verified": verify_trajectory(record, episode["messages"])["accepted"]})
    if len(rows) < n_wanted:
        raise RuntimeError(f"only {len(rows)} of {n_wanted} completed episodes in the cached teacher run")
    return rows, {"examples": len(rows), "verified": sum(r["verified"] for r in rows),
                  "unverified": sum(not r["verified"] for r in rows), "skipped_without_final_answer": skipped}


# ---------------------------------------------------------------- arm data
def build_arm_data(cfg, arm, a1_train, a1_val, pool=None, unfiltered=None, train_by_id=None):
    """(train, val) examples of a derived arm. Validation never influences training (no early stopping)."""
    seed = cfg["followup"]["data_seed"]
    drop = lambda rows, *layers: [e for e in rows if e["layer"] not in layers]        # noqa: E731
    if arm == "X1_no_domain":
        return drop(a1_train, "domain_reasoning"), drop(a1_val, "domain_reasoning")
    if arm == "X2_no_tools":
        return drop(a1_train, "tool_trajectory"), drop(a1_val, "tool_trajectory")
    if arm == "X5_staged":
        return drop(a1_train, "language_core", "domain_reasoning"), drop(a1_val, "language_core", "domain_reasoning")
    if arm == "X4_unverified":
        examples = [tool_trajectory_example(train_by_id[u["id"]], u["messages"], "X4", "teacher_generated: verification filter NOT applied",
                                            {"status": "verified_tools_executed" if u["verified"] else "rejected_by_verifier"},
                                            {"dataset": "FinQA (questions/reports)"}) for u in unfiltered]
        tool_train, tool_val = split_train_val(examples, cfg["followup"]["val_fraction"], seed)
        return seeded_order(drop(a1_train, "tool_trajectory") + tool_train, seed), seeded_order(drop(a1_val, "tool_trajectory") + tool_val, seed)
    if arm in cfg["followup"]["sweep_sizes"] or arm in cfg["followup"]["composition"]:
        train = seeded_order(drop(a1_train, "language_core") + language_rows(cfg, arm, pool), seed)
        return train, list(a1_val)
    raise KeyError(arm)


def check_arm_data(train, val, dev_ids, pool_ids):
    ids = [e["id"] for e in train + val]
    problems = [] if len(ids) == len(set(ids)) else ["duplicate example ids"]
    pool = set(pool_ids)
    for e in train + val:
        validate_example(e)
        if e["layer"] != "language_core" and (e["finqa_id"] in dev_ids or e["finqa_id"] not in pool):
            problems.append(f"{e['id']} is not in the clean train pool")
    stale = X.check_protocol_consistency(train + val)
    if stale:
        problems.append(f"{len(stale)} examples use a different protocol")
    if problems:
        raise AssertionError(problems[:5])
    return {layer: sum(e["layer"] == layer for e in train) for layer in ("language_core", "domain_reasoning", "tool_trajectory")}


def write_arm_data(data_dir, arm, train, val):
    """Write once. An existing file with different content is an error: finished runs depend on it."""
    out = {}
    for split, rows in (("train", train), ("val", val)):
        path = Path(data_dir) / f"{SPECS[arm]['data']}_{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        write_jsonl(tmp, rows)
        if path.exists() and X.sha256_file(path) != X.sha256_file(tmp):
            os.remove(tmp)
            raise RuntimeError(f"{path} exists with different content; use a fresh output or restore the configuration")
        os.replace(tmp, path)
        out[split] = {"records": len(rows), "sha256": X.sha256_file(path)}
    return out


def read_pool(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None
