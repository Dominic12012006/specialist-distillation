"""Stage functions that the Kaggle notebook calls.

Every stage is a plain function over files and injected callables, so the
CPU-only stages are unit-tested locally with synthetic data. Nothing here
imports torch/transformers/datasets at module level.
"""

import collections
import csv
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import yaml

from a1.assemble import (
    build_manifest,
    config_hash,
    domain_reasoning_example,
    language_example,
    seeded_order,
    split_train_val,
    tool_trajectory_example,
    validate_example,
)
from a1.eval_harness import aggregate, run_episodes, score_episode
from a1.finqa_data import (
    build_b1_trajectory,
    build_fingerprint_index,
    cross_split_audit,
    label_audit,
    operand_coverage,
    program_operands,
    read_jsonl,
    sealed_shadow,
)
from a1.fino1_audit import audit_dataset
from a1.language_core import build_blocklist, ngram_hashes, sample_subset
from a1.teacher import generate_verified
from a1.tools import ToolSession
from a1.ultradata_audit import audit_rows, parse_complete_lines, shard_url
from a1.verify_traj import verify_trajectory
from domain.finqa.data.prepare_dataset import prepare_dataset, sha256_file, write_jsonl


# --------------------------------------------------------------------------
# config, paths, markers
# --------------------------------------------------------------------------
def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def make_paths(work):
    work = Path(work)
    paths = {name: work / name for name in (
        "state", "raw", "processed", "audit", "figures", "teacher", "data", "train", "eval", "export")}
    paths["work"] = work
    paths["sealed_test"] = paths["processed"] / "sealed" / "test.jsonl"
    for key, value in paths.items():
        if key != "sealed_test":
            value.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
    os.replace(temporary, path)


def read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


SEALED_PURPOSES = ("exclusion_fingerprints_only", "final_evaluation")


def read_sealed(paths, purpose, freeze_verified=False):
    """The ONLY function that reads the sealed test split. Every read is logged (purpose, caller, sha256).

    * ``exclusion_fingerprints_only``: leakage/overlap detection (callers must strip labels with
      ``sealed_shadow`` and keep only hashes).
    * ``final_evaluation``: allowed only after ``check_freeze*`` succeeded (``freeze_verified=True``).
    """
    import inspect

    if purpose not in SEALED_PURPOSES:
        raise PermissionError(f"unknown sealed-test purpose: {purpose!r}")
    if purpose == "final_evaluation" and not freeze_verified:
        raise PermissionError("final_evaluation of the sealed test requires a verified freeze (check_freeze*)")
    path = paths["sealed_test"]
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": purpose,
             "caller": inspect.stack()[1].function, "sha256": sha256_file(path)}
    log = paths["export"] / "SEALED_ACCESS_LOG.jsonl"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return read_jsonl(path)


def audit_sealed_log(paths):
    """Summarise the sealed-access log. ``violations`` lists any read that was not an exclusion read
    or a verified final evaluation, and any change of the sealed file's hash between reads."""
    log = paths["export"] / "SEALED_ACCESS_LOG.jsonl"
    entries = [json.loads(line) for line in open(log, encoding="utf-8")] if log.exists() else []
    violations = [e for e in entries if e["purpose"] not in SEALED_PURPOSES]
    hashes = {e["sha256"] for e in entries}
    return {"reads": len(entries), "by_purpose": dict(collections.Counter(e["purpose"] for e in entries)),
            "callers": sorted({e["caller"] for e in entries}), "violations": violations,
            "file_hash_stable": len(hashes) <= 1,
            "final_evaluation_reads": sum(e["purpose"] == "final_evaluation" for e in entries)}


def mark_done(paths, stage, info):
    write_json(paths["state"] / f"{stage}.json",
               {"stage": stage, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info})


def stage_info(paths, stage):
    path = paths["state"] / f"{stage}.json"
    return read_json(path) if path.exists() else None


# --------------------------------------------------------------------------
# FinQA: preparation, label audit, leakage audit
# --------------------------------------------------------------------------
def prepare_finqa_stage(paths, source_dir, allow_nonstandard_counts=False):
    manifest_path = paths["processed"] / "manifest.json"
    if manifest_path.exists():
        return read_json(manifest_path)
    return prepare_dataset(source_dir, paths["processed"], allow_nonstandard_counts=allow_nonstandard_counts)


def retrieval_smoke_stats(records, n, seed):
    """How well does search_report(question) surface the gold-program operands?"""
    sample = seeded_order([r for r in records if program_operands(r.get("program"))], seed)[:n]
    coverage, failures = [], 0
    for record in sample:
        result = ToolSession(record).execute("search_report", {"query": record["question"]})
        if not result["success"]:
            failures += 1
            continue
        coverage.append(operand_coverage(record, [result["observation"]]))
    return {
        "n": len(sample), "tool_failures": failures,
        "mean_operand_coverage": round(statistics.mean(coverage), 4) if coverage else None,
        "full_coverage_fraction": round(sum(c == 1.0 for c in coverage) / len(coverage), 4) if coverage else None,
    }


def finqa_audit_stage(paths, seed=42, retrieval_sample=300):
    """Label audit (train/dev) and leakage audit (train/dev vs sealed test).

    The sealed test file is read here ONLY to build hashed fingerprints and
    label-stripped shadow records used for exclusion matching.
    """
    train = read_jsonl(paths["processed"] / "train.jsonl")
    dev = read_jsonl(paths["processed"] / "dev.jsonl")
    test_shadow = sealed_shadow(read_sealed(paths, "exclusion_fingerprints_only"))
    test_index = build_fingerprint_index(test_shadow)

    labels, status_by_id = {}, {"train": {}, "dev": {}}
    for split, records in (("train", train), ("dev", dev)):
        counter, reasons, rows = collections.Counter(), collections.Counter(), []
        for record in records:
            audit = label_audit(record)
            counter[audit["label_status"]] += 1
            reasons[audit["reason"]] += 1
            status_by_id[split][record["id"]] = audit["label_status"]
            rows.append({"id": record["id"], "label_status": audit["label_status"], "reason": audit["reason"]})
        write_jsonl(paths["audit"] / f"finqa_labels_{split}.jsonl", rows)
        labels[split] = {"n": len(records), "status": dict(counter), "reasons": dict(reasons.most_common())}

    flagged, leakage = cross_split_audit(train, dev, test_index)
    pool = [r["id"] for r in train if status_by_id["train"][r["id"]] == "clean" and r["id"] not in flagged]
    dev_status = status_by_id["dev"]
    summary = {
        "labels": labels,
        "leakage": leakage,
        "train_pool_size": len(pool),
        "train_pool_definition": "label_status == clean AND no id/filename/table/qa fingerprint shared with dev or test",
        "dev_clean": sum(s == "clean" for s in dev_status.values()),
        "retrieval_question_as_query": retrieval_smoke_stats(train, retrieval_sample, seed),
    }
    write_json(paths["audit"] / "finqa_audit.json", summary)
    write_json(paths["audit"] / "train_pool_ids.json", pool)
    write_json(paths["audit"] / "flagged_train_ids.json", flagged)
    return summary


def load_guards(paths):
    """Hash-only guards derived from dev and sealed test (no test text kept)."""
    dev = read_jsonl(paths["processed"] / "dev.jsonl")
    test_shadow = sealed_shadow(read_sealed(paths, "exclusion_fingerprints_only"))
    questions = [r["question"] for r in dev] + [r["question"] for r in test_shadow]
    return {
        "question_blocklist": build_blocklist(questions),
        "test_ids": {r["id"] for r in test_shadow},
        "dev_ids": {r["id"] for r in dev},
        "test_shadow": test_shadow,
    }


# --------------------------------------------------------------------------
# Fino1 / language core / UltraData
# --------------------------------------------------------------------------
def fino1_stage(paths, rows, all_records, cfg, seed, pool_ids=None):
    """Audit Fino1 rows. ``rows`` is None when the gated dataset is unavailable."""
    domain_cfg = cfg["data"]["domain_reasoning"]
    if rows is None:
        summary = {"status": "skipped_dataset_unavailable", "rows_inspected": 0, "accepted": 0}
        write_json(paths["audit"] / "fino1_audit.json", summary)
        return [], summary
    accepted, ledger, summary = audit_dataset(
        rows, all_records, min_operand_coverage=domain_cfg["min_operand_coverage"],
        max_cot_chars=domain_cfg["max_cot_chars"])
    write_jsonl(paths["audit"] / "fino1_ledger.jsonl", ledger)
    if pool_ids is not None:
        # assembly requires every FinQA-derived example to come from the clean, unflagged train pool
        pool = set(pool_ids)
        outside = [e for e in accepted if e["matched_id"] not in pool]
        accepted = [e for e in accepted if e["matched_id"] in pool]
        summary["excluded_outside_clean_unflagged_pool"] = len(outside)
    capped = seeded_order(accepted, seed, key=lambda e: e["matched_id"])[: domain_cfg["max_examples"]]
    summary.update(status="audited", accepted_after_cap=len(capped), cap=domain_cfg["max_examples"],
                   split_overlap_rejections={k: v for k, v in summary["outcomes"].items() if k.startswith("split:")})
    write_json(paths["audit"] / "fino1_audit.json", summary)
    private = paths["data"] / "_private_gated"
    private.mkdir(exist_ok=True)
    write_jsonl(private / "fino1_accepted.jsonl", capped)
    return capped, summary


def load_ifeval_prompts(path):
    return [json.loads(line)["prompt"] for line in open(path, encoding="utf-8") if line.strip()]


def language_stage(paths, cfg, stream_fn, blocklist, seed):
    """``stream_fn(subset, seed, revision, limit)`` yields SmolTalk rows."""
    lang = cfg["data"]["language_core"]
    seen, examples, summary = set(), [], {}
    for subset, target in lang["subsets"].items():
        rows = stream_fn(subset, seed, lang["revision"], target * lang["oversample_scan"])
        accepted, counts = sample_subset(rows, target, blocklist, seen)
        examples += [language_example(a, subset, lang["revision"]) for a in accepted]
        summary[subset] = {"target": target, "accepted": len(accepted), "filter_outcomes": counts}
    write_json(paths["audit"] / "language_core_audit.json", summary)
    return examples, summary


def ultradata_stage(paths, cfg, fetch_fn, parts=range(1, 10)):
    """Bounded schema audit; UltraData is NOT used for training."""
    nbytes = cfg["data"]["ultradata"]["audit_bytes_per_shard"]
    rows, per_shard = [], {}
    for part in parts:
        try:
            shard_rows, bad = parse_complete_lines(fetch_fn(shard_url(part), nbytes))
            rows += shard_rows
            per_shard[part] = {"rows": len(shard_rows), "unparseable_lines": bad,
                               "sources": dict(collections.Counter(r.get("source") for r in shard_rows))}
        except Exception as exc:  # noqa: BLE001 - network failures are recorded, not fatal
            per_shard[part] = {"error": f"{type(exc).__name__}: {exc}"}
    summary = {"bytes_per_shard": nbytes, "per_shard": per_shard, "overall": audit_rows(rows) if rows else None,
               "used_for_training": False,
               "decision": "rejected for the pilot: see docs/A1_DATASET_AUDIT.md"}
    write_json(paths["audit"] / "ultradata_audit.json", summary)
    return summary


# --------------------------------------------------------------------------
# teacher top-up
# --------------------------------------------------------------------------
def teacher_stage(paths, cfg, train_by_id, pool_ids, chat, seed, progress=None):
    t = cfg["teacher"]
    ordered = seeded_order([train_by_id[i] for i in pool_ids], seed)[: t["max_questions"]]
    params = dict(t["request_params"])
    if t.get("extra_body"):
        params["extra_body"] = t["extra_body"]
    accepted, ledger = generate_verified(
        ordered, chat, t["model"], params, max_turns=t["max_turns"],
        stop_after_verified=t.get("stop_after_verified"), progress=progress, max_wall_s=t.get("max_wall_s"))
    write_jsonl(paths["teacher"] / "ledger.jsonl", ledger)
    write_jsonl(paths["teacher"] / "accepted.jsonl", accepted)
    reasons = collections.Counter(r for e in ledger for r in e.get("reasons", []))
    attempted = [e for e in ledger if e["status"] != "not_attempted"]
    summary = {
        "model": t["model"], "questions_available": len(ordered), "attempted": len(attempted),
        "verified": len(accepted),
        "pass_rate": round(len(accepted) / len(attempted), 4) if attempted else None,
        "not_attempted": len(ledger) - len(attempted),
        "rejection_reasons": dict(reasons.most_common()),
        "api_calls_this_session": chat.api_calls, "cache_hits_this_session": chat.cache_hits,
        "mean_api_requests_per_question": round(statistics.mean(e["n_requests"] for e in attempted), 2)
        if attempted else None,
        "stopped_by_wall_clock_budget": any("wall_clock_budget" in e.get("reasons", []) for e in ledger),
        "stopped_by_request_budget": any("budget_exhausted" in e.get("reasons", []) for e in ledger),
    }
    from a1.teacher import verify_cache
    cache_file = paths["teacher"] / "cache" / "teacher_requests.jsonl"
    if cache_file.exists():
        report = verify_cache(str(cache_file))
        summary["cache_integrity"] = {k: report[k] for k in ("ok", "entries", "unparseable_lines", "duplicate_keys", "key_mismatches")}
        summary["request_provenance"] = {k: report[k] for k in ("with_provenance", "without_provenance_legacy", "models_requested", "endpoints", "served_by")}
    write_json(paths["teacher"] / "summary.json", summary)
    return accepted, summary


# --------------------------------------------------------------------------
# assembly: A1 and B1 datasets, leakage assertions, manifest
# --------------------------------------------------------------------------
def build_b1(train_by_id, pool_ids, seed):
    """Human-supervised B1 trajectories from gold programs, verified like A1."""
    examples, ledger = [], collections.Counter()
    for record_id in seeded_order(list(pool_ids), seed, key=lambda i: i):
        record = train_by_id[record_id]
        messages, info = build_b1_trajectory(record)
        if messages is None:
            ledger[info["rejected"].split(":")[0]] += 1
            continue
        verdict = verify_trajectory(record, messages)
        if not verdict["accepted"]:
            ledger["verifier:" + (verdict["reasons"][0].split(":")[0] if verdict["reasons"] else "unknown")] += 1
            continue
        examples.append(tool_trajectory_example(
            record, messages, "B1", "human_gold_program: FinQA expert program converted to calculate() and re-executed",
            {"status": "human_gold_program", "tools_executed": True, "checks": verdict["checks"]},
            {"dataset": "FinQA", "commit": "see manifest", "license": "CC-BY-4.0 / MIT code"}))
        ledger["accepted"] += 1
    return examples, dict(ledger)


def assemble_stage(paths, cfg, seed, language_examples, domain_entries, teacher_accepted,
                   train_by_id, pool_ids, guards, extra_provenance, b1_prebuilt=None):
    """Build and validate the A1 (and separate B1) datasets and write the manifest."""
    data_cfg = cfg["data"]
    teacher_model = cfg["teacher"]["model"]

    tool_examples = []
    for item in teacher_accepted:
        record = train_by_id[item["id"]]
        tool_examples.append(tool_trajectory_example(
            record, item["messages"], "A1",
            f"teacher_generated:{teacher_model}; real search_report/calculate loop; independently re-executed",
            {"status": "verified_tools_executed", "checks": item.get("checks", {})},
            {"dataset": "FinQA (questions/reports)", "teacher": teacher_model, "license": "CC-BY-4.0 data; teacher terms per provider"}))
    domain_examples = [domain_reasoning_example(e, data_cfg["domain_reasoning"]["target"]) for e in domain_entries]
    a1_all = list(language_examples) + domain_examples + tool_examples

    # --- leakage and integrity assertions (hard failures, never warnings) ---
    forbidden = guards["dev_ids"] | guards["test_ids"]
    pool_set = set(pool_ids)
    ids = [e["id"] for e in a1_all]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate example ids in A1 data")
    for example in a1_all:
        validate_example(example)
        if example.get("finqa_id") in forbidden:
            raise AssertionError(f"{example['id']} is sourced from a dev/test FinQA record")
        if example["layer"] != "language_core":
            if example["finqa_id"] not in train_by_id or example["finqa_id"] not in pool_set:
                raise AssertionError(f"{example['id']} is not in the clean, unflagged train pool")
    for example in a1_all:
        if example["layer"] == "language_core":
            user = next(m["content"] for m in example["messages"] if m["role"] == "user")
            if ngram_hashes(user) & guards["question_blocklist"]:
                raise AssertionError(f"{example['id']} overlaps a dev/test question")

    train, val = split_train_val(a1_all, data_cfg["val_fraction"], seed)
    repeat = cfg["data"]["tool_trajectory"]["tool_repeat"]
    if repeat > 1:
        train += [{**e, "id": f"{e['id']}-rep{r}"} for e in train if e["layer"] == "tool_trajectory"
                  for r in range(1, repeat)]
    train = seeded_order(train, seed)
    val = seeded_order(val, seed)

    b1_all, b1_ledger = b1_prebuilt if b1_prebuilt is not None else build_b1(train_by_id, pool_ids, seed)
    for example in b1_all:
        validate_example(example)
        if example["finqa_id"] in forbidden:
            raise AssertionError("B1 example sourced from dev/test")
    b1_matched = b1_all[: len(tool_examples)] if tool_examples else []

    b1_full_train, b1_full_val = split_train_val(b1_all, data_cfg["val_fraction"], seed)
    b1_sm_train, b1_sm_val = split_train_val(b1_matched, data_cfg["val_fraction"], seed)
    outputs = {
        "a1_train": train, "a1_val": val,
        "b1_full": b1_all, "b1_size_matched": b1_matched,
        "b1_full_train": seeded_order(b1_full_train, seed), "b1_full_val": seeded_order(b1_full_val, seed),
        "b1_size_matched_train": seeded_order(b1_sm_train, seed), "b1_size_matched_val": seeded_order(b1_sm_val, seed),
    }
    from a1.experiments import check_protocol_consistency
    stale = check_protocol_consistency([e for examples in outputs.values() for e in examples])
    if stale:
        raise AssertionError(f"{len(stale)} tool examples were built under a different prompt/tool protocol: {stale[:3]}")
    files = {}
    for label, examples in outputs.items():
        path = paths["data"] / f"{label}.jsonl"
        write_jsonl(path, examples)
        files[label] = (path, len(examples), sha256_file(path))

    layer_counts = {label: dict(collections.Counter(e["layer"] for e in examples))
                    for label, examples in outputs.items()}
    manifest = build_manifest("a1_pilot_datasets", files, {
        "arm_definitions": {
            "A1": "language_core (public teacher data) + domain_reasoning (audited public GPT-4o CoT) + "
                  "tool_trajectory (teacher-generated, tools re-executed). No FinQA gold programs in A1 text.",
            "B1": "human FinQA gold programs converted to calculate() trajectories; separate files, never mixed into A1.",
        },
        "gold_label_use_in_a1": "FinQA exe_ans/program used ONLY as verification oracle and to select clean questions.",
        "layer_counts": layer_counts,
        "b1_construction_outcomes": b1_ledger,
        "config_digest": config_hash(cfg),
        "seed": seed,
        "split": {"val_fraction": data_cfg["val_fraction"], "method": "sha256(seed:id) hash bucket"},
        "test_set": "sealed: no test-derived example exists in any file (asserted); test read only for exclusion fingerprints",
        "provenance": extra_provenance,
        "redistribution": {
            "a1_train/a1_val": "contain gated Fino1-derived text and Llama/Qwen-generated text: keep private, do not publish",
            "b1_*": "FinQA-derived (CC-BY-4.0); publishable with attribution",
        },
    })
    write_json(paths["data"] / "manifest.json", manifest)
    checksums = "\n".join(f"{info['sha256']}  {Path(info['path']).name}" for info in manifest["files"].values())
    (paths["data"] / "SHA256SUMS").write_text(checksums + "\n", encoding="utf-8")
    return manifest, outputs


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------
def select_dev_subset(dev_records, size, seed):
    ordered = seeded_order(dev_records, seed)
    return ordered if not size else ordered[:size]


def evaluate_arm(label, generate_fn, render_prompt, records, cfg, out_dir, progress=None):
    states = run_episodes(records, generate_fn, render_prompt, max_turns=cfg["evaluation"]["max_turns"], progress=progress)
    scores = [score_episode(s) for s in states]
    metrics = aggregate(scores)
    metrics["arm"] = label
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / f"{label}_scores.jsonl", scores)
    write_jsonl(out_dir / f"{label}_traces.jsonl",
                [{"id": s["record"]["id"], "messages": s["messages"], "status": s["status"]} for s in states])
    write_json(out_dir / f"{label}_metrics.json", metrics)
    return metrics, scores, states


def failure_report(label, scores, states, per_category=2):
    by_id = {s["record"]["id"]: s for s in states}
    lines = [f"# Representative failures: {label}", ""]
    grouped = collections.defaultdict(list)
    for score in scores:
        if score["category"] != "correct":
            grouped[score["category"]].append(score)
    for category, items in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
        lines += [f"## {category} ({len(items)} questions)", ""]
        for score in items[:per_category]:
            state = by_id[score["id"]]
            lines += [f"**{score['id']}** gold={score['gold']} predicted={score['predicted']}",
                      f"Question: {state['record']['question']}", "```"]
            for message in state["messages"][2:]:
                calls = message.get("tool_calls")
                text = (message.get("content") or "")[:300]
                lines.append(f"[{message['role']}] {text}" + (f" CALL {calls[0]['function']}" if calls else ""))
            lines += ["```", ""]
    return "\n".join(lines)


def write_metrics_table(metrics_by_label, path):
    """Flatten nested metrics to CSV: one row per (arm, metric)."""
    rows = []
    for label, metrics in metrics_by_label.items():
        for group in ("accuracy", "tool_use"):
            for name, value in metrics[group].items():
                if isinstance(value, dict):
                    rows.append({"arm": label, "group": group, "metric": name, "value": value["accuracy"],
                                 "n": value["n"], "ci_low": value["wilson95"][0], "ci_high": value["wilson95"][1]})
                else:
                    rows.append({"arm": label, "group": group, "metric": name, "value": value,
                                 "n": metrics["n_questions"], "ci_low": None, "ci_high": None})
        for category, count in metrics["error_taxonomy"].items():
            rows.append({"arm": label, "group": "error_taxonomy", "metric": category, "value": count,
                         "n": metrics["n_questions"], "ci_low": None, "ci_high": None})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm", "group", "metric", "value", "n", "ci_low", "ci_high"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


# --------------------------------------------------------------------------
# sealed test gate
# --------------------------------------------------------------------------
def adapter_digest(adapter_dir):
    digest = hashlib.sha256()
    for name in sorted(os.listdir(adapter_dir)):
        if name.endswith(".safetensors"):
            with open(os.path.join(adapter_dir, name), "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def frozen_config_digest(cfg):
    """Config digest EXCLUDING the sealed_test switch (opening the test must not unfreeze it)."""
    return config_hash({k: v for k, v in cfg.items() if k != "sealed_test"})


def write_freeze(paths, cfg, adapter_dir, note):
    """Record the exact configuration, data and adapter that are being frozen."""
    freeze = {
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": note,
        "config_digest": frozen_config_digest(cfg),
        "a1_train_sha256": sha256_file(paths["data"] / "a1_train.jsonl"),
        "adapter_sha256": adapter_digest(adapter_dir),
    }
    write_json(paths["export"] / "FREEZE.json", freeze)
    return freeze


def check_freeze(paths, cfg, adapter_dir):
    """Raise unless the sealed test may be opened. Returns the freeze record."""
    if not cfg["sealed_test"]["run"]:
        raise PermissionError("sealed_test.run is false: the test split stays sealed.")
    path = paths["export"] / "FREEZE.json"
    if not path.exists():
        raise PermissionError("No FREEZE.json: freeze config, data and adapter before opening the test split.")
    freeze = read_json(path)
    current = {"config_digest": frozen_config_digest(cfg),
               "a1_train_sha256": sha256_file(paths["data"] / "a1_train.jsonl"),
               "adapter_sha256": adapter_digest(adapter_dir)}
    changed = [k for k, v in current.items() if freeze.get(k) != v]
    if changed:
        raise PermissionError(f"Frozen artifacts changed since FREEZE.json: {changed}. Re-freeze deliberately.")
    return freeze


# --------------------------------------------------------------------------
# restartability helpers and paired comparison
# --------------------------------------------------------------------------
def with_stage_cache(paths, name, digest, compute_fn):
    """Run ``compute_fn() -> JSON-serialisable`` once per (stage, digest).

    A re-run (after a kernel restart or a resumed Kaggle session) loads the
    stored result instead of recomputing, unless the digest changed.
    """
    path = paths["state"] / f"cache_{name}.json"
    if path.exists():
        stored = read_json(path)
        if stored.get("digest") == digest:
            return stored["value"], True
    value = compute_fn()
    write_json(path, {"digest": digest, "value": value})
    return value, False


def paired_comparison(scores_a, scores_b, key):
    """Exact two-sided sign test on questions where exactly one arm is correct.

    Returns counts and p-value; B is the 'treatment' (e.g. A1) and A the base.
    """
    from math import comb

    by_id = {s["id"]: s for s in scores_a}
    only_b = only_a = both = neither = 0
    for score in scores_b:
        other = by_id[score["id"]]
        a, b = bool(other[key]), bool(score[key])
        both += a and b
        neither += (not a) and (not b)
        only_b += b and not a
        only_a += a and not b
    n = only_a + only_b
    if n == 0:
        p_value = 1.0
    else:
        k = min(only_a, only_b)
        p_value = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"metric": key, "both_correct": both, "neither": neither,
            "only_treatment_correct": only_b, "only_base_correct": only_a,
            "discordant_pairs": n, "sign_test_p_two_sided": round(p_value, 6)}


def write_freeze_multi(paths, cfg, adapters, selection, note, extra=None):
    """Freeze ALL final artifacts: config, data files, every adapter, and the explicit arm/seed selection.

    ``adapters`` = {"A1/seed_42": adapter_dir, ...}; ``selection`` = {"A1": [42, 123, 456], ...} is the
    explicit statement of which configurations will be evaluated on the sealed test.
    """
    data_hashes = {name: sha256_file(paths["data"] / name) for name in sorted(os.listdir(paths["data"]))
                   if name.endswith(".jsonl")}
    freeze = {
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "note": note,
        "config_digest": frozen_config_digest(cfg), "selection": selection,
        "data_sha256": data_hashes, "adapters": {k: adapter_digest(v) for k, v in sorted(adapters.items())},
        "sealed_access_log": audit_sealed_log(paths), **(extra or {}),
    }
    write_json(paths["export"] / "FREEZE.json", freeze)
    return freeze


def check_freeze_multi(paths, cfg, adapters, confirmation, expected_confirmation="I_CONFIRM_FINAL_FREEZE"):
    """Raise unless the sealed test may be opened for the frozen selection. Returns the freeze record."""
    if confirmation != expected_confirmation:
        raise PermissionError("explicit confirmation string missing or wrong: the sealed test stays closed")
    if not cfg["sealed_test"]["run"]:
        raise PermissionError("sealed_test.run is false: the test split stays sealed.")
    path = paths["export"] / "FREEZE.json"
    if not path.exists():
        raise PermissionError("No FREEZE.json: freeze everything before opening the sealed test.")
    freeze = read_json(path)
    problems = []
    if freeze["config_digest"] != frozen_config_digest(cfg):
        problems.append("config")
    for name, digest in freeze["data_sha256"].items():
        if sha256_file(paths["data"] / name) != digest:
            problems.append(f"data:{name}")
    if set(adapters) != set(freeze["adapters"]):
        problems.append("adapter set differs from the frozen selection")
    for name, directory in adapters.items():
        if name in freeze["adapters"] and adapter_digest(directory) != freeze["adapters"][name]:
            problems.append(f"adapter:{name}")
    if audit_sealed_log(paths)["final_evaluation_reads"]:
        problems.append("the sealed test was already opened once (run it only once)")
    if problems:
        raise PermissionError(f"Frozen artifacts changed since FREEZE.json: {problems}")
    return freeze
