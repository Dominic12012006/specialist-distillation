#!/usr/bin/env python3
"""Read-only audit of the extracted Kaggle outputs of the A1 pilot.

    python3 -I scripts/audit_a1_outputs.py <repo_root> <a1_work_dir> <results_json>

Guarantees: never opens anything under ``sealed/`` (hard guard), never modifies
or deletes existing files, and only writes ``results_json``. Everything is
re-derived from raw files (trajectories are re-executed with the real tools,
metrics are recomputed from per-question scores, traces are re-scored).
"""

import collections
import hashlib
import json
import math
import os
import re
import struct
import sys
import zipfile

REPO, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO)

import yaml  # noqa: E402

from a1.assemble import config_hash, validate_example  # noqa: E402
from a1.eval_harness import aggregate  # noqa: E402
from a1.finqa_data import read_jsonl as _read_jsonl  # noqa: E402
from a1.language_core import build_blocklist, ngram_hashes  # noqa: E402
from a1.pipeline import adapter_digest, paired_comparison, select_dev_subset  # noqa: E402
from a1.protocol import answers_match, extract_final_answer  # noqa: E402
from a1.verify_traj import verify_trajectory  # noqa: E402

R = {}


def guard(path):
    if "sealed" in os.path.normpath(path).split(os.sep):
        raise PermissionError("audit must never open the sealed test split: " + path)
    return path


def read_jsonl(path):
    return _read_jsonl(guard(path))


def load_json(path):
    with open(guard(path), encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(guard(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def p(*parts):
    return os.path.join(WORK, *parts)


def audit_checksums():
    out = {}
    manifest = load_json(p("data", "manifest.json"))
    sums = {}
    for line in open(p("data", "SHA256SUMS"), encoding="utf-8"):
        digest, name = line.split()
        sums[name] = digest
    files = {}
    for label, info in manifest["files"].items():
        name = os.path.basename(info["path"])
        actual = sha256_file(p("data", name))
        files[label] = {"manifest_sha_ok": actual == info["sha256"], "sums_file_ok": sums.get(name) == actual,
                        "records_declared": info["records"],
                        "records_actual": sum(1 for _ in open(p("data", name), encoding="utf-8")),
                        "sha256": actual}
    out["data_files"] = files
    record = load_json(p("export", "EXPERIMENT_RECORD.json"))
    out["experiment_record_matches_manifest"] = all(
        record["data_manifest"][k] == v["sha256"] for k, v in manifest["files"].items())
    out["adapter_sha_matches_record"] = adapter_digest(p("train", "adapter_final")) == record["adapter_sha256"]
    out["checkpoint_adapter_equals_final"] = {
        d: sha256_file(p("train", "checkpoints", d, "adapter", "adapter_model.safetensors"))
        == sha256_file(p("train", "adapter_final", "adapter_model.safetensors"))
        for d in sorted(os.listdir(p("train", "checkpoints"))) if d.startswith("step_")}
    cfg = yaml.safe_load(open(p("export", "config_used.yaml"), encoding="utf-8"))
    out["config_digest_recomputed"] = config_hash(cfg)
    out["config_digest_recorded"] = record["config_digest"]
    out["config_digest_matches"] = config_hash(cfg) == record["config_digest"]
    pm = load_json(p("processed", "manifest.json"))
    out["processed_train_matches_manifest"] = sha256_file(p("processed", "train.jsonl")) == pm["statistics"]["train"]["output_sha256"]
    out["processed_dev_matches_manifest"] = sha256_file(p("processed", "dev.jsonl")) == pm["statistics"]["dev"]["output_sha256"]
    out["finqa_source_sha256"] = pm["source_sha256"]
    out["adapter_sha256"] = record["adapter_sha256"]
    R["checksums"] = out
    return cfg, record


def audit_data(cfg):
    train = {r["id"]: r for r in read_jsonl(p("processed", "train.jsonl"))}
    dev = {r["id"]: r for r in read_jsonl(p("processed", "dev.jsonl"))}
    pool = set(load_json(p("audit", "train_pool_ids.json")))
    flagged = load_json(p("audit", "flagged_train_ids.json"))
    out = {"train_pool_size": len(pool), "flagged_train_ids": len(flagged),
           "pool_subset_of_train": pool <= set(train), "pool_disjoint_from_flagged": not (pool & set(flagged))}

    ledger = read_jsonl(p("teacher", "ledger.jsonl"))
    accepted = read_jsonl(p("teacher", "accepted.jsonl"))
    summary = load_json(p("teacher", "summary.json"))
    statuses = collections.Counter(e["status"] for e in ledger)
    reverify = collections.Counter()
    for item in accepted:
        verdict = verify_trajectory(train[item["id"]], item["messages"])
        reverify["accepted" if verdict["accepted"] else "REJECTED:" + ",".join(verdict["reasons"])] += 1
    out["teacher"] = {
        "summary": {k: summary[k] for k in ("model", "attempted", "verified", "pass_rate")},
        "ledger_status_counts": dict(statuses),
        "ledger_matches_summary": statuses.get("verified", 0) == summary["verified"] == len(accepted)
        and len(ledger) == summary["attempted"],
        "accepted_ids_in_clean_pool": all(i["id"] in pool for i in accepted),
        "accepted_unique": len({i["id"] for i in accepted}) == len(accepted),
        "independent_reverification": dict(reverify),
        "tool_calls_per_trajectory": dict(collections.Counter(i["checks"]["n_tool_calls"] for i in accepted)),
        "attempted_ids_in_pool": all(e["id"] in pool for e in ledger),
    }
    models_req, models_resp, finish, n, keys = collections.Counter(), collections.Counter(), collections.Counter(), 0, set()
    ctoks, resp_keys = 0, collections.Counter()
    for line in open(p("teacher", "cache", "teacher_requests.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n += 1
        keys.add(e["key"])
        models_req[e["request"].get("model")] += 1
        models_resp[e["response"].get("model")] += 1
        finish[e["response"].get("finish_reason")] += 1
        ctoks += (e["response"].get("usage") or {}).get("completion_tokens") or 0
        resp_keys.update(e["response"].keys())
    out["teacher_cache"] = {"entries": n, "unique_keys": len(keys), "request_models": dict(models_req),
                            "response_models": dict(models_resp), "finish_reasons": dict(finish),
                            "total_completion_tokens": ctoks, "response_fields": dict(resp_keys),
                            "provider_recorded_in_cache": "NO: cache stores model name only, not base_url/provider"}

    a1 = {"train": read_jsonl(p("data", "a1_train.jsonl")), "val": read_jsonl(p("data", "a1_val.jsonl"))}
    allx = a1["train"] + a1["val"]
    ids = [e["id"] for e in allx]
    schema_ok = True
    for e in allx:
        try:
            validate_example(e)
        except Exception:  # noqa: BLE001
            schema_ok = False
    dev_blocklist = build_blocklist([r["question"] for r in dev.values()])
    lang_overlap_dev = sum(
        bool(ngram_hashes(next(m["content"] for m in e["messages"] if m["role"] == "user")) & dev_blocklist)
        for e in allx if e["layer"] == "language_core")
    tool = [e for e in allx if e["layer"] == "tool_trajectory"]
    tool_reverify = collections.Counter()
    for e in tool:
        v = verify_trajectory(train[e["finqa_id"]], e["messages"][2:])
        tool_reverify["accepted" if v["accepted"] else "REJECTED"] += 1
    out["a1"] = {
        "records": {"train": len(a1["train"]), "val": len(a1["val"])},
        "layers": dict(collections.Counter(e["layer"] for e in allx)),
        "layers_train": dict(collections.Counter(e["layer"] for e in a1["train"])),
        "language_subsets": dict(collections.Counter(e["source"].get("subset") for e in allx if e["layer"] == "language_core")),
        "unique_ids": len(ids) == len(set(ids)), "schema_valid": schema_ok,
        "arms": dict(collections.Counter(e["arm"] for e in allx)),
        "verification_status": dict(collections.Counter(e["verification"]["status"] for e in allx)),
        "domain_reasoning_examples": sum(e["layer"] == "domain_reasoning" for e in allx),
        "fino1_sourced_examples": sum("Fino1" in json.dumps(e["source"]) for e in allx),
        "finqa_ids_in_dev": sum(e.get("finqa_id") in dev for e in allx),
        "finqa_ids_outside_clean_pool": sum(e.get("finqa_id") not in pool for e in allx if e["layer"] != "language_core"),
        "tool_examples_equal_teacher_accepted": {e["finqa_id"] for e in tool} == {i["id"] for i in accepted},
        "tool_examples_reverified": dict(tool_reverify),
        "language_overlap_with_dev_questions_8gram": lang_overlap_dev,
        "val_fraction_actual": round(len(a1["val"]) / len(allx), 4),
        "gold_program_leak_check_tool_examples": sum(
            ("subtract(" in json.dumps(e["messages"]) or "divide(" in json.dumps(e["messages"])) for e in tool),
    }
    b1 = read_jsonl(p("data", "b1_full.jsonl"))
    b1_re = collections.Counter()
    for e in b1:
        b1_re["accepted" if verify_trajectory(train[e["finqa_id"]], e["messages"][2:])["accepted"] else "REJECTED"] += 1
    sm = read_jsonl(p("data", "b1_size_matched.jsonl"))
    out["b1"] = {"records": len(b1), "reverified": dict(b1_re), "arms": dict(collections.Counter(e["arm"] for e in b1)),
                 "ids_in_dev": sum(e["finqa_id"] in dev for e in b1), "ids_outside_pool": sum(e["finqa_id"] not in pool for e in b1),
                 "size_matched_records": len(sm), "size_matched_is_prefix": [e["id"] for e in sm] == [e["id"] for e in b1[:len(sm)]],
                 "no_b1_id_in_a1": not ({e["id"] for e in b1} & set(ids)),
                 "question_overlap_with_a1_tool": len({e["finqa_id"] for e in b1} & {e["finqa_id"] for e in tool})}
    # fino1 ledger fields (aggregate only)
    fl = read_jsonl(p("audit", "fino1_ledger.jsonl"))
    out["fino1_ledger"] = {"rows": len(fl), "fields": sorted(set().union(*[set(x) for x in fl])),
                           "reasons": dict(collections.Counter(x["reason"] for x in fl))}
    R["data"] = out
    return train, dev


def read_safetensors_header(path):
    with open(path, "rb") as handle:
        (n,) = struct.unpack("<Q", handle.read(8))
        return json.loads(handle.read(n))


def audit_training(cfg):
    log = read_jsonl(p("train", "train_log.jsonl"))
    result = load_json(p("train", "train_result.json"))
    losses = [e["train_loss"] for e in log]
    vals = [(e["step"], e["val_loss"]) for e in log if e.get("val_loss") is not None]
    head = read_safetensors_header(p("train", "adapter_final", "adapter_model.safetensors"))
    tensors = {k: v for k, v in head.items() if k != "__metadata__"}
    n_params = sum(int(math.prod(v["shape"])) for v in tensors.values())
    acfg = load_json(p("train", "adapter_final", "adapter_config.json"))
    lora = cfg["training"]["lora"]
    ranks = {v["shape"][0] for k, v in tensors.items() if "lora_A" in k}
    tok_files = sorted(os.listdir(p("train", "adapter_final")))
    R["training"] = {
        "status": result["status"], "steps_logged": len(log), "total_steps": result["total_steps"],
        "steps_consistent": [e["step"] for e in log] == list(range(1, len(log) + 1)) == list(range(1, result["total_steps"] + 1)),
        "n_train_n_val": [result["n_train"], result["n_val"]], "dropped": result["dropped"],
        "train_loss_first3": [round(x, 4) for x in losses[:3]], "train_loss_last3": [round(x, 4) for x in losses[-3:]],
        "train_loss_first5_mean": round(sum(losses[:5]) / 5, 4), "train_loss_last5_mean": round(sum(losses[-5:]) / 5, 4),
        "any_nonfinite_loss": any(not math.isfinite(x) for x in losses),
        "val_losses": [(s, round(v, 4)) for s, v in vals], "grad_norm_max": round(max(e["grad_norm"] for e in log), 3),
        "elapsed_s_last": log[-1]["elapsed_s"], "epochs_in_log": sorted({e["epoch"] for e in log}),
        "precision": result["precision"],
        "adapter": {"tensors": len(tensors), "dtypes": dict(collections.Counter(v["dtype"] for v in tensors.values())),
                    "params": n_params, "lora_A_ranks": sorted(ranks),
                    "config": {k: acfg.get(k) for k in ("base_model_name_or_path", "r", "lora_alpha", "lora_dropout",
                                                         "target_modules", "task_type", "peft_type")},
                    "config_matches_yaml": acfg.get("r") == lora["r"] and acfg.get("lora_alpha") == lora["alpha"]
                    and sorted(acfg.get("target_modules", [])) == sorted(lora["target_modules"]),
                    "has_nan_inf_check": "not checked (header only; no tensor load)"},
        "tokenizer_files_present": [f for f in tok_files if f in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                                                                   "merges.txt", "chat_template.jinja", "special_tokens_map.json")],
    }


def audit_eval(dev, cfg):
    out = {}
    ids = load_json(p("eval", "dev_subset_ids.json"))
    expected = [r["id"] for r in select_dev_subset(list(dev.values()), cfg["evaluation"]["dev_subset_size"], cfg["experiment"]["seed"])]
    out["subset_ids_reproduce"] = ids["ids"] == expected
    scores = {a: read_jsonl(p("eval", a + "_scores.jsonl")) for a in ("A0", "A1")}
    metrics = {a: load_json(p("eval", a + "_metrics.json")) for a in ("A0", "A1")}
    for arm in ("A0", "A1"):
        rec = json.loads(json.dumps(aggregate(scores[arm])))  # normalise tuples -> lists
        out[arm + "_metrics_recomputed_match"] = all(rec[k] == metrics[arm][k] for k in ("n_questions", "accuracy", "tool_use", "error_taxonomy"))
        out[arm + "_ids_match_subset"] = sorted(s["id"] for s in scores[arm]) == sorted(ids["ids"])
    paired_stored = load_json(p("eval", "paired_comparison.json"))
    out["paired_recomputed_match"] = [paired_comparison(scores["A0"], scores["A1"], x["metric"]) for x in paired_stored] == paired_stored
    out["same_subset_digest"] = metrics["A0"]["subset_digest"] == metrics["A1"]["subset_digest"]

    rescored = {}
    for arm in ("A0", "A1"):
        traces = {t["id"]: t for t in read_jsonl(p("eval", arm + "_traces.jsonl"))}
        sc = {s["id"]: s for s in scores[arm]}
        mism, first_q, calc = collections.Counter(), 0, 0
        for rid, trace in traces.items():
            record = dev[rid]
            final = trace["messages"][-1]
            answered = trace["status"] == "answered" and final["role"] == "assistant" and not final.get("tool_calls")
            ans, strict = extract_final_answer(final["content"]) if answered else (None, False)
            strict_ok = bool(answered and strict and answers_match(ans, record["execution_answer"]))
            ver = verify_trajectory(record, trace["messages"][2:])["accepted"] if answered else False
            mism["strict_mismatch"] += strict_ok != sc[rid]["correct_strict"]
            mism["verified_mismatch"] += ver != sc[rid]["trajectory_verified"]
            calls = [c["function"] for m in trace["messages"] for c in (m.get("tool_calls") or [])]
            q = [c["arguments"].get("query") for c in calls if c["name"] == "search_report"]
            first_q += bool(q) and q[0] == record["question"]
            calc += any(c["name"] == "calculate" for c in calls)
        rescored[arm] = {"n": len(traces), "mismatches": dict(mism), "first_search_query_equals_question": first_q,
                         "traces_with_calculate": calc}
    out["rescoring"] = rescored

    def shape(r):
        steps = len(re.findall(r"\w+\(", r["program"]))
        kind = "yes_no" if str(r["execution_answer"]).lower() in ("yes", "no") else "numeric"
        return f"{kind}/{'1' if steps == 1 else '2' if steps == 2 else '3+'}-step"
    cat = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for arm in ("A0", "A1"):
        for s in scores[arm]:
            k = shape(dev[s["id"]])
            cat[k][arm][1] += 1
            cat[k][arm][0] += s["correct_strict"]
    out["by_program_shape_correct_strict"] = {k: {a: f"{v[0]}/{v[1]}" for a, v in d.items()} for k, d in sorted(cat.items())}
    out["label_status_in_subset"] = dict(collections.Counter(s["label_status"] for s in scores["A1"]))
    out["a1_max_turns_ids"] = [s["id"] for s in scores["A1"] if s["category"] == "max_turns_no_answer"]
    out["a1_failed_calls"] = sum(s["n_calls"] - s["n_successful_calls"] for s in scores["A1"])
    out["a1_failed_call_error_types"] = dict(collections.Counter(
        s["category"] for s in scores["A1"] if s["category"] != "correct"))
    out["calls_per_question"] = {a: collections.Counter(s["n_calls"] for s in scores[a]).most_common() for a in scores}
    out["a0_correct_strict_ids"] = [s["id"] for s in scores["A0"] if s["correct_strict"]]
    out["a1_correct_strict_ids"] = [s["id"] for s in scores["A1"] if s["correct_strict"]]
    out["a1_correct_but_not_verified"] = [s["id"] for s in scores["A1"] if s["correct_strict"] and not s["trajectory_verified"]]
    out["subset_overlap_with_teacher_train_questions"] = None
    out["metrics"] = metrics
    R["eval"] = out


SECRET_RE = re.compile(r"(hf_[A-Za-z0-9]{20,}|gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_\-]{24,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9_\-\.]{20,})")
GATED_MARKERS = ("Complex_CoT", "Ground-True Answer", "Open-ended Verifiable Question", "Please answer the given financial question")


def audit_archives():
    out = {}
    base = os.path.dirname(WORK)
    zpath = os.path.join(base, "a1_artifacts_shareable.zip")
    z = zipfile.ZipFile(zpath)
    texty = (".json", ".jsonl", ".md", ".txt", ".yaml", ".csv", ".jinja")
    FORBIDDEN = ("a1_train", "a1_val", "_private_gated", "sealed", "processed/", "raw/", "teacher_requests", "checkpoints", "trainer_state")
    names, forbidden, secrets, gated = [], [], [], []
    user_prompts = 0
    for info in z.infolist():
        if info.is_dir():
            continue
        names.append(info.filename)
        if any(f in info.filename for f in FORBIDDEN):
            forbidden.append(info.filename)
        if info.filename.endswith(texty):
            text = z.read(info.filename).decode("utf-8", "replace")
            if SECRET_RE.search(text):
                secrets.append(info.filename)
            if any(m in text for m in GATED_MARKERS):
                gated.append(info.filename)
            if info.filename.endswith("cache_language_core.json"):
                user_prompts = text.count('"role": "user"')
    out.update({"zip_path": zpath, "zip_files": len(names), "zip_forbidden_names": forbidden,
                "zip_secret_pattern_hits": secrets, "zip_gated_marker_hits": gated,
                "zip_has_language_core_text_cache": "state/cache_language_core.json" in names,
                "zip_language_core_user_prompts": user_prompts,
                "zip_adapter_files": [n for n in names if "adapter_final" in n]})
    fl_keys = set()
    for line in z.read("audit/fino1_ledger.jsonl").decode().splitlines():
        fl_keys |= set(json.loads(line))
    out["fino1_ledger_fields_in_zip"] = sorted(fl_keys)
    shareable_dir = os.path.join(base, "..", "a1_artifacts_shareable")
    extracted = set()
    for root, _, files in os.walk(shareable_dir):
        for f in files:
            extracted.add(os.path.relpath(os.path.join(root, f), shareable_dir))
    out["extracted_dir_equals_zip"] = extracted == set(names)
    out["extracted_only"] = sorted(extracted - set(names))[:5]
    out["zip_only"] = sorted(set(names) - extracted)[:5]
    leaks = []
    for root, dirs, files in os.walk(WORK):
        dirs[:] = [d for d in dirs if d not in ("sealed", "raw", "checkpoints")]
        for f in files:
            fp = os.path.join(root, f)
            if f.endswith(texty) and os.path.getsize(fp) < 60_000_000:
                if SECRET_RE.search(open(fp, encoding="utf-8", errors="replace").read()):
                    leaks.append(os.path.relpath(fp, WORK))
    out["private_workdir_secret_pattern_hits"] = leaks
    R["archives"] = out


def main():
    cfg, record = audit_checksums()
    train, dev = audit_data(cfg)
    audit_training(cfg)
    audit_eval(dev, cfg)
    audit_archives()
    R["experiment_record_checks"] = record["checks"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as handle:
        json.dump(R, handle, indent=2, default=str)
    print("written", OUT)


if __name__ == "__main__":
    main()
