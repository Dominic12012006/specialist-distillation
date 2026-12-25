#!/usr/bin/env python3
"""Diagnose why Fino1 rows failed to align to FinQA. AGGREGATE STATISTICS ONLY.

Run where you legitimately have access to the gated dataset (needs HF_TOKEN in the
environment, or pass --parquet to a local copy), e.g. on Kaggle:

    python3 scripts/diagnose_fino1_alignment.py \
        --repo /kaggle/working/a1_project \
        --finqa-dir /kaggle/working/a1_work/processed \
        --out /kaggle/working/fino1_diagnostic.json

Design guarantees (unit-tested):
* The output JSON contains only counts, fractions, percentiles, booleans and
  fixed explanatory strings written in this file. No Fino1 text, FinQA text,
  question, context or answer is ever printed or stored.
* Only FinQA ``train.jsonl`` and ``dev.jsonl`` are read. The sealed test file is
  never opened; a match to dev is reported, a match to train is reported, and
  "matches neither" is reported (which could mean test OR a different source).
* No secret is printed or written (the token is read from the environment).
"""
import argparse
import collections
import json
import os
import re
import sys


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def dist(values):
    return {"n": len(values), "p05": pct(values, .05), "p50": pct(values, .5), "p95": pct(values, .95),
            "max": max(values) if values else None}


def diagnose(rows, records, norm_text, number_keys, split_prompt):
    """rows: list of dict (4 Fino1 columns). records: FinQA train/dev records."""
    out = {"fino1": {}, "hypotheses": {}, "likely_causes": []}
    n = len(rows)
    columns = collections.Counter(k for r in rows for k in r)
    out["fino1"]["rows"] = n
    out["fino1"]["columns"] = dict(columns)
    for col in sorted(columns):
        vals = [r.get(col) for r in rows]
        out["fino1"][f"missing_or_empty[{col}]"] = sum(v is None or (isinstance(v, str) and not v.strip()) for v in vals)
        out["fino1"][f"non_string[{col}]"] = sum(v is not None and not isinstance(v, str) for v in vals)
    qcol = "Open-ended Verifiable Question"
    prompts = [r.get(qcol) if isinstance(r.get(qcol), str) else "" for r in rows]
    out["fino1"]["prompt_length_chars"] = dist([len(x) for x in prompts])

    markers = {"question:": r"question\s*:", "context:": r"context\s*:", "table": r"\btable\b", "answer:": r"answer\s*:"}
    out["fino1"]["prompts_containing_marker_word"] = {
        k: sum(bool(re.search(v, x, re.I)) for x in prompts) for k, v in markers.items()}
    nq = [len(re.findall(markers["question:"], x, re.I)) for x in prompts]
    out["fino1"]["question_marker_count_distribution"] = dict(collections.Counter(nq).most_common(6))

    # structure after / before the LAST 'Question:' marker (current split rule)
    tails, heads = [], []
    for x in prompts:
        ctx, q = split_prompt(x)
        if q is not None:
            tails.append(q)
            heads.append(ctx)
    out["fino1"]["rows_with_question_marker"] = len(tails)
    out["fino1"]["tail_after_last_marker_chars"] = dist([len(t) for t in tails])
    out["fino1"]["tail_multiline_fraction"] = round(sum("\n" in t.strip() for t in tails) / max(1, len(tails)), 4)
    out["fino1"]["tail_ends_with_question_mark_fraction"] = round(sum(t.strip().endswith("?") for t in tails) / max(1, len(tails)), 4)
    out["fino1"]["context_part_numbers_p50"] = pct([len(number_keys(h)) for h in heads], .5)
    out["fino1"]["prompts_with_fewer_than_8_numbers"] = sum(len(number_keys(x)) < 8 for x in prompts)

    # reference index of FinQA questions and number sets
    by_q = collections.defaultdict(list)
    for i, r in enumerate(records):
        by_q[norm_text(r["question"])].append(i)
    qs = [q for q in by_q if len(q) >= 20]
    norm_prompts = [norm_text(x) for x in prompts]

    h = out["hypotheses"]
    h["H1_current_rule_exact_question_match"] = sum(norm_text(t) in by_q for t in tails)
    first = []
    for x in prompts:
        m = re.search(markers["question:"], x, re.I)
        first.append(x[m.end():] if m else "")
    h["H2_first_marker_tail_exact_match"] = sum(norm_text(t) in by_q for t in first)
    h["H3_first_line_of_tail_matches"] = sum(norm_text(t.strip().split("\n")[0]) in by_q for t in tails)
    h["H4_question_is_substring_of_prompt (any FinQA question)"] = sum(any(q in p for q in qs) for p in norm_prompts)
    h["H5_prompt_starts_with_a_FinQA_question"] = sum(any(p.startswith(q) for q in qs) for p in norm_prompts)

    # question-independent numeric alignment (does the context come from FinQA at all?)
    rec_numbers = []
    inverted = collections.defaultdict(list)
    for i, r in enumerate(records):
        rows_txt = " ".join(" ".join(map(str, row)) for row in r["report"].get("table", []) if isinstance(row, list))
        s = number_keys(" ".join([*r["report"].get("pre_text", []), rows_txt, *r["report"].get("post_text", [])]))
        rec_numbers.append(s)
        for k in s:
            inverted[k].append(i)
    sims, best_split = [], collections.Counter()
    for x in prompts:
        pn = number_keys(x)
        if len(pn) < 8:
            sims.append(None)
            continue
        votes = collections.Counter()
        for k in pn:
            ids = inverted.get(k)
            if ids and len(ids) <= 25:
                votes.update(ids)
        best, best_i = 0.0, None
        for i, _ in votes.most_common(10):
            u = rec_numbers[i] | pn
            j = len(rec_numbers[i] & pn) / len(u)
            if j > best:
                best, best_i = j, i
        sims.append(best)
        if best >= 0.85 and best_i is not None:
            best_split[records[best_i]["split"]] += 1
    valid = [s for s in sims if s is not None]
    h["H6_numeric_context_jaccard>=0.85_with_a_train_or_dev_record"] = sum(s >= 0.85 for s in valid)
    h["H6_best_match_split"] = dict(best_split)
    h["H6_numeric_jaccard_distribution"] = dist(valid)

    # rule-based interpretation (strings are fixed text from this file)
    causes = out["likely_causes"]
    num_h6 = h["H6_numeric_context_jaccard>=0.85_with_a_train_or_dev_record"]
    if h["H1_current_rule_exact_question_match"] == 0 and (h["H2_first_marker_tail_exact_match"] or h["H3_first_line_of_tail_matches"]):
        causes.append("The question is present but the 'last Question:' split captures extra trailing text: split rule needs adjusting.")
    if h["H1_current_rule_exact_question_match"] == 0 and h["H5_prompt_starts_with_a_FinQA_question"] > 0.5 * n:
        causes.append("The question precedes the context (question-first layout): the split rule is wrong for this format.")
    if h["H1_current_rule_exact_question_match"] == 0 and h["H4_question_is_substring_of_prompt (any FinQA question)"] > 0.5 * n \
            and not (h["H2_first_marker_tail_exact_match"] or h["H3_first_line_of_tail_matches"]):
        causes.append("FinQA questions appear inside prompts but not at the marker: marker-less or differently-labelled layout.")
    if h["H4_question_is_substring_of_prompt (any FinQA question)"] < 0.05 * n and num_h6 < 0.05 * n:
        causes.append("Neither questions nor report numbers match FinQA train/dev: rows likely come from the test split, a "
                      "different FinQA revision/preprocessing, or have rewritten questions/contexts. A test-overlap check is NOT "
                      "possible here without opening the sealed split; treat Fino1 as unusable unless provenance is established.")
    if num_h6 > 0.2 * n and h["H4_question_is_substring_of_prompt (any FinQA question)"] < 0.05 * n:
        causes.append("Contexts match FinQA reports numerically but questions were rewritten/paraphrased: question-text alignment "
                      "cannot work; alignment would need to be re-designed (a methodology decision, not a bug fix).")
    if out["fino1"]["rows_with_question_marker"] < 0.5 * n:
        causes.append("Most prompts lack a 'Question:' marker; the parser falls back to substring search and finds nothing.")
    if not causes:
        causes.append("No single rule-based cause identified; inspect the aggregate hypotheses manually.")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="repo root (for importing a1 helpers)")
    ap.add_argument("--finqa-dir", required=True, help="dir containing train.jsonl and dev.jsonl (NOT the sealed test)")
    ap.add_argument("--parquet", help="local Fino1 train.parquet; otherwise downloaded with HF_TOKEN from the environment")
    ap.add_argument("--revision", default="28a91882b67e0bdfce71501513c6c389932ebc96")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.repo)
    from a1.fino1_audit import _number_keys, split_prompt
    from a1.finqa_data import norm_text, read_jsonl

    records = read_jsonl(os.path.join(args.finqa_dir, "train.jsonl")) + read_jsonl(os.path.join(args.finqa_dir, "dev.jsonl"))
    path = args.parquet
    if not path:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download("TheFinAI/Fino1_Reasoning_Path_FinQA", "data/train.parquet", repo_type="dataset",
                               revision=args.revision, token=os.environ.get("HF_TOKEN"))
    import pandas as pd
    rows = pd.read_parquet(path).to_dict("records")
    report = diagnose(rows, records, norm_text, _number_keys, split_prompt)
    report["finqa_reference_records"] = {"train_and_dev": len(records), "sealed_test_read": False}
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
