"""B2: student-aware trajectory selection (SmartAD Sec. 3.2, Eq. 3-4).

Score of a candidate trajectory under the UNTRAINED student theta_0:

    L_NLL(tau) = (1/M) * sum_{m=1..M} l(m),     l(m) = (1/|y(m)|) * sum_{y_j in y(m)} -log p_theta0(y_j | h_<j)

i.e. the macro-average over the M assistant turns of the mean per-token NLL of that turn, each token conditioned on the full
history (system prompt, tool schemas, question, earlier turns and tool observations). Because the model is causal, one forward
pass over the whole rendered conversation yields exactly these conditional probabilities. The selected trajectory per question
is ``argmin_k L_NLL`` among the VERIFIED candidates (ties: the smaller sample index k, so A1's own trajectory wins ties).
"""

import json
import math
import os

from a1.assemble import tool_trajectory_example
from a1.b2_segments import render_with_turns


def macro_turn_nll(token_nlls, turn_ids):
    """Macro-average over turns of the per-turn mean token NLL. Returns (score, per_turn_means)."""
    per_turn = {}
    for nll, turn in zip(token_nlls, turn_ids):
        if turn >= 0:
            per_turn.setdefault(turn, []).append(nll)
    if not per_turn:
        raise ValueError("no assistant tokens to score")
    means = [sum(values) / len(values) for _, values in sorted(per_turn.items())]
    return sum(means) / len(means), means


def candidate_conversation(record, trajectory_messages):
    """(messages, tools) exactly as the student sees them in training and evaluation."""
    example = tool_trajectory_example(record, trajectory_messages, "B2", "candidate", {}, {})
    return example["messages"], example["tools"]


def torch_scorer(model, tokenizer, max_len, autocast_dtype):
    """Scoring function backed by a (frozen, untrained) causal LM. GPU only; torch imported lazily."""
    def score(messages, tools):
        import torch
        import torch.nn.functional as F

        rendered = render_with_turns(tokenizer, messages, tools, max_len)
        if rendered["too_long"]:
            return {"too_long": True, "nll": None, "turn_nlls": None, "n_tokens": rendered["n_tokens"], "n_turns": rendered["n_turns"]}
        ids = torch.tensor([rendered["input_ids"]], device=model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=autocast_dtype):
            logits = model(input_ids=ids).logits[0, :-1]
        token_nll = F.cross_entropy(logits.float(), ids[0, 1:], reduction="none").tolist()
        per_token = [None] + token_nll                  # NLL of token i sits at index i (token 0 is never supervised)
        supervised = [(per_token[i], t) for i, t in enumerate(rendered["turn_ids"]) if t >= 0]
        score_value, per_turn = macro_turn_nll([a for a, _ in supervised], [b for _, b in supervised])
        return {"too_long": False, "nll": score_value, "turn_nlls": per_turn, "n_tokens": rendered["n_tokens"],
                "n_turns": rendered["n_turns"], "n_supervised": len(supervised)}
    return score


def read_scores(path):
    if not os.path.exists(path):
        return []
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def score_candidates(pool, train_by_id, score_fn, out_path, log=print, progress_every=100):
    """Score every candidate once; append each result immediately (resumable). Returns all score rows."""
    rows = read_scores(out_path)
    done = {(r["finqa_id"], r["k"]) for r in rows}
    todo = [(qid, c) for qid in sorted(pool) for c in pool[qid] if (qid, c["k"]) not in done]
    log(f"NLL scoring: {len(todo)} candidates to score ({len(done)} already scored)")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as sink:
        for index, (qid, candidate) in enumerate(todo, 1):
            messages, tools = candidate_conversation(train_by_id[qid], candidate["messages"])
            result = score_fn(messages, tools)
            row = {"finqa_id": qid, "k": candidate["k"], "source": candidate["source"], **result}
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            rows.append(row)
            if index % progress_every == 0:
                log(f"  scored {index}/{len(todo)}")
    return rows


def select_lowest_nll(pool, score_rows):
    """Per question: the verified candidate with the lowest student NLL.

    Returns (selection rows, selected {qid: candidate}). Candidates too long for the training window were not scored and
    cannot be selected; a question with no scorable candidate is reported as dropped (never silently invented).
    """
    by_key = {(r["finqa_id"], r["k"]): r for r in score_rows}
    selection, chosen = [], {}
    for qid in sorted(pool):
        scored = []
        for candidate in pool[qid]:
            row = by_key.get((qid, candidate["k"]))
            if row is not None and row.get("nll") is not None and math.isfinite(row["nll"]):
                scored.append((row["nll"], candidate["k"], candidate))
        a1 = by_key.get((qid, 0))
        entry = {"finqa_id": qid, "n_candidates": len(pool[qid]), "n_scored": len(scored),
                 "n_too_long": sum(bool((by_key.get((qid, c["k"])) or {}).get("too_long")) for c in pool[qid]),
                 "a1_nll": a1["nll"] if a1 else None}
        if not scored:
            entry.update(selected_k=None, selected_nll=None, status="dropped_no_scorable_candidate")
            selection.append(entry)
            continue
        nll, k, candidate = min(scored, key=lambda t: (t[0], t[1]))
        chosen[qid] = candidate
        entry.update(selected_k=k, selected_nll=nll, status="selected", a1_selected=(k == 0),
                     nll_gain_vs_a1=(entry["a1_nll"] - nll) if entry["a1_nll"] is not None else None)
        selection.append(entry)
    return selection, chosen


def selection_summary(selection):
    selected = [s for s in selection if s["status"] == "selected"]
    counts = {}
    for s in selected:
        counts[s["n_scored"]] = counts.get(s["n_scored"], 0) + 1
    gains = [s["nll_gain_vs_a1"] for s in selected if s.get("nll_gain_vs_a1") is not None]
    return {
        "questions": len(selection), "selected": len(selected),
        "dropped_no_scorable_candidate": len(selection) - len(selected),
        "dropped_questions": [{k: s.get(k) for k in ("finqa_id", "n_candidates", "n_too_long")} for s in selection if s["status"] != "selected"],
        "candidates_not_scored": sum(s["n_candidates"] - s["n_scored"] for s in selection),
        "candidates_too_long": sum(s.get("n_too_long", 0) for s in selection),
        "questions_where_a1_trajectory_was_replaced": sum(1 for s in selected if not s["a1_selected"]),
        "questions_where_a1_trajectory_was_kept": sum(1 for s in selected if s["a1_selected"]),
        "questions_with_only_the_a1_candidate": counts.get(1, 0),
        "scored_candidates_per_question": dict(sorted(counts.items())),
        "mean_scored_candidates": round(sum(s["n_scored"] for s in selected) / len(selected), 3) if selected else None,
        "mean_selected_nll": round(sum(s["selected_nll"] for s in selected) / len(selected), 4) if selected else None,
        "mean_a1_nll": round(sum(s["a1_nll"] for s in selected if s["a1_nll"] is not None) / max(1, sum(s["a1_nll"] is not None for s in selected)), 4) if selected else None,
        "mean_nll_gain_vs_a1": round(sum(gains) / len(gains), 4) if gains else None,
        "selected_k_distribution": dict(sorted({k: sum(1 for s in selected if s["selected_k"] == k) for k in {s["selected_k"] for s in selected}}.items())),
    }
