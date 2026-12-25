"""Few-shot demonstrations for the A0 few-shot baseline.

Demonstrations are complete, tool-executed trajectories on FinQA **train** questions (never dev/test),
chosen deterministically from already-verified trajectories. They are placed in the prompt only; the
base model's weights are untouched, and the demonstrations are excluded from scoring
(``run_episodes(prefix_messages=...)``).
"""

from a1.assemble import seeded_order


def trajectory_chars(messages):
    return sum(len(m.get("content") or "") for m in messages)


def select_fewshot(candidates, train_by_id, k=2, seed=42, max_chars=3500, forbidden_ids=()):
    """Pick ``k`` demonstrations from ``candidates`` = [{"id": finqa_id, "messages": [...]}, ...].

    Rules (all deterministic): the question must be a TRAIN record and not in ``forbidden_ids``
    (pass dev + test ids); the trajectory must have exactly one search_report then one calculate
    call and a final answer; it must be short; demonstrations must come from different reports.
    """
    forbidden = set(forbidden_ids)
    picked, reports = [], set()
    for item in seeded_order(list(candidates), seed, key=lambda c: c["id"]):
        record = train_by_id.get(item["id"])
        if record is None or item["id"] in forbidden:
            continue
        names = [c["function"]["name"] for m in item["messages"] for c in (m.get("tool_calls") or [])]
        if names != ["search_report", "calculate"]:
            continue
        if trajectory_chars(item["messages"]) > max_chars:
            continue
        report = record.get("filename")
        if report in reports:
            continue
        reports.add(report)
        picked.append({"finqa_id": item["id"], "question": record["question"], "messages": item["messages"]})
        if len(picked) == k:
            break
    if len(picked) < k:
        raise ValueError(f"only {len(picked)} suitable few-shot demonstrations found (need {k})")
    return picked


def fewshot_prefix(demonstrations):
    """Chat messages to insert between the system prompt and the real question."""
    prefix = []
    for demo in demonstrations:
        prefix.append({"role": "user", "content": demo["question"]})
        prefix.extend(demo["messages"])
    return prefix
