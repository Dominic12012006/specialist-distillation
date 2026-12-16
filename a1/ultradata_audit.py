"""Bounded, schema-aware audit of UltraData-SFT-Agent-2609 (Tool_Use).

Reads raw JSONL byte ranges (the viewer/Arrow loader fails on this dataset
because the ``tools`` field has inconsistent types across rows). Distinguishes
tools that are merely DEFINED from tools that are actually CALLED, which an
earlier name-based census conflated.
"""

import collections
import json
import re

REPO = "openbmb/UltraData-SFT-Agent-2609"
FINANCE_RE = re.compile(
    r"\b(stock|revenue|balance sheet|earnings|net income|profit|financial statement|"
    r"annual report|10-k|fiscal|ebitda|dividend|operating income)\b", re.IGNORECASE)
CALCULATOR_NAME_RE = re.compile(r"calc|arith|math_eval|evaluate_expression", re.IGNORECASE)


def shard_url(part, total=9):
    return (f"https://huggingface.co/datasets/{REPO}/resolve/main/data/Tool_Use/"
            f"Tool_Use_part-{part}-of-{total}.jsonl")


def fetch_head(url, nbytes, token=None, timeout=120):
    """Download the first ``nbytes`` bytes of a file with an HTTP Range request."""
    import requests  # lazy

    headers = {"Range": f"bytes=0-{nbytes - 1}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    response.raise_for_status()
    return response.content


def parse_complete_lines(blob):
    """Parse JSONL rows from a truncated byte blob (drops the cut last line)."""
    rows, bad = [], 0
    lines = blob.split(b"\n")[:-1]
    for line in lines:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return rows, bad


def audit_rows(rows):
    sources = collections.Counter()
    defined = collections.Counter()
    called = collections.Counter()
    roles = collections.Counter()
    tools_types = collections.Counter()
    char_lengths, message_counts = [], []
    finance_rows = calculator_defined_rows = calculator_called_rows = 0
    for row in rows:
        sources[row.get("source")] += 1
        tools = row.get("tools")
        tools_types[type(tools).__name__] += 1
        names = []
        if isinstance(tools, list):
            for tool in tools:
                try:
                    names.append(tool["function"]["name"])
                except (KeyError, TypeError):
                    names.append("<malformed>")
        defined.update(names)
        messages = row.get("messages") or []
        message_counts.append(len(messages))
        char_lengths.append(len(json.dumps(row, ensure_ascii=False)))
        row_called = []
        for message in messages:
            roles[message.get("role")] += 1
            for call in message.get("tool_calls") or []:
                try:
                    row_called.append(call["function"]["name"])
                except (KeyError, TypeError):
                    row_called.append("<malformed>")
        called.update(row_called)
        if any(CALCULATOR_NAME_RE.search(n) for n in names):
            calculator_defined_rows += 1
        if any(CALCULATOR_NAME_RE.search(n) for n in row_called):
            calculator_called_rows += 1
        user_text = " ".join(str(m.get("content")) for m in messages if m.get("role") == "user")
        if FINANCE_RE.search(user_text):
            finance_rows += 1

    def pct(values, q):
        ordered = sorted(values)
        return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None

    return {
        "rows": len(rows),
        "sources": dict(sources),
        "tools_field_types": dict(tools_types),
        "roles": dict(roles),
        "calculator_like_tool_defined_rows": calculator_defined_rows,
        "calculator_like_tool_called_rows": calculator_called_rows,
        "finance_keyword_rows_in_user_turns": finance_rows,
        "most_called_tools": called.most_common(10),
        "n_messages_p50_p90_max": [pct(message_counts, .5), pct(message_counts, .9), max(message_counts, default=None)],
        "json_chars_p50_p90_max": [pct(char_lengths, .5), pct(char_lengths, .9), max(char_lengths, default=None)],
    }
