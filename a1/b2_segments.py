"""B2 (SmartAD-style): token segments, per-token loss weights and per-turn token groups.

SmartAD (Tang & Zhao, Findings of ACL 2026, Sec. 3.3) labels each supervised token ``reason``, ``action`` or ``final``
and weights the cross-entropy 1 : 1.5 : 2. Its action segments are the teacher's code blocks. This project's protocol has
Qwen-native ``<tool_call>`` blocks and a plain-text final answer, so the mapping (decided for B2, see docs/B2_DESIGN.md) is:

* ``action`` : every ``<tool_call> ... </tool_call>`` block of an assistant turn, plus that turn's closing end-of-turn token;
* ``final``  : the WHOLE last assistant message (explanation, ``FINAL ANSWER:`` line, end-of-turn token);
* ``reason`` : all remaining supervised assistant text (prose before a tool call);
* tool observations, user and system text are never supervised (label -100, weight 0), exactly as in A1.

Weights apply to the ``tool_trajectory`` layer only; every supervised token of any other layer has weight 1.0.
With ``weights = {reason: 1, action: 1, final: 1}`` the weighted loss equals A1's token-averaged loss exactly.
"""

from a1.chatdata import IGNORE_INDEX, assistant_spans, render_with_mask

SEGMENT_WEIGHTS = {"reason": 1.0, "action": 1.5, "final": 2.0}
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
_CODES = {None: 0, "reason": 1, "action": 2, "final": 3}
_NAMES = {1: "reason", 2: "action", 3: "final"}


def segment_char_codes(full, spans, messages):
    """Per-character segment code (0 = not assistant text) over the rendered conversation."""
    codes = bytearray(len(full))
    assistant_positions = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not assistant_positions:
        return codes
    last = assistant_positions[-1]
    for (start, end), position in zip(spans, assistant_positions):
        message = messages[position]
        if position == last and not message.get("tool_calls"):
            codes[start:end] = bytes([_CODES["final"]]) * (end - start)
            continue
        codes[start:end] = bytes([_CODES["reason"]]) * (end - start)
        cursor, block_end = start, start
        while True:
            open_at = full.find(TOOL_OPEN, cursor, end)
            if open_at < 0:
                break
            close_at = full.find(TOOL_CLOSE, open_at, end)
            block_end = end if close_at < 0 else close_at + len(TOOL_CLOSE)
            codes[open_at:block_end] = bytes([_CODES["action"]]) * (block_end - open_at)
            cursor = block_end
        if block_end > start:      # the turn's end-of-turn token follows the last call: it belongs to the action
            codes[block_end:end] = bytes([_CODES["action"]]) * (end - block_end)
    return codes


def _token_starts(tokenizer, full):
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    return list(encoded["input_ids"]), [start for start, _ in encoded["offset_mapping"]]


def render_with_segments(tokenizer, messages, tools=None, max_len=None, weights=None, weighted=True):
    """Like ``render_with_mask`` plus per-token ``weights`` and ``segments`` (aligned with ``input_ids``).

    ``weighted=False`` gives every supervised token weight 1.0 (used for non-tool layers).
    The returned ``input_ids`` / ``labels`` are exactly those of ``render_with_mask``.
    """
    weights = weights or SEGMENT_WEIGHTS
    rendered = render_with_mask(tokenizer, messages, tools, max_len)
    full, spans = assistant_spans(tokenizer, messages, tools)
    ids, starts = _token_starts(tokenizer, full)
    if ids != rendered["input_ids"]:
        raise ValueError("tokenization changed between the mask pass and the segment pass")
    codes = segment_char_codes(full, spans, messages)
    token_weights, token_segments = [], []
    for label, start in zip(rendered["labels"], starts):
        if label == IGNORE_INDEX:
            token_weights.append(0.0)
            token_segments.append(None)
            continue
        name = _NAMES.get(codes[start], "reason") if weighted else "reason"
        token_segments.append(name)
        token_weights.append(float(weights[name]) if weighted else 1.0)
    rendered["weights"] = token_weights
    rendered["segments"] = token_segments
    return rendered


def render_with_turns(tokenizer, messages, tools=None, max_len=None):
    """``render_with_mask`` plus ``turn_ids``: assistant-message index (0..M-1) of every supervised token, else -1."""
    rendered = render_with_mask(tokenizer, messages, tools, max_len)
    full, spans = assistant_spans(tokenizer, messages, tools)
    ids, starts = _token_starts(tokenizer, full)
    if ids != rendered["input_ids"]:
        raise ValueError("tokenization changed between the mask pass and the turn pass")
    turn_ids = []
    for label, start in zip(rendered["labels"], starts):
        turn = -1
        if label != IGNORE_INDEX:
            for index, (a, b) in enumerate(spans):
                if a <= start < b:
                    turn = index
                    break
        turn_ids.append(turn)
    rendered["turn_ids"] = turn_ids
    rendered["n_turns"] = len(spans)
    return rendered


def weighted_group_total(weights, labels):
    """Denominator of the weighted batch mean: sum of weights over positions that contribute to the shifted loss."""
    return sum(w for w, label in zip(weights[1:], labels[1:]) if label != IGNORE_INDEX)


def segment_summary(rendered):
    """Token counts per segment (for dataset statistics)."""
    counts = {"reason": 0, "action": 0, "final": 0}
    for segment in rendered["segments"]:
        if segment is not None:
            counts[segment] += 1
    return counts
