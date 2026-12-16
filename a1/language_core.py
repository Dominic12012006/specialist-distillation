"""Language-core layer: filtering, decontamination and deterministic sampling.

Source: HuggingFaceTB/smoltalk new subsets (Apache-2.0): smol-constraints,
smol-rewrite, smol-summarize, smol-magpie-ultra. Rows are teacher-generated
(by the dataset authors); we only filter, we do not re-label.
"""

import collections
import hashlib
import re

BANNED_SUBSTRINGS = ("<tool_call>", "<tool_response>", "FINAL ANSWER", "<|im_", "search_report(")
MAX_USER_CHARS = 3500
MAX_ASSISTANT_CHARS = 2500


def _words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def ngram_hashes(text, n=8):
    words = _words(text)
    if len(words) < n:
        return {hashlib.md5(" ".join(words).encode()).hexdigest()} if words else set()
    return {hashlib.md5(" ".join(words[i:i + n]).encode()).hexdigest() for i in range(len(words) - n + 1)}


def build_blocklist(texts, n=8):
    """Hashed n-grams of texts that must not appear in training data."""
    blocked = set()
    for text in texts:
        blocked |= ngram_hashes(text, n)
    return blocked


def ascii_ratio(text):
    return sum(ord(c) < 128 for c in text) / max(1, len(text))


def first_exchange(messages):
    """(system|None, user, assistant) from the first user->assistant exchange."""
    system = None
    turns = list(messages)
    if turns and turns[0].get("role") == "system":
        system = turns[0].get("content")
        turns = turns[1:]
    if len(turns) < 2 or turns[0].get("role") != "user" or turns[1].get("role") != "assistant":
        return None
    return system, turns[0].get("content"), turns[1].get("content")


def filter_conversation(messages, blocklist=frozenset(), seen_prompts=None):
    """Return (record|None, reason). Deterministic; reasons are never dropped."""
    exchange = first_exchange(messages)
    if exchange is None:
        return None, "bad_role_structure"
    system, user, assistant = exchange
    if not isinstance(user, str) or not isinstance(assistant, str) or not user.strip() or not assistant.strip():
        return None, "empty_content"
    if system is not None and not isinstance(system, str):
        return None, "bad_system"
    if len(user) > MAX_USER_CHARS or len(assistant) > MAX_ASSISTANT_CHARS:
        return None, "too_long"
    if ascii_ratio(user) < 0.95 or ascii_ratio(assistant) < 0.95:
        return None, "non_english_heuristic"
    combined = (system or "") + user + assistant
    if any(token in combined for token in BANNED_SUBSTRINGS):
        return None, "protocol_token_collision"
    if blocklist and (ngram_hashes(user) & blocklist):
        return None, "decontamination_overlap"
    key = hashlib.sha1(user.strip().lower().encode()).hexdigest()
    if seen_prompts is not None:
        if key in seen_prompts:
            return None, "duplicate_prompt"
        seen_prompts.add(key)
    messages_out = ([{"role": "system", "content": system.strip()}] if system and system.strip() else []) + [
        {"role": "user", "content": user.strip()},
        {"role": "assistant", "content": assistant.strip()},
    ]
    return {"messages": messages_out, "prompt_sha1": key}, "accepted"


def sample_subset(rows, n_target, blocklist=frozenset(), seen_prompts=None):
    """Take the first ``n_target`` rows that pass the filter, in the given order.

    ``rows`` must already be deterministically ordered (seeded shuffle).
    Returns (accepted, counts) where counts includes every rejection reason.
    """
    accepted, counts = [], collections.Counter()
    for row in rows:
        record, reason = filter_conversation(row["messages"], blocklist, seen_prompts)
        counts[reason] += 1
        if record is not None:
            record["row_id"] = row.get("id") or row.get("source")
            accepted.append(record)
            if len(accepted) >= n_target:
                break
    return accepted, dict(counts)


def stream_subset(subset, seed, revision=None, buffer_size=20000, limit=None):
    """Deterministic seeded stream over a SmolTalk subset (needs ``datasets``)."""
    from datasets import load_dataset  # lazy

    stream = load_dataset("HuggingFaceTB/smoltalk", subset, split="train", streaming=True, revision=revision)
    stream = stream.shuffle(seed=seed, buffer_size=buffer_size)
    for count, row in enumerate(stream):
        if limit is not None and count >= limit:
            return
        yield row
