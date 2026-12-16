"""Chat rendering with token-level loss masks.

Only tokens the model must PRODUCE are trained: assistant prose, assistant
``<tool_call>`` blocks, the final answer and the closing ``<|im_end|>``.
System prompt, tool schemas, user turns and tool observations (which the
template renders inside a user-role ``<tool_response>`` block) get label -100,
so the model can never learn to emit observations.

The mask is derived from the tokenizer's own chat template by rendering
prefixes, so it does not depend on template internals:

    prefix_i = template(messages[:i],  add_generation_prompt=True)
    upto_i   = template(messages[:i+1])
    assistant span_i = [len(prefix_i), len(upto_i))   (trailing newline excluded)
"""

IGNORE_INDEX = -100


class MaskError(ValueError):
    """The rendered conversation is inconsistent with prefix rendering."""


def assistant_spans(tokenizer, messages, tools=None):
    """Character spans of every assistant turn inside the full rendering."""
    full = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False)
    spans = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:index], tools=tools, tokenize=False, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(messages[: index + 1], tools=tools, tokenize=False)
        if not full.startswith(upto) or not upto.startswith(prefix):
            raise MaskError("chat template is not prefix-consistent; cannot derive loss mask")
        end = len(upto) - 1 if upto.endswith("\n") else len(upto)
        spans.append((len(prefix), end))
    return full, spans


def render_with_mask(tokenizer, messages, tools=None, max_len=None):
    """Tokenize a conversation and build labels (-100 outside assistant spans).

    Returns dict(input_ids, labels, n_tokens, n_trained, truncated). Examples
    longer than ``max_len`` are flagged ``too_long`` (the caller drops them;
    truncating would cut off the answer and corrupt supervision).
    """
    full, spans = assistant_spans(tokenizer, messages, tools)
    encoded = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = list(encoded["input_ids"])
    offsets = encoded["offset_mapping"]

    labels = [IGNORE_INDEX] * len(input_ids)
    span_index = 0
    for position, (start, end) in enumerate(offsets):
        while span_index < len(spans) and start >= spans[span_index][1]:
            span_index += 1
        if span_index == len(spans):
            break
        span_start, span_end = spans[span_index]
        if start >= span_start and end <= span_end and end > start:
            labels[position] = input_ids[position]
    n_trained = sum(label != IGNORE_INDEX for label in labels)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "n_tokens": len(input_ids),
        "n_trained": n_trained,
        "too_long": max_len is not None and len(input_ids) > max_len,
    }


def trained_text(tokenizer, rendered):
    """Decode only the supervised tokens (for preflight assertions)."""
    kept = [token for token, label in zip(rendered["input_ids"], rendered["labels"]) if label != IGNORE_INDEX]
    return tokenizer.decode(kept)


def assert_mask_invariants(tokenizer, example, rendered, check_user_text=True):
    """Raise if tool observations, user text, or the system prompt are supervised.

    ``check_user_text=False`` is for plain chat data, where an assistant reply may
    legitimately repeat the whole prompt (e.g. a no-op rewrite); structural checks
    (role headers, tool-response markup) still apply.
    """
    supervised = trained_text(tokenizer, rendered)
    problems = []
    if rendered["n_trained"] == 0:
        problems.append("no supervised tokens")
    if "<tool_response>" in supervised:
        problems.append("tool_response markup is supervised")
    for message in example["messages"]:
        if message["role"] == "tool" and message["content"].strip() and message["content"].strip() in supervised:
            problems.append("tool observation text is supervised")
        if check_user_text and message["role"] in ("user", "system") and len(message["content"]) > 40 \
                and message["content"].strip() in supervised:
            problems.append(f"{message['role']} text is supervised")
    if "<|im_start|>" in supervised:
        problems.append("role header token is supervised")
    if problems:
        raise AssertionError(f"loss-mask violation in {example['id']}: {problems}")
    return True
