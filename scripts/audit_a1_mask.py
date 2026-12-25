#!/usr/bin/env python3
"""Independent loss-mask audit on the REAL training data with the REAL shipped tokenizer.

    python3 -I scripts/audit_a1_mask.py <repo_root> <a1_work_dir> <results_json>

Uses only the standalone `tokenizers` (Rust) library + the chat template file that
shipped with the adapter. No model weights, no transformers, no GPU.
"""
import collections
import json
import os
import sys

import jinja2
from tokenizers import Tokenizer

REPO, WORK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, REPO)
from a1.chatdata import assert_mask_invariants, render_with_mask  # noqa: E402
from a1.finqa_data import read_jsonl  # noqa: E402
from a1.protocol import parse_tool_calls  # noqa: E402
from a1.chatdata import assistant_spans  # noqa: E402

AD = os.path.join(WORK, "train", "adapter_final")


class RealTok:
    def __init__(self):
        self.tk = Tokenizer.from_file(os.path.join(AD, "tokenizer.json"))
        env = jinja2.Environment()
        env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)
        self.template = env.from_string(open(os.path.join(AD, "chat_template.jinja"), encoding="utf-8").read())

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        enc = self.tk.encode(text, add_special_tokens=False)
        return {"input_ids": enc.ids, "offset_mapping": enc.offsets}

    def decode(self, ids):
        return self.tk.decode(ids, skip_special_tokens=False)


tok = RealTok()
examples = read_jsonl(os.path.join(WORK, "data", "a1_train.jsonl")) + read_jsonl(os.path.join(WORK, "data", "a1_val.jsonl"))
stats = collections.defaultdict(lambda: {"n": 0, "tokens": [], "trained": [], "violations": 0, "too_long": 0})
violations = []
too_long = []
roundtrip = 0
roundtrip_fail = 0
for e in examples:
    r = render_with_mask(tok, e["messages"], e["tools"], 3072)
    s = stats[e["layer"]]
    s["n"] += 1
    s["tokens"].append(r["n_tokens"])
    s["trained"].append(r["n_trained"])
    if r["too_long"]:
        s["too_long"] += 1
        too_long.append({"id": e["id"], "n_tokens": r["n_tokens"]})
    try:
        assert_mask_invariants(tok, e, r, check_user_text=e["layer"] != "language_core")
    except AssertionError as exc:
        s["violations"] += 1
        violations.append(str(exc)[:120])
    if e["layer"] == "tool_trajectory":
        full, spans = assistant_spans(tok, e["messages"], e["tools"])
        for (a, b), m in zip(spans, [m for m in e["messages"] if m["role"] == "assistant"]):
            calls, errs = parse_tool_calls(full[a:b])
            exp = [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m.get("tool_calls", [])]
            roundtrip += 1
            roundtrip_fail += (calls != exp) or bool(errs)

def q(v, f):
    v = sorted(v)
    return v[min(len(v) - 1, int(f * len(v)))]

out = {"examples": len(examples), "tokenizer": "tokenizers (shipped tokenizer.json) + shipped chat_template.jinja",
       "by_layer": {k: {"n": v["n"], "tokens_p50_p95_max": [q(v["tokens"], .5), q(v["tokens"], .95), max(v["tokens"])],
                        "supervised_fraction_mean": round(sum(v["trained"]) / sum(v["tokens"]), 4),
                        "mask_violations": v["violations"], "too_long": v["too_long"]} for k, v in stats.items()},
       "too_long_examples": too_long, "violations_sample": violations[:5],
       "assistant_turn_roundtrips_checked": roundtrip, "assistant_turn_roundtrip_failures": roundtrip_fail,
       "total_supervised_tokens": sum(sum(v["trained"]) for v in stats.values()),
       "supervised_tokens_by_layer": {k: sum(v["trained"]) for k, v in stats.items()}}
with open(OUT, "w", encoding="utf-8") as handle:
    json.dump(out, handle, indent=2)
print(json.dumps(out, indent=1))
