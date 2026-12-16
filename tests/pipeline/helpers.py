"""Shared test helpers: synthetic FinQA records and a fake tokenizer that uses
the REAL Qwen2.5 chat template (tests/fixtures/qwen25_chat_template.jinja)."""
import json
import re
from pathlib import Path

import jinja2

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def make_record(rid="T/2020/page_1.pdf-1", question="what is the percentage change in revenue from 2019 to 2020?",
                table=None, pre=None, post=None, program="subtract(120, 100), divide(#0, 100)",
                exe="0.2", answer="20%", split="train", filename=None):
    return {
        "id": rid, "split": split, "filename": filename or rid.rsplit("-", 1)[0],
        "question": question,
        "report": {
            "pre_text": pre if pre is not None else ["revenue grew in 2020 due to higher volumes ."],
            "post_text": post if post is not None else [],
            "table": table if table is not None else [
                ["", "2020", "2019"], ["revenue", "$ 120", "$ 100"], ["cost of sales", "$ 50", "$ 40"]],
        },
        "gold_answer": answer, "execution_answer": exe, "program": program,
    }


def _tojson(value, **kwargs):
    return json.dumps(value, ensure_ascii=False)


class FakeTokenizer:
    """Whitespace/punctuation tokenizer with offsets; chat template = real Qwen2.5 jinja."""
    TOKEN_RE = re.compile(r"<\|im_start\|>|<\|im_end\|>|<tool_call>|</tool_call>|\n|[A-Za-z0-9_]+|\s+|[^\sA-Za-z0-9_]")

    def __init__(self):
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
        env.filters["tojson"] = _tojson
        self.template = env.from_string((FIXTURES / "qwen25_chat_template.jinja").read_text())
        self.vocab = {}
        self.inverse = {}
        self.pad_token_id = 0

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False):
        assert not tokenize
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)

    def _id(self, token):
        if token not in self.vocab:
            self.vocab[token] = len(self.vocab) + 1
            self.inverse[self.vocab[token]] = token
        return self.vocab[token]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for match in self.TOKEN_RE.finditer(text):
            ids.append(self._id(match.group(0)))
            offsets.append((match.start(), match.end()))
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def decode(self, ids):
        return "".join(self.inverse[i] for i in ids)
