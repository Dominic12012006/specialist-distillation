"""Language probes (IFEval, SQuAD), deterministic typos and confidence metrics. No torch import at module level."""

import collections
import hashlib
import importlib
import json
import math
import re
import string
import sys
import urllib.request
from pathlib import Path

# Official IFEval checkers (google-research, Apache-2.0), pinned by commit and SHA-256.
IFEVAL_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
IFEVAL_FILES = {
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b"}


def fetch_ifeval_checkers(folder):
    package = Path(folder) / "instruction_following_eval"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    for name, digest in IFEVAL_FILES.items():
        target = package / name
        if not target.exists():
            url = f"https://raw.githubusercontent.com/google-research/google-research/{IFEVAL_COMMIT}/instruction_following_eval/{name}"
            target.write_bytes(urllib.request.urlopen(url, timeout=60).read())
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            target.unlink()
            raise RuntimeError(f"IFEval checker {name} does not match the pinned hash")
    return str(folder)


def load_ifeval_registry(folder):
    """Import the checkers. Newer NLTK versions refuse the pickled sentence model, so its non-pickle successor is used."""
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    util = importlib.import_module("instruction_following_eval.instructions_util")
    from nltk.tokenize.punkt import PunktTokenizer
    util._get_sentence_tokenizer = lambda: PunktTokenizer("english")
    import langdetect
    langdetect.DetectorFactory.seed = 0
    return importlib.import_module("instruction_following_eval.instructions_registry").INSTRUCTION_DICT


def ifeval_strict(row, response, registry):
    """Per-instruction results, following the official strict evaluation."""
    results = []
    for instruction_id, kwargs in zip(row["instruction_id_list"], row["kwargs"]):
        checker = registry[instruction_id](instruction_id)
        checker.build_description(**{k: v for k, v in kwargs.items() if v is not None})
        args = checker.get_instruction_args()
        if args and "prompt" in args:
            checker.build_description(prompt=row["prompt"])
        results.append(bool(response.strip() and checker.check_following(response)))
    return results


def normalize_squad(text):
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def squad_scores(prediction, answers):
    def f1(a, b):
        a, b = normalize_squad(a).split(), normalize_squad(b).split()
        if not a or not b:
            return float(a == b)
        same = sum((collections.Counter(a) & collections.Counter(b)).values())
        return 2 * same / (len(a) + len(b)) if same else 0.0
    return {"em": max(float(normalize_squad(prediction) == normalize_squad(x)) for x in answers), "f1": max(f1(prediction, x) for x in answers)}


def squad_prompt(row):
    return (f"Read the passage and answer the question with a short phrase copied from the passage. Reply with the phrase only.\n\n"
            f"Passage: {row['context']}\n\nQuestion: {row['question']}")


def run_probes(generate, render, ifeval_rows, squad_rows, registry, generate_short=None):
    """``generate(prompts)`` returns completions; ``render(messages)`` applies the chat template (no tools, no system prompt)."""
    ask = lambda text: render([{"role": "user", "content": text}])        # noqa: E731
    replies = generate([ask(r["prompt"]) for r in ifeval_rows])
    ifeval = [{"key": r["key"], "follow": ifeval_strict(r, reply, registry), "response": reply} for r, reply in zip(ifeval_rows, replies)]
    replies = (generate_short or generate)([ask(squad_prompt(r)) for r in squad_rows])
    squad = [{"id": r["id"], "response": reply, **squad_scores(reply.strip().split("\n")[0], r["answers"])} for r, reply in zip(squad_rows, replies)]
    flat = [x for r in ifeval for x in r["follow"]]
    mean = lambda values: round(sum(values) / len(values), 4) if values else None      # noqa: E731
    return {"ifeval_prompt_strict": mean([all(r["follow"]) for r in ifeval]), "ifeval_instruction_strict": mean(flat), "n_ifeval": len(ifeval),
            "squad_em": mean([r["em"] for r in squad]), "squad_f1": mean([r["f1"] for r in squad]), "n_squad": len(squad)}, ifeval, squad


# ---------------------------------------------------------------- robustness
def add_typos(text, fraction, seed, key):
    """Swap two neighbouring inner letters in about ``fraction`` of the purely alphabetic words of 4+ letters."""
    def edit(match):
        word = match.group(0)
        digest = hashlib.sha256(f"{seed}:{key}:{match.start()}:{word}".encode()).digest()
        if digest[0] / 256 >= fraction:
            return word
        for shift in range(len(word) - 3):
            i = 1 + (digest[1] + shift) % (len(word) - 3)
            if word[i] != word[i + 1]:
                return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        return word
    return re.sub(r"(?<![\w])[A-Za-z]{4,}(?![\w])", edit, text)


def perturb_records(records, fraction, seed):
    return [{**r, "question": add_typos(r["question"], fraction, seed, r["id"])} for r in records]


# ---------------------------------------------------------------- calibration
def calibration_metrics(rows, bins=10):
    """rows: [{"confidence": float | None, "correct": bool, "answered": bool}]. ECE and Brier use answered questions only.

    Risk-coverage uses every question; an unanswered one counts as wrong and has the lowest confidence.
    """
    scored = [r for r in rows if r["answered"] and r["confidence"] is not None]
    if not scored:
        return None
    ece, table = 0.0, []
    for b in range(bins):
        members = [r for r in scored if b / bins <= r["confidence"] < (b + 1) / bins or (b == bins - 1 and r["confidence"] >= 1)]
        if members:
            confidence, accuracy = sum(r["confidence"] for r in members) / len(members), sum(r["correct"] for r in members) / len(members)
            ece += len(members) / len(scored) * abs(confidence - accuracy)
            table.append({"bin": b, "n": len(members), "confidence": round(confidence, 4), "accuracy": round(accuracy, 4)})
    ranked = sorted(rows, key=lambda r: -(r["confidence"] if r["answered"] and r["confidence"] is not None else -1.0))
    right, curve = 0, []
    for i, r in enumerate(ranked, 1):
        right += bool(r["correct"])
        curve.append(1 - right / i)
    at = lambda c: round(1 - curve[max(1, math.ceil(c * len(curve))) - 1], 4)          # noqa: E731
    return {"n": len(rows), "n_scored": len(scored), "ece": round(ece, 4),
            "brier": round(sum((r["confidence"] - r["correct"]) ** 2 for r in scored) / len(scored), 4),
            "aurc": round(sum(curve) / len(curve), 4), "accuracy_at_coverage": {str(c): at(c) for c in (0.2, 0.5, 0.8, 1.0)}, "bins": table,
            "risk_curve": [round(curve[max(1, round(len(curve) * k / 50)) - 1], 4) for k in range(1, 51)]}


def read_ifeval(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
