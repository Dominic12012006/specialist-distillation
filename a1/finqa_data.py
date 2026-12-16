"""FinQA record helpers: label audit, leakage fingerprints, gold-program B1 data.

Works on the normalized records produced by
``domain.finqa.data.prepare_dataset`` (keys: id, split, filename, question,
report{pre_text,post_text,table}, gold_answer, execution_answer, program).
"""

import hashlib
import json
import re

from domain.finqa.verification.answer_verifier import (
    FinQAExecutionError,
    execute_program,
    parse_number,
    parse_program,
    parse_table_cell,
    verify_answer,
)

from a1.protocol import (
    NUMBER_RE,
    labels_consistent,
    make_assistant_message,
    parse_numeric,
)
from a1.tools import ToolSession


# --------------------------------------------------------------------------
# text / number helpers
# --------------------------------------------------------------------------
def norm_text(text):
    text = re.sub(r"[^a-z0-9% .]+", " ", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def extract_numbers(text):
    """All numbers in a text as floats (signs kept, scale words ignored)."""
    values = []
    for match in NUMBER_RE.finditer(text or ""):
        parsed = parse_numeric(match.group(0))
        if parsed is not None:
            values.append(parsed["value"])
    return values


def report_text(record):
    """Whole report (pre-text, table rows, post-text) as one string."""
    report = record["report"]
    rows = [" | ".join(str(c) for c in row) for row in report.get("table", []) if isinstance(row, list)]
    return "\n".join([*report.get("pre_text", []), *rows, *report.get("post_text", [])])


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


# --------------------------------------------------------------------------
# label audit
# --------------------------------------------------------------------------
def label_audit(record):
    """Independently execute the gold program and compare every label.

    label_status:
      clean            program executes to exe_ans AND the human answer agrees
      unlabeled_answer program executes to exe_ans; human answer empty/unparseable
      conflict         program fails, differs from exe_ans, or human answer disagrees
    """
    execution = execute_program(record.get("program"), record["report"].get("table", []))
    exe_answer = record.get("execution_answer")
    executes = bool(execution["success"])
    matches_exe = executes and verify_answer(execution["result"], exe_answer)
    consistent, reason = labels_consistent(record.get("gold_answer"), exe_answer)

    if not executes:
        status, why = "conflict", "program_failed"
    elif not matches_exe:
        status, why = "conflict", "program_result_differs_from_exe_ans"
    elif consistent is False:
        status, why = "conflict", reason
    elif consistent is None:
        status, why = "unlabeled_answer", reason
    else:
        status, why = "clean", reason
    return {
        "label_status": status,
        "reason": why,
        "program_executes": executes,
        "program_matches_exe_ans": bool(matches_exe),
        "answer_field_consistent": consistent,
        "program_result": execution["result"] if executes else None,
    }


def program_operands(program):
    """Literal numeric operands in a gold program (refs and const_* excluded)."""
    try:
        steps = parse_program(program)
    except FinQAExecutionError:
        return []
    operands = []
    for _, arg1, arg2 in steps:
        for arg in (arg1, arg2):
            if re.fullmatch(r"#\d+", arg) or arg.startswith("const_"):
                continue
            try:
                operands.append(parse_number(arg))
            except FinQAExecutionError:
                continue  # table row labels are not numeric operands
    return operands


def number_in(value, numbers, rel=1e-6):
    return any(abs(value - n) <= rel * max(1.0, abs(value)) for n in numbers)


def operand_coverage(record, observation_texts):
    """Fraction of gold-program operands visible in the given observations."""
    operands = program_operands(record.get("program"))
    if not operands:
        return None
    seen = []
    for text in observation_texts:
        seen.extend(abs(n) for n in extract_numbers(text))
    hit = sum(number_in(abs(op), seen) for op in operands)
    return hit / len(operands)


# --------------------------------------------------------------------------
# leakage fingerprints (hashes only: test text is never retained)
# --------------------------------------------------------------------------
def fingerprints(record):
    table = " ".join(" ".join(str(c) for c in row) for row in record["report"].get("table", []) if isinstance(row, list))
    return {
        "question": sha1(norm_text(record["question"])),
        "table": sha1(norm_text(table)),
        "filename": record.get("filename") or "",
        "qa": sha1(norm_text(record["question"]) + "||" + norm_text(table)),
    }


def build_fingerprint_index(records):
    index = {"id": set(), "question": set(), "table": set(), "filename": set(), "qa": set()}
    for record in records:
        fp = fingerprints(record)
        index["id"].add(record["id"])
        for key in ("question", "table", "filename", "qa"):
            if fp[key]:
                index[key].add(fp[key])
    return index


def overlap_with_index(record, index):
    """Which fingerprint kinds of ``record`` appear in ``index``."""
    fp = fingerprints(record)
    hits = []
    if record["id"] in index["id"]:
        hits.append("id")
    for key in ("filename", "table", "qa"):
        if fp[key] and fp[key] in index[key]:
            hits.append(key)
    return hits


def sealed_shadow(records):
    """Test records stripped of every label (answer, program, steps).

    The sealed test split is only ever read to EXCLUDE overlapping material
    (leakage detection). Stripping labels makes it structurally impossible for
    audit code to select, tune or filter anything on test outcomes.
    """
    keep = ("id", "split", "filename", "question", "report")
    return [{k: r[k] for k in keep if k in r} for r in records]


def cross_split_audit(train, dev, test_index):
    """Leakage audit between official splits. ``test_index`` is hashes only
    (see ``build_fingerprint_index``); the test text is never retained.

    Train examples that share a report (filename or identical table) or an
    identical question+table with dev/test are flagged for exclusion from any
    training layer. Question-only overlap is reported but NOT excluded
    (generic questions legitimately repeat across different reports).
    """
    dev_index = build_fingerprint_index(dev)
    flagged = {}
    summary = {"train_vs_dev": {}, "train_vs_test": {}, "dev_vs_test": {}}
    for record in train:
        for name, index in (("dev", dev_index), ("test", test_index)):
            hits = overlap_with_index(record, index)
            if hits:
                flagged.setdefault(record["id"], []).extend(f"{name}:{h}" for h in hits)
            bucket = summary[f"train_vs_{name}"]
            for kind in hits:
                bucket[kind] = bucket.get(kind, 0) + 1
            if sha1(norm_text(record["question"])) in index["question"]:
                bucket["question_only"] = bucket.get("question_only", 0) + 1
    for record in dev:
        for kind in overlap_with_index(record, test_index):
            summary["dev_vs_test"][kind] = summary["dev_vs_test"].get(kind, 0) + 1
    summary["train_examples_flagged_for_exclusion"] = len(flagged)
    return flagged, summary


# --------------------------------------------------------------------------
# B1: gold program -> calculate(...) trajectory (human supervision)
# --------------------------------------------------------------------------
def _fmt(value):
    text = repr(float(value))
    return text[:-2] if text.endswith(".0") else text


def program_to_expression(program, table):
    """Convert a linear FinQA program into one arithmetic expression.

    Returns (expression, final_is_yes_no) or raises FinQAExecutionError for
    programs that calculate() cannot express (table_max / table_min, or a
    ``greater`` that is not the last step).
    """
    steps = parse_program(program)
    expressions = []  # each stored WITHOUT outer parentheses; wrapped when referenced
    final_is_yes_no = False
    for index, (operator, arg1, arg2) in enumerate(steps):
        if operator in ("table_max", "table_min"):
            raise FinQAExecutionError(f"{operator} is not expressible with calculate()")
        if operator.startswith("table_"):
            rows = [r for r in table if isinstance(r, list) and r and str(r[0]) == arg1]
            if not rows:
                raise FinQAExecutionError(f"Table row not found: {arg1}")
            numbers = [parse_table_cell(c) for c in rows[-1][1:]]
            joined = " + ".join(_fmt(n) for n in numbers)
            expressions.append(joined if operator == "table_sum" else f"({joined}) / {len(numbers)}")
            continue

        def operand(arg):
            if re.fullmatch(r"#\d+", arg):
                return f"({expressions[int(arg[1:])]})"
            return _fmt(parse_number(arg))

        left, right = operand(arg1), operand(arg2)
        if operator == "greater":
            if index != len(steps) - 1:
                raise FinQAExecutionError("greater must be the last step")
            final_is_yes_no = True
            expressions.append(f"{left} - {right}")
        else:
            symbol = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**"}[operator]
            expressions.append(f"{left} {symbol} {right}")
    return expressions[-1], final_is_yes_no


def build_b1_trajectory(record):
    """Human-supervised B1 trajectory built from the gold program.

    Returns (messages_without_system_user, info). The search call uses the
    question verbatim; both tools are really executed. ``info`` carries the
    reason when the record cannot be converted.
    """
    audit = label_audit(record)
    if audit["label_status"] != "clean":
        return None, {"rejected": f"label_{audit['label_status']}"}
    try:
        expression, yes_no = program_to_expression(record["program"], record["report"]["table"])
    except FinQAExecutionError as exc:
        return None, {"rejected": f"unsupported_program: {exc}"}

    session = ToolSession(record)
    search = session.execute("search_report", {"query": record["question"]})
    calc = session.execute("calculate", {"expression": expression})
    if not search["success"] or not calc["success"]:
        return None, {"rejected": "tool_execution_failed"}

    value = calc["raw"]["result"]
    if yes_no:
        executed = "yes" if value > 0 else "no"
        agrees = executed == str(record["execution_answer"]).lower()
    else:
        agrees = verify_answer(round(value, 5), record["execution_answer"], tolerance=1e-4)
    if not agrees:
        return None, {"rejected": "expression_disagrees_with_gold"}

    messages = [
        make_assistant_message("", [{"name": "search_report", "arguments": {"query": record["question"]}}]),
        {"role": "tool", "name": "search_report", "content": search["observation"]},
        make_assistant_message("", [{"name": "calculate", "arguments": {"expression": expression}}]),
        {"role": "tool", "name": "calculate", "content": calc["observation"]},
        make_assistant_message(f"FINAL ANSWER: {str(record['gold_answer']).strip()}", []),
    ]
    return messages, {"rejected": None, "expression": expression}
