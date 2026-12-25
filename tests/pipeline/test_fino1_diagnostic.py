import importlib.util
import json
from pathlib import Path

from a1.fino1_audit import _number_keys, split_prompt
from a1.finqa_data import norm_text
from tests.pipeline.helpers import make_record

SPEC = importlib.util.spec_from_file_location(
    "diag", Path(__file__).resolve().parents[2] / "scripts" / "diagnose_fino1_alignment.py")
diag = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diag)

TABLE = [["", "2020", "2019", "2018"], ["revenue", "$ 1200", "$ 1000", "$ 900"], ["cost", "$ 500", "$ 400", "$ 350"],
         ["income", "$ 300", "$ 250", "$ 200"], ["assets", "$ 9000", "$ 8000", "$ 7000"]]
REC = make_record("A/1-1", table=TABLE, question="what was the secret quantity of widgets sold in 2020?")


def rows(fmt):
    body = "\n".join(" | ".join(r) for r in TABLE)
    q = REC["question"]
    prompt = {
        "marker_last": f"Context: {body}\nQuestion: {q}",
        "marker_with_trailing": f"Context: {body}\nQuestion: {q}\nThink step by step and give the final answer.",
        "question_first": f"{q}\n{body}",
    }[fmt]
    return [{"Open-ended Verifiable Question": prompt, "Ground-True Answer": "SECRETANSWER42",
             "Complex_CoT": "SECRETCOT", "Response": "SECRETRESP"}]


def run(fmt):
    return diag.diagnose(rows(fmt), [REC], norm_text, _number_keys, split_prompt)


def test_output_contains_no_text():
    for fmt in ("marker_last", "marker_with_trailing", "question_first"):
        blob = json.dumps(run(fmt))
        for secret in ("SECRETANSWER42", "SECRETCOT", "SECRETRESP", "secret quantity", "widgets", "revenue"):
            assert secret not in blob


def test_detects_trailing_text_cause():
    report = run("marker_with_trailing")
    assert report["hypotheses"]["H1_current_rule_exact_question_match"] == 0
    assert report["hypotheses"]["H3_first_line_of_tail_matches"] == 1
    assert any("trailing text" in c for c in report["likely_causes"])


def test_detects_question_first_layout():
    report = run("question_first")
    assert report["hypotheses"]["H5_prompt_starts_with_a_FinQA_question"] == 1


def test_working_format_matches_under_current_rule():
    assert run("marker_last")["hypotheses"]["H1_current_rule_exact_question_match"] == 1


def test_schema_stats():
    report = run("marker_last")
    assert report["fino1"]["rows"] == 1 and "Complex_CoT" in report["fino1"]["columns"]
    assert report["fino1"]["missing_or_empty[Response]"] == 0
