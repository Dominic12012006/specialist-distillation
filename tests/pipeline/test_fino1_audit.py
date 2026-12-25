from a1.fino1_audit import audit_dataset, split_prompt
from tests.pipeline.helpers import make_record

TABLE = [["", "2020", "2019", "2018"], ["revenue", "$ 1200", "$ 1000", "$ 900"],
         ["cost of sales", "$ 500", "$ 400", "$ 350"], ["net income", "$ 300", "$ 250", "$ 200"],
         ["total assets", "$ 9000", "$ 8000", "$ 7000"]]
TRAIN = make_record("TR/2020/p1.pdf-1", table=TABLE, program="subtract(1200, 1000), divide(#0, 1000)", exe="0.2", answer="20%")
DEV = make_record("DV/2020/p1.pdf-1", split="dev", question="what is the change in net income?",
                  table=[["", "2020"], ["net income", "$ 77"], ["x", "$ 5"], ["y", "$ 6"], ["z", "$ 11"], ["w", "$ 12"],
                         ["v", "$ 13"], ["u", "$ 14"], ["t", "$ 15"]], program="subtract(77, 5)", exe="72", answer="72")
TEST = make_record("TS/2020/p1.pdf-1", split="test", question="what is the change in inventory?",
                   table=[["", "2020"], ["inventory", "$ 301"], ["a", "$ 302"], ["b", "$ 303"], ["c", "$ 304"],
                          ["d", "$ 305"], ["e", "$ 306"], ["f", "$ 307"], ["g", "$ 308"]], program="subtract(301, 302)",
                   exe="-1", answer="-1")
RECORDS = [TRAIN, DEV, TEST]


def prompt_for(record):
    rows = "\n".join(" | ".join(r) for r in record["report"]["table"])
    return f"Please answer the question based on the context.\nContext: {' '.join(record['report']['pre_text'])}\n{rows}\nQuestion: {record['question']}"


def row(record, answer="20%", cot=None, response=None):
    return {
        "Open-ended Verifiable Question": prompt_for(record),
        "Ground-True Answer": answer,
        "Complex_CoT": cot or "Revenue was 1200 in 2020 and 1000 in 2019. Change = 1200 - 1000 = 200; 200 / 1000 = 0.2, so 20%. The answer is 20%.",
        "Response": response or "Revenue rose from 1000 to 1200, a 20% increase.\nFINAL ANSWER: 20%",
    }


def run(rows):
    return audit_dataset(rows, RECORDS)


def test_split_prompt():
    assert split_prompt("ctx Question: what?")[1] == "what?"
    assert split_prompt("no marker")[1] is None


def test_split_prompt_strips_trailing_answer_line_real_fino1_layout():
    # the real dataset layout (see audit_results/fino1/fino1_diagnostic.json): "Question: <q>\nAnswer:"
    context, question = split_prompt("Context: a b c\nQuestion: what is x in 2019?\nAnswer:")
    assert question == "what is x in 2019?" and context.strip() == "Context: a b c"
    assert split_prompt("C\nQuestion: q one\nAnswer: ")[1] == "q one"
    assert split_prompt("C\nQuestion: q one answer: 5")[1] == "q one"          # same-line form
    assert split_prompt("C\nquestion:   spaced  \n\nANSWER:\n")[1] == "spaced"


def test_repaired_matcher_aligns_the_real_layout_without_weakening_checks():
    row_prompt = prompt_for(TRAIN) + "\nAnswer:"
    accepted, ledger, _ = run([row(TRAIN) | {"Open-ended Verifiable Question": row_prompt}])
    assert ledger[0]["reason"] == "accepted"
    # still rejected when the context does not belong to the question (no weakening)
    other = make_record("OT/1-1", table=[["", "a"]] + [[f"r{i}", f"$ {i * 977 + 13}"] for i in range(10)])
    wrong = prompt_for(other).replace(other["question"], TRAIN["question"]) + "\nAnswer:"
    _, ledger, _ = run([row(TRAIN) | {"Open-ended Verifiable Question": wrong}])
    assert ledger[0]["reason"] == "alignment:context_mismatch"


def test_good_row_accepted_with_provenance():
    accepted, ledger, summary = run([row(TRAIN)])
    assert summary["accepted"] == 1 and accepted[0]["matched_id"] == TRAIN["id"]


def test_dev_and_test_overlaps_rejected_and_counted():
    _, ledger, summary = run([row(DEV, "72", "72 = 77 - 5. The answer is 72.", "FINAL ANSWER: 72"), row(TEST, "-1", "301 - 302 = -1. The answer is -1.", "FINAL ANSWER: -1")])
    assert [e["reason"] for e in ledger] == ["split:dev_overlap", "split:test_overlap"]
    assert summary["accepted"] == 0


def test_contradicting_labels_rejected():
    _, ledger, _ = run([row(TRAIN, answer="35%")])
    assert ledger[0]["reason"] == "fino1_ground_truth_conflicts_with_program"
    _, ledger, _ = run([row(TRAIN, response="It is 35%.\nFINAL ANSWER: 35%")])
    assert ledger[0]["reason"] == "fino1_response_answer_conflicts_with_program"
    bad_cot = "Revenue was 1200 and 1000 so change is 200/1000 = 0.35, answer 35%."
    _, ledger, _ = run([row(TRAIN, cot=bad_cot)])
    assert ledger[0]["reason"] == "fino1_cot_conclusion_conflicts_with_program"


def test_cot_that_ignores_operands_rejected():
    cot = "Growth was strong. Overall it grew by roughly a fifth. The answer is 20%."
    _, ledger, _ = run([row(TRAIN, cot=cot)])
    assert ledger[0]["reason"] == "cot_does_not_cite_program_operands"


def test_question_overlap_alone_is_not_alignment():
    stripped = {"Open-ended Verifiable Question": f"Question: {TRAIN['question']}", "Ground-True Answer": "20%",
                "Complex_CoT": "x", "Response": "y"}
    _, ledger, _ = run([stripped])
    assert ledger[0]["reason"] == "alignment:no_context_in_prompt"
    other = make_record("OT/1-1", table=[["", "a"]] + [[f"r{i}", f"$ {i * 977 + 13}"] for i in range(10)])
    wrong_context = {"Open-ended Verifiable Question": prompt_for(other).replace(other["question"], TRAIN["question"]),
                     "Ground-True Answer": "20%", "Complex_CoT": "x", "Response": "y"}
    _, ledger, _ = run([wrong_context])
    assert ledger[0]["reason"] == "alignment:context_mismatch"


def test_schema_and_duplicates():
    _, ledger, _ = run([{"Open-ended Verifiable Question": "q"}])
    assert ledger[0]["reason"].startswith("schema:")
    _, ledger, summary = run([row(TRAIN), row(TRAIN)])
    assert summary["accepted"] == 1 and ledger[1]["reason"] == "duplicate_of_accepted_record"


def test_finqa_label_conflict_blocks_acceptance():
    bad = make_record("TR/2020/p9.pdf-9", table=TABLE, program="subtract(1200, 1000), divide(#0, 1000)", exe="0.2", answer="-20%")
    accepted, ledger, _ = audit_dataset([row(bad)], [bad, DEV, TEST])
    assert not accepted and ledger[0]["reason"] == "finqa_label_conflict"
