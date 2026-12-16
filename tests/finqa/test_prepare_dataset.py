import json

import pytest

from domain.finqa.data.prepare_dataset import (
    load_and_normalize_split,
    normalize_example,
    prepare_dataset,
)


def make_example(example_id="example-1"):
    return {
        "id": example_id,
        "filename": "sample.pdf",
        "pre_text": ["Revenue increased by 10%."],
        "post_text": ["Net income improved."],
        "table": [["Year", "2024"], ["Revenue", "100"]],
        "qa": {
            "question": "What was the revenue?",
            "answer": "100",
            "exe_ans": 100.0,
            "program": "add(50, 50)",
            "program_re": "add(50, 50)",
            "steps": [{"op": "add", "arg1": "50", "arg2": "50"}],
            "explanation": "Add the values.",
            "ann_table_rows": [1],
            "ann_text_rows": [],
            "gold_inds": {"table_1": "Revenue"},
            "model_input": [["text_0", "leaked retrieval data"]],
            "text_retrieved": ["leaked retrieval data"],
        },
    }


def test_normalization_preserves_required_fields():
    result = normalize_example(make_example(), "train")

    assert result["id"] == "example-1"
    assert result["question"] == "What was the revenue?"
    assert result["gold_answer"] == "100"
    assert result["execution_answer"] == "100.0"
    assert result["report"]["table"][1] == ["Revenue", "100"]
    assert result["evidence"]["ann_table_rows"] == [1]
    assert result["program"] == "add(50, 50)"


def test_normalization_excludes_retrieved_evidence():
    result = normalize_example(make_example(), "train")

    assert "model_input" not in result
    assert "text_retrieved" not in result


def test_missing_gold_answer_remains_none():
    item = make_example()
    del item["qa"]["answer"]

    result = normalize_example(item, "train")

    assert result["gold_answer"] is None
    assert result["execution_answer"] == "100.0"


def test_invalid_question_is_rejected():
    item = make_example()
    item["qa"]["question"] = ""

    with pytest.raises(ValueError):
        normalize_example(item, "train")


def test_duplicate_ids_in_split_are_rejected(tmp_path):
    source = tmp_path / "train.json"
    source.write_text(
        json.dumps([make_example(), make_example()]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate"):
        load_and_normalize_split(source, "train")


def test_cross_split_overlap_is_rejected(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    example = make_example()

    for split in ("train", "dev", "test"):
        examples = [example]
        (source / f"{split}.json").write_text(
            json.dumps(examples),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="ID leakage"):
        prepare_dataset(
            source,
            tmp_path / "output",
            allow_nonstandard_counts=True,
        )


def test_successful_preparation_creates_separate_splits(tmp_path):
    source = tmp_path / "source"
    output = tmp_path / "output"
    source.mkdir()

    for split in ("train", "dev", "test"):
        (source / f"{split}.json").write_text(
            json.dumps([make_example(f"{split}-1")]),
            encoding="utf-8",
        )

    manifest = prepare_dataset(
        source,
        output,
        allow_nonstandard_counts=True,
    )

    assert (output / "train.jsonl").exists()
    assert (output / "dev.jsonl").exists()
    assert (output / "sealed" / "test.jsonl").exists()
    assert (output / "manifest.json").exists()

    assert manifest["test_sealed"] is True
    assert manifest["statistics"]["train"]["count"] == 1
    assert manifest["cross_split_id_overlap"] == 0

    with open(output / "train.jsonl", encoding="utf-8") as file:
        record = json.loads(file.readline())

    assert record["id"] == "train-1"
