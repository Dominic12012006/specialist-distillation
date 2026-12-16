"""Prepare normalized FinQA splits while keeping test data separate."""

import argparse
import hashlib
import json
import os
from pathlib import Path


EXPECTED_COUNTS = {
    "train": 6251,
    "dev": 883,
    "test": 1147,
}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    os.replace(temporary_path, path)


def normalize_example(item, split):
    if not isinstance(item, dict):
        raise ValueError("Dataset example must be a dictionary.")

    qa = item.get("qa")
    if not isinstance(qa, dict):
        raise ValueError("Example is missing its qa dictionary.")

    example_id = item.get("id")
    question = qa.get("question")

    if not example_id:
        raise ValueError("Example is missing its ID.")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"Example {example_id} has an invalid question.")

    pre_text = item.get("pre_text", [])
    post_text = item.get("post_text", [])
    table = item.get("table", [])

    if not isinstance(pre_text, list):
        raise ValueError(f"{example_id}: pre_text must be a list.")
    if not isinstance(post_text, list):
        raise ValueError(f"{example_id}: post_text must be a list.")
    if not isinstance(table, list):
        raise ValueError(f"{example_id}: table must be a list.")

    # Keep the annotated final answer separate from the executor's result.
    answer = qa.get("answer")
    if answer is not None:
        answer = str(answer)

    execution_answer = qa.get("exe_ans")
    if execution_answer is not None:
        execution_answer = str(execution_answer)

    return {
        "id": str(example_id),
        "split": split,
        "filename": item.get("filename"),
        "question": question.strip(),
        "report": {
            "pre_text": pre_text,
            "post_text": post_text,
            "table": table,
        },
        "gold_answer": answer,
        "execution_answer": execution_answer,
        "program": qa.get("program"),
        "program_re": qa.get("program_re"),
        "steps": qa.get("steps", []),
        "explanation": qa.get("explanation", ""),
        "evidence": {
            "ann_table_rows": qa.get("ann_table_rows", []),
            "ann_text_rows": qa.get("ann_text_rows", []),
            "gold_inds": qa.get("gold_inds", {}),
        },
    }


def load_and_normalize_split(source_path, split):
    with open(source_path, "r", encoding="utf-8") as file:
        raw_examples = json.load(file)

    if not isinstance(raw_examples, list):
        raise ValueError(f"{split}: expected a JSON list.")

    normalized = [
        normalize_example(item, split)
        for item in raw_examples
    ]

    ids = [example["id"] for example in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{split}: duplicate example IDs detected.")

    return normalized


def prepare_dataset(source_dir, output_dir, allow_nonstandard_counts=False):
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)

    splits = {}
    source_hashes = {}

    for split in ("train", "dev", "test"):
        source_path = source_dir / f"{split}.json"

        if not source_path.is_file():
            raise FileNotFoundError(f"Missing source split: {source_path}")

        source_hashes[split] = sha256_file(source_path)
        examples = load_and_normalize_split(source_path, split)

        expected = EXPECTED_COUNTS[split]
        if not allow_nonstandard_counts and len(examples) != expected:
            raise ValueError(
                f"{split}: expected {expected} examples, "
                f"found {len(examples)}. Check the source dataset."
            )

        splits[split] = examples

    # Ensure official splits do not overlap.
    split_ids = {
        split: {example["id"] for example in examples}
        for split, examples in splits.items()
    }

    for first, second in (
        ("train", "dev"),
        ("train", "test"),
        ("dev", "test"),
    ):
        overlap = split_ids[first] & split_ids[second]
        if overlap:
            raise ValueError(
                f"ID leakage between {first} and {second}: "
                f"{sorted(overlap)[:5]}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir = output_dir / "sealed"

    output_paths = {
        "train": output_dir / "train.jsonl",
        "dev": output_dir / "dev.jsonl",
        "test": sealed_dir / "test.jsonl",
    }

    for split, path in output_paths.items():
        write_jsonl(path, splits[split])

    statistics = {}
    for split, examples in splits.items():
        statistics[split] = {
            "count": len(examples),
            "missing_gold_answers": sum(
                example["gold_answer"] is None for example in examples
            ),
            "missing_programs": sum(
                not example["program"] for example in examples
            ),
            "output_sha256": sha256_file(output_paths[split]),
        }

    manifest = {
        "dataset": "IBM Research FinQA",
        "split_strategy": "official_finqa_train_dev_test",
        "test_sealed": True,
        "test_usage_policy": (
            "Evaluation only. Do not use for training, teacher generation, "
            "filtering, or hyperparameter selection."
        ),
        "source_sha256": source_hashes,
        "statistics": statistics,
        "cross_split_id_overlap": 0,
    }

    manifest_path = output_dir / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")

    with open(temporary_manifest, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, ensure_ascii=False)

    os.replace(temporary_manifest, manifest_path)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Prepare normalized FinQA dataset splits."
    )
    parser.add_argument(
        "--source-dir",
        default="/kaggle/working/FinQA/dataset",
        help="Directory containing train.json, dev.json and test.json.",
    )
    parser.add_argument(
        "--output-dir",
        default=(
            "/kaggle/working/distilled-specialist-ai/data/processed"
        ),
        help="Destination for normalized dataset files.",
    )
    parser.add_argument(
        "--allow-nonstandard-counts",
        action="store_true",
        help="Skip official split-size checks (useful for small test fixtures).",
    )

    args = parser.parse_args()

    manifest = prepare_dataset(
        args.source_dir,
        args.output_dir,
        allow_nonstandard_counts=args.allow_nonstandard_counts,
    )

    print("===== FINQA DATASET PREPARATION =====")
    for split, stats in manifest["statistics"].items():
        print(
            f"{split}: {stats['count']} examples | "
            f"missing answers: {stats['missing_gold_answers']} | "
            f"missing programs: {stats['missing_programs']}"
        )

    print("Cross-split ID overlap:", manifest["cross_split_id_overlap"])
    print("Test set sealed:", manifest["test_sealed"])
    print("Manifest:", Path(args.output_dir) / "manifest.json")


if __name__ == "__main__":
    main()
