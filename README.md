# Specialist Distillation for Tool-Augmented Reasoning

An experimental project exploring the development of smaller
domain-specialist language models through teacher--student distillation,
tool use, and answer verification.

The current implementation focuses on the **FinQA** financial
question-answering domain. The repository is structured to support a
staged workflow: teacher configuration, specialist tools, deterministic
verification, and LoRA-based student training.

> **Status:** Research prototype in progress. The current repository
> documents tool/verifier validation; it does not yet establish
> end-to-end student-model accuracy.

## Current configuration

The checked-in configuration defines:

-   **Teacher:** Groq-hosted `openai/gpt-oss-120b`
-   **Student candidates:** `Qwen2.5-0.5B-Instruct`,
    `Qwen2.5-1.5B-Instruct`, and `Qwen2.5-3B-Instruct`
-   **Training approach:** staged LoRA fine-tuning
-   **Domain:** FinQA
-   **Tools:** `search_report` and `calculate`
-   **Verification:** tool-call execution and independent final-answer
    verification

The official FinQA train/dev/test split is configured, with the test set
explicitly kept sealed.

## Tooling and verification

The current FinQA tool implementation includes:

-   BM25-based evidence retrieval over report passages and table rows
-   A safe arithmetic evaluator
-   A unified tool registry
-   An independent FinQA program executor and answer verifier

The documented executor-parity check compares the custom executor
against the official FinQA evaluator on the official training split.

  Validation item                Documented result
  ---------------------------- -------------------
  Training examples checked                  6,251
  Exact matches                              6,251
  Mismatches                                     0
  Custom executor failures                       0
  Official executor failures                     0
  Unit tests                             45 passed

This validates **executor parity on the training split only**. It does
not demonstrate model answer accuracy, retrieval quality, or end-to-end
system performance.

## Repository layout

``` text
.
├── configs/
│   └── m0.yaml
├── docs/
│   └── M1_VALIDATION.md
├── domain/
│   └── finqa/
│       ├── data/
│       ├── tools/
│       └── verification/
└── tests/
    └── finqa/
```

## Current status

The repository currently documents:

-   FinQA tool implementation
-   Unit-test validation
-   Official executor-parity validation

The validation document still lists dataset preparation and the
evaluation harness as pending. The README therefore does not claim that
a final student model has been trained or benchmarked.

## Reproducibility

The repository is under active development. A complete end-to-end
installation and training guide is not yet included. The configuration
and validation document are the best current references for the
implemented scope.

## References

-   [IBM Research FinQA dataset](https://github.com/czyssrs/FinQA)
-   [`configs/m0.yaml`](configs/m0.yaml)
-   [`docs/M1_VALIDATION.md`](docs/M1_VALIDATION.md)
