# M1 — FinQA Tools and Verifier Validation

## Official Dataset

Source: IBM Research FinQA
Repository: https://github.com/czyssrs/FinQA

Official split sizes:
- Train: 6,251
- Dev: 883
- Test: 1,147
- Total: 8,281

The official test split is sealed and must not be used for training,
teacher generation, filtering, or hyperparameter selection.

## Tool Implementation

Implemented:
- `search_report`: BM25-based evidence retrieval from report passages
  and table rows.
- `calculate`: Safe arithmetic expression evaluator.
- Tool registry: Unified tool execution interface.
- `answer_verifier`: Independent FinQA program executor and answer verifier.

Supported FinQA operations:
- add
- subtract
- multiply
- divide
- exp
- greater
- table_max
- table_min
- table_sum
- table_average

## Official Executor Parity Test

The custom executor was compared against the official FinQA evaluator
using every example in the official training split.

| Metric | Result |
|---|---:|
| Training examples | 6,251 |
| Exact matches | 6,251 |
| Mismatches | 0 |
| Custom failures | 0 |
| Official failures | 0 |
| Exact parity | 100% |

Comparison tolerance: absolute difference <= 1e-5 for numerical results.

Duplicate table row labels follow the official evaluator's behaviour:
the last occurrence of a row label is used.

## Scope of Validation

This validates program execution parity on the official training split.
It does not establish model answer accuracy, retrieval quality, or
end-to-end system performance.

## Status

- [x] FinQA tool implementation
- [x] Unit tests (45 passed)
- [x] Official executor parity (6,251 / 6,251)
- [ ] Dataset preparation pipeline
- [ ] Evaluation harness
