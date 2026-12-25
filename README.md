# Specialist Distillation for Tool-Augmented Reasoning

Research on training compact, domain-specialist language models to reason over financial documents, invoke tools, and produce execution-verified answers through teacher–student distillation.

**Research question:** Can a 1.5B-parameter student learn useful, verifiable financial reasoning from a larger teacher, and how does verified trajectory distillation compare with supervised training on human gold programs?

**Current status:** A1 and both B1 controls have completed training and development-set evaluation across three seeds. B2 (SmartAD-style trajectory selection and weighted loss) is implemented and its Kaggle run has begun, but no completed B2 result is available. The official test split remains sealed.

> The active research implementation, notebooks, and measured results live on the [`a1-kaggle-pipeline` branch](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline). This README is the overview for the default branch; the original M0/M1 groundwork is retained on `main`.

## Results at a glance

Final A1/B1 experiment on **FinQA dev200**: the same 200 development questions for every arm and seed. Trained arms report mean ± sample standard deviation across seeds **42, 123, 456**; A0 baselines are single deterministic runs. All values below are percentages.

| Experiment | Strict accuracy | Fully verified trajectory | Answered within turn limit |
| :--- | ---: | ---: | ---: |
| A0 — zero-shot | 3.0 | 0.0 | 100.0 |
| A0 — few-shot | 11.0 | 4.5 | 99.5 |
| **A1 — verified teacher distillation** | **38.8 ± 0.3** | **38.0 ± 0.5** | 81.3 ± 5.6 |
| B1 — size-matched gold programs | 32.8 ± 0.6 | 32.0 ± 0.9 | 99.3 ± 0.3 |
| B1 — full gold programs | 38.5 ± 1.0 | 38.0 ± 1.0 | 100.0 ± 0.0 |

**Key findings**

- A1 improves strict accuracy by approximately **35.8 percentage points** over zero-shot and **27.8 points** over few-shot. The reported paired comparisons support both improvements.
- A1 is numerically ahead of the size-matched B1 control by 6.0 points, but neither B1 comparison meets the report's conservative significance criteria. Superiority over B1 is not established.
- A1 attains approximately the same strict accuracy as B1_full with fewer training examples (1,798 vs 2,554 after preprocessing, as recorded in the training report) and lower measured mean training time (77.3 vs 123.9 minutes per seed). The data recipes differ, so this is a descriptive comparison, not an isolated causal efficiency claim.
- A1 has stronger mean retrieval operand coverage (79.7% vs 66.1% for B1_full), but a substantial completion-rate weakness: approximately 36 of 200 questions per seed have no final answer in its failure taxonomy.

These are development-set results, not held-out test performance. Strict answer accuracy and verified trajectory rate are intentionally separate metrics.

**Measured artifacts:** [Final experiment report](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/A1_FINAL_REPORT.md) · [JSON metrics](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/final_results.json) · [CSV metrics](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/final_results.csv)

## Experimental design

| Arm | Method | Status |
| :--- | :--- | :--- |
| A0 zero-shot | Base student with tool protocol and no demonstrations | Complete |
| A0 few-shot | Base student with two training-set demonstrations | Complete |
| A1 | Language-core data + audited domain reasoning + execution-verified teacher trajectories | Complete |
| B1 size-matched | 300 human gold-program trajectories before splitting; same trajectory count as A1 | Complete |
| B1 full | All 2,699 eligible human gold-program trajectories before splitting | Complete |
| B2 | A1 + student-aware trajectory selection + segment-weighted loss | In progress |

### Model and training setup

- **Teacher:** `openai/gpt-oss-120b` through OpenRouter; request and upstream-provider provenance recorded.
- **Student:** `Qwen/Qwen2.5-1.5B-Instruct`.
- **Training:** LoRA (rank 32, alpha 64, dropout 0.05), 3 epochs, learning rate 2e-4, micro-batch 2, gradient accumulation 8, maximum sequence length 3,072.
- **Dataset:** [FinQA](https://github.com/czyssrs/FinQA), official splits: 6,251 train, 883 dev, 1,147 test. Data sources and prepared files are hash-checked; the test split is sealed.
- **Evaluation:** deterministic greedy decoding, fixed dev question sets, separate answer and tool-use metrics, failure taxonomy and paired statistical comparisons.
- **Compute:** final A1/B1 results measured on Kaggle with an NVIDIA Tesla T4.

### Verified distillation pipeline (A1)

```mermaid
flowchart LR
    Q[FinQA training questions] --> T[Teacher sampling]
    T --> V[Execute tools and verify answers]
    V --> A[Accepted trajectories]
    L[Language-core data] --> D[Assemble training data]
    R[Audited domain reasoning] --> D
    A --> D
    D --> S[LoRA student]
    S --> E[Tool-augmented evaluation]
    E --> M[Accuracy, verification and error analysis]
```

A1 accepted **300 verified teacher trajectories** (60% teacher pass rate), alongside language-core and audited Fino1 domain-reasoning data. All teacher responses are cached with request-level provenance. The training pipeline masks non-assistant content from the supervised loss.

The tool-augmented environment exposes two tools:

- `search_report(query)` — BM25 retrieval over financial report passages and table rows.
- `calculate(expression)` — safe arithmetic expression evaluation.

The independent FinQA answer verifier and program executor were checked against the official evaluator on all **6,251 training examples**, with **6,251 matches and zero mismatches**. This verifies executor parity only, not model accuracy. See [M1 validation](docs/M1_VALIDATION.md).

### B2 — student-aware trajectory distillation

B2 tests two SmartAD-style changes jointly while retaining A1's training questions, split membership, non-tool examples, LoRA recipe, and seeds.

1. Use A1's verified trajectory as the first candidate and attempt nine additional teacher samples per question (**K = 10**).
2. Keep only execution-verified candidates; select the trajectory with the lowest assistant-turn-averaged per-token negative log-likelihood under the untrained student.
3. Apply segment weights to tool trajectories only: **reason 1.0**, **action 1.5**, **final answer 2.0**. Other training examples retain unit weight.
4. Evaluate B2 and the original A1 adapters on the same **dev883** questions; use dev200 for secondary comparisons against existing baselines.

The notebook validates A1 inputs, supports cached candidate sampling and checkpointed multi-session execution, and refuses incomplete candidate pools by default. CPU dry-run validation has passed; the Kaggle preflight has also passed, but candidate generation and full GPU training/evaluation are not complete. No B2 accuracy claim is made.

See [B2 design and limitations](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_DESIGN.md) and [B2 configuration](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/configs/b2.yaml).

## Repository structure

The following paths are on the [active research branch](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline).

| Path | Purpose |
| :--- | :--- |
| [`a1/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/a1) | Data audits, teacher sampling and caches, training, evaluation, statistics, and B2 modules |
| [`domain/finqa/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/domain/finqa) | Dataset preparation, retrieval, arithmetic, and answer verification |
| [`configs/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/configs) | Pinned experiment settings for A1 and B2 |
| [`notebooks/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/notebooks) | Self-contained Kaggle experiment notebooks |
| [`scripts/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/scripts) | Notebook generation and reproducibility utilities |
| [`tests/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/tests) | Unit, integration, and CPU dry-run tests |
| [`docs/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/docs) | Protocol, research design, validation, and execution guides |
| [`results/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/results) | Measured aggregate metrics and final A1/B1 report |

## Reproduce the experiments

Clone the active research branch:

```bash
git clone --branch a1-kaggle-pipeline https://github.com/Dominic12012006/specialist-distillation.git
cd specialist-distillation
```

| Notebook | Purpose | Documentation |
| :--- | :--- | :--- |
| [A1_FINAL_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/notebooks/A1_FINAL_COMPLETE.ipynb) | Final A0/A1/B1 experiment matrix | [A1 notebook guide](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/A1_NOTEBOOK_GUIDE.md) |
| [B2_SMARTAD_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/notebooks/B2_SMARTAD_COMPLETE.ipynb) | Candidate selection, weighted training, and A1/B2 reevaluation | [B2 design](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_DESIGN.md) |

1. Import the required notebook into Kaggle and enable internet access and a GPU for model training/evaluation.
2. Configure Kaggle Secrets: `TEACHER_API_KEY` or `TEACHER_API_KEY_OPENROUTER` for sampling, and `HF_TOKEN` where access to gated datasets or models is required.
3. For B2, attach the saved A1 notebook **output** containing `a1_final/work`, `a1_final/runs`, and `config_used.yaml`. Allow the input and provenance checks to pass before candidate generation.
4. Run cells in order. Preserve output versions between sessions and attach previous outputs for resumption; completed work is designed to be skipped.

The repository embeds project code in generated notebooks and pins the relevant dependencies. Adapter weights, raw data, large checkpoints and teacher caches are intentionally excluded from Git. Full reproduction requires the relevant Kaggle artifacts and authorized dataset/API access.

CPU-side checks and notebook regeneration (with project dependencies installed):

```bash
python3 -m pytest -q
python3 scripts/build_a1_final_notebook.py
python3 scripts/build_b2_notebook.py
```

## Limitations and next steps

- The 200-question development evaluation is limited in statistical power. B2 expands the evaluation to all 883 dev questions.
- A1's non-answering rate is an unresolved reliability problem. Retrieval failures and operand/formula errors also remain significant.
- Teacher sampling uses mixed upstream providers, and B2 reuses A1 candidates sampled at a different temperature.
- B2 jointly tests selection and weighting; separate ablations are reserved for later work.
- The original A1 report describes Holm correction across the entire comparison family, whereas the implementation applied it per metric. The aggregate audit found that correcting across all tests would not change the reported evidence labels. B2 is designed to use a single whole-family correction.
- The sealed FinQA test remains untouched; no test-set performance or generalization claim is made.

---

**Author:** [Dominic Thomas](https://github.com/Dominic12012006) · Research prototype under active development.
