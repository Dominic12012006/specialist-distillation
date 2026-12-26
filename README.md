# Specialist Distillation for Tool-Augmented Reasoning

Research on training compact, domain-specialist language models to reason over financial documents, invoke tools, and produce execution-verified answers through teacher–student distillation.

**Research question:** Can a 1.5B-parameter student learn useful, verifiable financial reasoning from a larger teacher, and how does verified trajectory distillation compare with supervised training on human gold programs?

**Current status (26 December 2026):** the A0, A1, B1 and B2 experiments are complete on FinQA development questions, with three seeds per trained arm. B2 (SmartAD-style trajectory selection and weighted loss) did **not** show an improvement over A1. The official test split remains sealed, and the teacher itself has not been evaluated yet.

> The active research implementation, notebooks, and measured results live on the [`a1-kaggle-pipeline` branch](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline). This README is the overview for the default branch; the original M0/M1 groundwork is retained on `main`.

## Results at a glance

All values are percentages on FinQA **development** questions, not held-out test performance. Trained arms report mean ± sample standard deviation across seeds **42, 123, 456**; A0 baselines are single deterministic runs. "Supported" means the comparison passed the project's pre-specified rule: three seeds, every per-seed test below 0.05 after correction, and a 95% interval that excludes zero.

### B2 vs A1 on all 883 dev questions (primary comparison)

| Experiment | Strict accuracy | Fully verified trajectory | Answered within turn limit |
| :--- | ---: | ---: | ---: |
| A1 — verified teacher distillation | 42.1 ± 0.8 | 40.8 ± 0.8 | 83.3 ± 4.2 |
| B2 — A1 + trajectory selection + weighted loss | 42.9 ± 1.3 | 41.3 ± 0.8 | 85.6 ± 2.4 |

The accuracy difference is **+0.8 points (95% CI -0.7 to +2.3): not supported.** B2 was ahead in two seeds and behind in one.

![Strict accuracy of A1 and B2 per seed](https://raw.githubusercontent.com/Dominic12012006/specialist-distillation/a1-kaggle-pipeline/results/B2/figures/a1_vs_b2_per_seed.png)

### All arms on the shared 200 dev questions (secondary comparison)

| Experiment | Strict accuracy | Fully verified trajectory | Answered within turn limit |
| :--- | ---: | ---: | ---: |
| A0 — zero-shot | 3.0 | 0.0 | 100.0 |
| A0 — few-shot | 11.0 | 4.5 | 99.5 |
| B1 — size-matched gold programs | 32.8 ± 0.6 | 32.0 ± 0.9 | 99.3 ± 0.3 |
| B1 — full gold programs | 38.5 ± 1.0 | 38.0 ± 1.0 | 100.0 ± 0.0 |
| A1 — verified teacher distillation | 38.8 ± 0.3 | 38.0 ± 0.5 | 81.3 ± 5.6 |
| B2 — A1 + selection + weighted loss | 40.2 ± 0.3 | 39.7 ± 0.6 | 84.3 ± 1.5 |

These 200 questions are harder for A1 than the full set, so the two tables cannot be compared with each other.

**Key findings**

- **Distillation works against the untrained model.** A1 gains 35.8 points over zero-shot and 27.8 over few-shot; B2 gains 37.2 and 29.2. All four are supported.
- **Teacher data is not shown to beat human gold programs.** Neither A1 nor B2 is supported against either B1 control. The closest case is B2 over size-matched B1 (+7.3 points): its interval excludes zero, but the corrected tests do not pass.
- **SmartAD-style selection and weighting gave no detectable gain.** The design could detect about 2.2 points; SmartAD reports effects of about 1 to 2. A small effect is therefore still possible.
- **Non-answering is the main known weakness.** A1 and B2 give no final answer to roughly 15% of the 883 questions, while B1 almost always answers (measured on the 200-question set).

**Measured artifacts:** B2 [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/B2/B2_ANALYSIS.md) · [report](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/B2/B2_FINAL_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/B2/b2_results.json) · [execution notes](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_EXECUTION_NOTES.md) — A1/B1 [report](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/A1/A1_FINAL_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/A1/final_results.json) · [CSV](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/results/A1/final_results.csv)

## Experimental design

| Arm | Method | Status |
| :--- | :--- | :--- |
| A0 zero-shot | Base student with tool protocol and no demonstrations | Complete |
| A0 few-shot | Base student with two training-set demonstrations | Complete |
| A1 | Language-core data + audited domain reasoning + execution-verified teacher trajectories | Complete |
| B1 size-matched | 300 human gold-program trajectories before splitting; same trajectory count as A1 | Complete |
| B1 full | All 2,699 eligible human gold-program trajectories before splitting | Complete |
| B2 | A1 + student-aware trajectory selection + segment-weighted loss | Complete |
| T0 | The teacher itself on the same dev questions | Pending |
| X1–X5 | Layer, selection, verification and staging ablations | Proposed |
| L0–L4 | Language-core size sweep | Proposed |
| A2–A6 | Logit-level distillation arms | Proposed; held back until A1 beats B1 |

### Model and training setup

- **Teacher:** `openai/gpt-oss-120b` through OpenRouter; request and upstream-provider provenance recorded.
- **Student:** `Qwen/Qwen2.5-1.5B-Instruct`.
- **Training:** LoRA (rank 32, alpha 64, dropout 0.05), 3 epochs, learning rate 2e-4, micro-batch 2, gradient accumulation 8, maximum sequence length 3,072.
- **Dataset:** [FinQA](https://github.com/czyssrs/FinQA), official splits: 6,251 train, 883 dev, 1,147 test. Data sources and prepared files are hash-checked; the test split is sealed.
- **Evaluation:** deterministic greedy decoding, fixed dev question sets, separate answer and tool-use metrics, failure taxonomy and paired statistical comparisons.
- **Compute:** A1, B1 and B2 results measured on Kaggle with an NVIDIA Tesla T4.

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

**What ran.** All 2,700 new teacher attempts finished, giving 2,753 verified candidates including the 300 reused from A1. Selection replaced A1's trajectory for 263 of 299 questions.

**Deviations.**

- One question had no usable candidate, leaving 299 tool trajectories instead of 300.
- The selected trajectories contain no reasoning tokens, so only the action and final weights applied.
- Teacher requests used both OpenRouter and Groq.
- The teacher cache holds 15 duplicate keys, 12 with differing responses. Every candidate was re-verified independently of the cache.

See the [execution notes](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_EXECUTION_NOTES.md), [B2 design](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_DESIGN.md) and [B2 configuration](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/configs/b2.yaml).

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
| [`results/`](https://github.com/Dominic12012006/specialist-distillation/tree/a1-kaggle-pipeline/results) | Measured metrics, reports and figures for A1/B1 and B2 |

## Reproduce the experiments

Clone the active research branch:

```bash
git clone --branch a1-kaggle-pipeline https://github.com/Dominic12012006/specialist-distillation.git
cd specialist-distillation
```

| Notebook | Purpose | Documentation |
| :--- | :--- | :--- |
| [A1_FINAL_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/notebooks/A1_FINAL_COMPLETE.ipynb) | Final A0/A1/B1 experiment matrix | [A1 notebook guide](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/A1_NOTEBOOK_GUIDE.md) |
| [B2_SMARTAD_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/notebooks/B2_SMARTAD_COMPLETE.ipynb) | Candidate selection, weighted training, and A1/B2 reevaluation (includes corrections made after the run) | [B2 design](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/docs/B2_DESIGN.md) |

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
python3 scripts/build_b2_report.py      # re-audits the B2 results and rebuilds the report
```

## Limitations and next steps

- All results are on development questions, for one student size (1.5B) and one domain. The sealed FinQA test is untouched, so no test-set claim is made.
- B2 tests selection and weighting jointly; neither can be credited or blamed separately.
- Teacher sampling used mixed upstream providers, and B2 reuses A1 candidates sampled at a different temperature.
- B2's per-question scores and training logs have not been downloaded from Kaggle, so its bootstrap intervals could not be recomputed here.
- The original A1 report describes Holm correction across the entire comparison family, whereas the implementation applied it per metric. The aggregate audit found that correcting across all tests would not change the reported evidence labels. B2 uses a single whole-family correction.

**Next, in order:**

1. Download the B2 per-question scores and traces, and diagnose the non-answers.
2. Evaluate the teacher (T0) on the same questions.
3. Decide on a recipe change.
4. Open the sealed test once, after freezing the final selection.

The full list is in the [project status](https://github.com/Dominic12012006/specialist-distillation/blob/a1-kaggle-pipeline/PROJECT_COMPLETION_STATUS.md).

---

**Author:** [Dominic Thomas](https://github.com/Dominic12012006) · Research prototype under active development.
