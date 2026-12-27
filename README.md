# Specialist Distillation for Tool-Augmented Reasoning

Research on training compact, domain-specialist language models to reason over financial documents, invoke tools, and produce execution-verified answers through teacher–student distillation.

**Research question:** Can a 1.5B-parameter student learn useful, verifiable financial reasoning from a larger teacher, and how does verified trajectory distillation compare with supervised training on human gold programs?

**Current status (27 December 2026):** A0, A1, B1 and B2 are complete on all 883 FinQA development questions, with three seeds per trained arm. The language-core sweep is complete up to 1,000 examples. The ablations, 3B student, calibration, robustness and quantization runs have not started. The sealed test split has not been evaluated, and the teacher itself has not been scored yet.

## Results at a glance

All values are percentages on FinQA **development** questions, not held-out test performance. Trained arms report mean ± sample standard deviation across seeds **42, 123, 456**; A0 baselines are single deterministic runs. "Supported" means the comparison passed the project's rule: three seeds, every per-seed test below 0.05 after correction, and a 95% interval that excludes zero.

### All arms on 883 dev questions

| Experiment | Strict accuracy | Fully verified trajectory | Answered within turn limit |
| :--- | ---: | ---: | ---: |
| A0: untrained, zero-shot | 4.4 | 0.1 | 99.7 |
| A0: untrained, few-shot | 12.6 | 3.5 | 99.7 |
| B1: size-matched human gold programs | 32.6 ± 0.4 | 31.9 ± 0.4 | 99.4 ± 0.4 |
| B1: full human gold programs | 39.5 ± 0.6 | 38.9 ± 0.5 | 100.0 ± 0.1 |
| A1: verified teacher distillation | 42.1 ± 0.8 | 40.8 ± 0.8 | 83.3 ± 4.2 |
| B2: A1 + trajectory selection + weighted loss | 42.9 ± 1.3 | 41.3 ± 0.8 | 85.6 ± 2.4 |

| Comparison | Accuracy difference (95% CI) | Evidence |
| :--- | ---: | :--- |
| A1 − B1 size-matched | +9.5 (+6.8 to +12.2) | **supported** |
| A1 − B1 full | +2.6 (−0.3 to +5.6) | not supported |
| B2 − B1 size-matched | +10.3 (+7.5 to +13.1) | **supported** |
| B2 − B1 full | +3.5 (+0.4 to +6.5) | not supported |
| B2 − A1 | +0.8 (−0.7 to +2.3) | not supported |

![Strict accuracy of all arms](https://raw.githubusercontent.com/Dominic12012006/specialist-distillation/main/results/followup/figures/all_arms_dev883.png)

### How much general language data does the specialist need?

L0, L1 and L2 are A1 with 0, 250 and 1,000 general-language training examples. A1 itself has 1,136. IFEval measures instruction following and SQuAD measures reading comprehension.

| Arm | Language examples | FinQA accuracy | IFEval prompts followed | SQuAD F1 |
| :--- | ---: | ---: | ---: | ---: |
| Untrained | – | 4.4 | 39.9 | 80.2 |
| L0 | 0 | 42.1 ± 0.4 | 33.7 ± 1.0 | 64.8 ± 6.1 |
| L1 | 250 | 41.3 ± 1.2 | 44.7 ± 1.6 | 75.2 ± 1.1 |
| L2 | 1,000 | 42.7 ± 1.3 | 45.0 ± 1.1 | 67.4 ± 1.6 |
| A1 | 1,136 | 42.1 ± 0.8 | 45.5 ± 0.6 | 66.9 ± 3.7 |
| B1 full | 0 | 39.5 ± 0.6 | 38.4 ± 1.1 | 75.7 ± 0.9 |

![Language-core sweep](https://raw.githubusercontent.com/Dominic12012006/specialist-distillation/main/results/followup/figures/language_core.png)

**Key findings**

- **Distillation beats human data at equal question count, not the full human set.** A1 is supported over size-matched B1 but not over full B1, so the project's main gate (A1 must beat both) has **not passed**. A1 also uses domain and language data that B1 does not have.
- **The language core has no detectable effect on FinQA accuracy.** None of the three comparisons with L0 is supported, and all intervals lie within about ±2 points.
- **It does protect instruction following.** Without it, IFEval falls below the untrained model; 250 examples are enough to avoid that. This statistic is exploratory.
- **Reading comprehension drops in every trained arm.** No tested amount of language data prevents it.
- **SmartAD-style selection and weighting gave no detectable gain over A1.** An effect of 1 to 2 points is still possible.
- **About 15% of questions get no final answer from A1 and B2.** The model mostly repeats the same call. Only about 1% of these questions had already reached the right result, so stopping the loops would not raise accuracy much. L0 does the same, so the language core is not the cause.

**Reports:** follow-up [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/FOLLOWUP_ANALYSIS.md) · [Kaggle report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/FOLLOWUP_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/followup_results.json). B2 [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/B2/B2_ANALYSIS.md) · [report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/B2/B2_FINAL_REPORT.md) · [execution notes](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/B2_EXECUTION_NOTES.md). A1/B1 on 200 questions [report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/A1/A1_FINAL_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/A1/final_results.json).

## Experimental design

| Arm | Method | Status |
| :--- | :--- | :--- |
| A0 zero-shot | Base student with tool protocol and no demonstrations | Complete |
| A0 few-shot | Base student with two training-set demonstrations | Complete |
| A1 | Language-core data + audited domain reasoning + execution-verified teacher trajectories | Complete |
| B1 size-matched | 300 human gold-program trajectories before splitting; same trajectory count as A1 | Complete |
| B1 full | All 2,699 eligible human gold-program trajectories before splitting | Complete |
| B2 | A1 + student-aware trajectory selection + segment-weighted loss | Complete |
| L0, L1, L2 | A1 with 0, 250 or 1,000 language-core examples, with IFEval and SQuAD probes | Complete |
| L3, C1–C3 | 5,000 language examples; one type of language data at a time | Pending: L3's data could not be built |
| T0 | The teacher itself on the same dev questions | Pending (needs the API) |
| X1–X5 | Layer, selection, verification and staging ablations | Pending: notebook ready |
| 3B student | A0, A1 and B1 with the planned main student | Pending: notebook ready |
| Confidence, typos, quantization | Reliability and deployment measurements for A1 | Pending: notebook ready |
| A2–A5 | Logit-level distillation arms | On hold until A1 beats both B1 arms |
| L4, A6 | 20,000 language examples; A1 with twice the steps | Optional |

### Model and training setup

- **Teacher:** `openai/gpt-oss-120b` through OpenRouter; request and upstream-provider provenance recorded.
- **Student:** `Qwen/Qwen2.5-1.5B-Instruct`.
- **Training:** LoRA (rank 32, alpha 64, dropout 0.05), 3 epochs, learning rate 2e-4, micro-batch 2, gradient accumulation 8, maximum sequence length 3,072.
- **Dataset:** [FinQA](https://github.com/czyssrs/FinQA), official splits: 6,251 train, 883 dev, 1,147 test. Data sources and prepared files are hash-checked; the test split is sealed.
- **Evaluation:** deterministic greedy decoding, fixed dev question sets, separate answer and tool-use metrics, failure taxonomy and paired statistical comparisons.
- **Compute:** all results measured on Kaggle with NVIDIA Tesla T4 GPUs.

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

See the [execution notes](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/B2_EXECUTION_NOTES.md), [B2 design](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/B2_DESIGN.md) and [B2 configuration](https://github.com/Dominic12012006/specialist-distillation/blob/main/configs/b2.yaml).

## Repository structure

The main paths are:

| Path | Purpose |
| :--- | :--- |
| [`a1/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/a1) | Data audits, teacher sampling and caches, training, evaluation, statistics, and B2 modules |
| [`domain/finqa/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/domain/finqa) | Dataset preparation, retrieval, arithmetic, and answer verification |
| [`configs/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/configs) | Pinned experiment settings for A1 and B2 |
| [`notebooks/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/notebooks) | Self-contained Kaggle experiment notebooks |
| [`scripts/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/scripts) | Notebook generation and reproducibility utilities |
| [`tests/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/tests) | Unit, integration, and CPU dry-run tests |
| [`docs/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/docs) | Protocol, research design, validation, and execution guides |
| [`results/`](https://github.com/Dominic12012006/specialist-distillation/tree/main/results) | Measured metrics, reports and figures for A1/B1, B2 and the follow-up |

## Reproduce the experiments

Clone the repository:

```bash
git clone https://github.com/Dominic12012006/specialist-distillation.git
cd specialist-distillation
```

| Notebook | Purpose | Documentation |
| :--- | :--- | :--- |
| [A1_FINAL_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/A1_FINAL_COMPLETE.ipynb) | Final A0/A1/B1 experiment matrix | [A1 notebook guide](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/A1_NOTEBOOK_GUIDE.md) |
| [B2_SMARTAD_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/B2_SMARTAD_COMPLETE.ipynb) | Candidate selection, weighted training, and A1/B2 reevaluation (includes corrections made after the run) | [B2 design](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/B2_DESIGN.md) |
| [FOLLOWUP_NO_API_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/FOLLOWUP_NO_API_COMPLETE.ipynb) | Experiments that need no teacher API (883-question gate and L0–L2 have run; the rest is pending) | [Notebook guide](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/README.md) |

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
python3 scripts/build_b2_report.py          # re-audits the B2 results and rebuilds the report
python3 scripts/build_followup_report.py    # re-audits the follow-up results and rebuilds the tables
```

## Limitations and next steps

- All results are on development questions, for one student size (1.5B) and one domain. The sealed FinQA test has not been evaluated, so no test-set claim is made. Its questions were only read to keep overlapping text out of training.
- B2 tests selection and weighting jointly; neither can be credited or blamed separately.
- Teacher sampling used mixed upstream providers, and B2 reuses A1 candidates sampled at a different temperature.
- In the language-core sweep, more data also means more training steps. The two effects cannot be separated.
- Per-question scores, probe answers and training logs have not been downloaded from Kaggle, so bootstrap intervals and probe scores could not be recomputed here.
- The original A1 report describes Holm correction across the entire comparison family, whereas the implementation applied it per metric. The aggregate audit found that correcting across all tests would not change the reported evidence labels. B2 uses a single whole-family correction.

**Next, in order:**

1. Download the per-question scores, traces and probe answers from Kaggle.
2. Run the ablations X1–X5; X1 and X2 also test where the loops come from.
3. Run the 3B student, then confidence, typos and quantization.
4. Fix the L3 data problem, then run L3 and C1–C3.
5. Evaluate the teacher (T0) on the same questions.
6. Choose and freeze the final recipe, then open the sealed test once.

The full list is in the [project status](https://github.com/Dominic12012006/specialist-distillation/blob/main/PROJECT_COMPLETION_STATUS.md).

---

**Author:** [Dominic Thomas](https://github.com/Dominic12012006) · Research prototype under active development.
