# Specialist Distillation for Tool-Augmented Reasoning

Research on training compact, domain-specialist language models to reason over financial documents, invoke tools, and produce execution-verified answers through teacher–student distillation.

**Research question:** Can a 1.5B-parameter student learn useful, verifiable financial reasoning from a larger teacher, and how does verified trajectory distillation compare with supervised training on human gold programs?

**Current status (28 December 2026):** A0, A1, B1, B2, the language-core sweep up to 1,000 examples and the ablations X1–X5 are complete on all 883 FinQA development questions, with three seeds per trained arm. Confidence, typo and quantization measurements for A1 are complete too. The 3B student has not been run. The sealed test split has not been evaluated, and the teacher itself has not been scored yet. There is enough for a focused paper draft, but not for submission: see [paper readiness](docs/PAPER_READINESS.md).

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

### Which parts of the recipe matter?

Each ablation changes one thing in A1. X3 splits B2 into its two ingredients.

| Arm | Change to A1 | Strict accuracy | Answered | Difference from A1 (95% CI) | Evidence |
| :--- | :--- | ---: | ---: | ---: | :--- |
| X1 | No domain layer | 41.3 ± 1.0 | 84.2 ± 0.9 | −0.8 (−2.1 to +0.7) | not supported |
| X2 | No tool-trajectory layer | 0.7 ± 0.5 | 99.7 ± 0.3 | **−41.4 (−44.3 to −38.4)** | **supported** |
| X3 selection | Trajectory selection only | 41.8 ± 1.2 | 86.1 ± 1.7 | −0.3 (−1.9 to +1.3) | not supported |
| X3 weighting | Weighted loss only | 43.3 ± 0.9 | 83.9 ± 3.4 | +1.2 (+0.1 to +2.3) | not supported |
| X4 | Teacher trajectories not verified | 40.5 ± 1.4 | 77.3 ± 7.6 | −1.6 (−3.3 to +0.1) | not supported |
| X5 | Staged instead of mixed training | 40.7 ± 1.0 | 82.3 ± 3.3 | −1.4 (−3.0 to +0.1) | not supported |

![Ablation effects](https://raw.githubusercontent.com/Dominic12012006/specialist-distillation/main/results/followup/ablations/figures/ablation_effects.png)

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

### Is A1 reliable enough to deploy?

| Arm | Accuracy, all questions | Accuracy on its most confident half | Change with typos (200 questions) |
| :--- | ---: | ---: | ---: |
| A1 | 42.1 ± 0.8 | 60.0 ± 2.7 | −0.3 |
| B2 | 42.9 ± 1.3 | 60.3 ± 1.2 | −3.3 |
| B1 full | 39.5 ± 0.6 | 40.9 ± 1.8 | −4.8 |
| B1 size-matched | 32.6 ± 0.4 | 33.3 ± 1.6 | −4.7 |

| A1 version | Size | Strict accuracy | Difference from A1 (95% CI) | Evidence |
| :--- | ---: | ---: | ---: | :--- |
| 16-bit | 3.09 GB | 42.1 ± 0.8 | – | – |
| 8-bit (Q8_0) | 1.65 GB | 39.4 ± 0.6 | −2.7 (−4.4 to −1.1) | not supported |
| 4-bit (Q4_K_M) | 0.99 GB | 38.2 ± 1.9 | −3.9 (−5.7 to −2.1) | not supported |

![Accuracy by coverage](https://raw.githubusercontent.com/Dominic12012006/specialist-distillation/main/results/followup/reliability/figures/risk_coverage.png)

**Key findings**

- **The tool trajectories carry the recipe.** Without them the model stops calling tools and accuracy falls to 0.7%. No accuracy effect was detected for the domain layer, verification, staging or selection; effects of about 1 to 3 points remain possible.
- **The weighted loss is a lead, not a result.** It adds about 1.2 points with or without selection, but does not meet the evidence rule.
- **Distillation beats human data at equal question count, not the full human set.** A1 is supported over size-matched B1 but not over full B1, so the project's main gate (A1 must beat both) has **not passed**. A1 also uses domain and language data that B1 does not have.
- **The language core has no detectable effect on FinQA accuracy.** None of the three comparisons with L0 is supported, and all intervals lie within about ±2 points.
- **It does protect instruction following.** Without it, IFEval falls below the untrained model; 250 examples are enough to avoid that. This statistic is exploratory.
- **SQuAD scores drop in every trained arm, mostly because answers get longer.** The reply contains a correct answer about as often as before training (82–85% vs 81%), so a loss of comprehension is not shown. This is exploratory.
- **SmartAD-style selection and weighting gave no detectable gain over A1.** An effect of 1 to 2 points is still possible.
- **About 15% of questions get no final answer from A1 and B2.** The model mostly repeats the same call. Removing the domain or the language layer does not stop this, so the teacher's tool trajectories are the main suspect, though no run isolates them. These are mostly hard questions: B1 full answers almost all of them and gets 15% right.

- **A1's confidence can rank its answers; the human-data arms' confidence barely can.** It is not a probability: A1 reports about 93% confidence on answers that are right 51% of the time. This is exploratory.
- **Typos barely affect A1.** B1 copies the question, typos included, into its search, while A1 writes its own query. The accuracy differences do not meet the evidence rule.
- **Quantized A1 probably loses 3 to 4 points.** The inference software changed as well, so quantization is not isolated as the cause.

**Reports:** reliability [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/reliability/RELIABILITY_ANALYSIS.md). Ablation [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/ablations/ABLATION_ANALYSIS.md) · [Kaggle report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/ablations_results/FOLLOWUP_REPORT.md). Follow-up [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/FOLLOWUP_ANALYSIS.md) · [Kaggle report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/FOLLOWUP_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/followup/followup_results.json). B2 [analysis](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/B2/B2_ANALYSIS.md) · [report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/B2/B2_FINAL_REPORT.md) · [execution notes](https://github.com/Dominic12012006/specialist-distillation/blob/main/docs/B2_EXECUTION_NOTES.md). A1/B1 on 200 questions [report](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/A1/A1_FINAL_REPORT.md) · [JSON](https://github.com/Dominic12012006/specialist-distillation/blob/main/results/A1/final_results.json).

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
| X1–X5 | Layer, selection, weighting, verification and staging ablations | Complete |
| 3B student | A0, A1 and B1 with the planned main student | Pending: notebook ready |
| Confidence, typos | A1, B2 and both B1 arms | Complete |
| Quantization | A1 in 8-bit and 4-bit | Accuracy complete; 16-bit llama.cpp control and laptop speed pending |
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
| [FOLLOWUP_NO_API_COMPLETE.ipynb](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/FOLLOWUP_NO_API_COMPLETE.ipynb) | Experiments that need no teacher API (L3, C1–C3 and the 3B student are still pending) | [Notebook guide](https://github.com/Dominic12012006/specialist-distillation/blob/main/notebooks/README.md) |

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
python3 scripts/build_ablation_report.py    # re-audits the ablations and rebuilds the tables
python3 scripts/build_reliability_report.py # re-audits confidence, typos and quantization
```

## Limitations and next steps

- All results are on development questions, for one student size (1.5B) and one domain. The sealed FinQA test has not been evaluated, so no test-set claim is made. Its questions were only read to keep overlapping text out of training.
- The ablations can detect accuracy differences of about 1.5 to 2.4 points. Smaller effects would be missed.
- X4 is a weak test of verification: 208 of its 300 unfiltered trajectories would have passed anyway.
- Teacher sampling used mixed upstream providers, and B2 reuses A1 candidates sampled at a different temperature.
- In the language-core sweep, more data also means more training steps. The two effects cannot be separated.
- All 17 planned accuracy comparisons were recomputed exactly from per-question scores. The verified-trajectory flags and traces of A1 and B2 are still on Kaggle, so those intervals were only checked for plausibility.
- Quantized models ran in llama.cpp and A1 in Transformers, without a 16-bit llama.cpp control. Laptop speed and memory are not measured.
- The original A1 report describes Holm correction across the entire comparison family, whereas the implementation applied it per metric. The aggregate audit found that correcting across all tests would not change the reported evidence labels. B2 uses a single whole-family correction.

**Next, in order:**

1. Evaluate the teacher (T0) on the same questions.
2. Run the 3B student, and ideally a run on teacher tool trajectories alone.
3. Download the traces of A1 and B2 from Kaggle.
4. Freeze the arms and the analysis, then open the sealed test once.

Optional: the 16-bit llama.cpp control and laptop speed, L3 and C1–C3, a second domain.

The full list is in the [project status](https://github.com/Dominic12012006/specialist-distillation/blob/main/PROJECT_COMPLETION_STATUS.md).

---

**Author:** [Dominic Thomas](https://github.com/Dominic12012006) · Research prototype under active development.
