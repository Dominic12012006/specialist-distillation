# A1 Final Report (auto-generated)

Generated 2026-12-18T18:35:08Z from measured outputs only. Nothing below is an expectation: arms and seeds that did not run are listed as NOT RUN.

## 1. What was run
- Evaluation preset: **dev200**; questions per run: 200 (identical question ids for every arm and seed).
- Completed arms: A0_zeroshot: seeds baseline; A0_fewshot: seeds baseline; A1: seeds 123, 42, 456; B1_size_matched: seeds 123, 42, 456; B1_full: seeds 123, 42, 456.
- **NOT RUN:** none.
- Training seeds requested: 42, 123, 456.
- Sealed test split: **unopened**.

## 2. Data and provenance
- A1 training layers: {"language_core": 1136, "domain_reasoning": 375, "tool_trajectory": 290}; B1 full: 2699; B1 size-matched: 300 examples.
- Domain-reasoning (Fino1) layer: 400 audited examples used; audited; final scope: language-core + audited domain reasoning + tool use.
- Teacher: openai/gpt-oss-120b; verified trajectories 300; pass rate 0.6.
- Teacher request provenance (endpoint host / upstream provider / model returned): {"with_provenance": 2090, "without_provenance_legacy": 0, "models_requested": {"openai/gpt-oss-120b": 2090}, "endpoints": {"openrouter.ai": 2090}, "served_by": {"Crusoe": 985, "BaseTen": 505, "Amazon Bedrock": 44, "PrimeIntellect": 514, "Parasail": 19, "DeepInfra": 1, "CoreWeave": 10, "AkashML": 12}}
- Few-shot demonstration question ids: ["ETR/2004/page_186.pdf-1", "ETR/2015/page_24.pdf-2"]

## 3. Results (mean ± sample std across training seeds; A0 arms are deterministic single runs)

| metric | A0_zeroshot | A0_fewshot | A1 | B1_size_matched | B1_full |
|---|---|---|---|---|---|
| accuracy, strict format (all dev) | 0.030 | 0.110 | 0.388 ± 0.003 | 0.328 ± 0.006 | 0.385 ± 0.010 |
| accuracy, strict (label-clean questions) | 0.034 | 0.124 | 0.424 ± 0.006 | 0.356 ± 0.000 | 0.422 ± 0.006 |
| accuracy, lenient (last number) | 0.080 | 0.110 | 0.388 ± 0.003 | 0.328 ± 0.006 | 0.385 ± 0.010 |
| fully verified trajectory | 0.000 | 0.045 | 0.380 ± 0.005 | 0.320 ± 0.009 | 0.380 ± 0.010 |
| used both tools | 0.070 | 0.200 | 0.827 ± 0.049 | 0.997 ± 0.003 | 1.000 ± 0.000 |
| tool-call execution success | 0.977 | 0.979 | 0.993 ± 0.003 | 0.984 ± 0.010 | 0.992 ± 0.006 |
| calculate result matches gold (corrected rule) | 0.000 | 0.050 | 0.428 ± 0.013 | 0.352 ± 0.003 | 0.403 ± 0.006 |
| retrieval operand coverage | 0.698 | 0.703 | 0.797 ± 0.018 | 0.661 ± 0.000 | 0.661 ± 0.000 |
| answered within turn limit | 1.000 | 0.995 | 0.813 ± 0.056 | 0.993 ± 0.003 | 1.000 ± 0.000 |
| strict format marker | 0.385 | 0.960 | 0.813 ± 0.056 | 0.993 ± 0.003 | 1.000 ± 0.000 |

Per-seed values are in `final_results.json` / `final_results.csv`. Accuracy and tool-use success are separate rows by design: a model can be right without using the tools.

## 4. Failure taxonomy (mean number of questions per category; categories are mutually exclusive)

| category | A0_zeroshot | A0_fewshot | A1 | B1_size_matched | B1_full |
|---|---|---|---|---|---|
| verified_correct | 0.0 | 9.0 | 76.0 | 64.0 | 76.0 |
| correct_answer_unverified_trajectory | 6.0 | 13.0 | 1.6667 | 1.6667 | 1.0 |
| tool_protocol_failure | 4.0 | 1.0 | 2.0 | 4.3333 | 3.3333 |
| no_final_answer | 0.0 | 0.0 | 36.3333 | 0.0 | 0.0 |
| formatting_failure | 10.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| never_called_calculate | 171.0 | 149.0 | 0.0 | 0.0 | 0.0 |
| retrieval_failure | 4.0 | 15.0 | 32.0 | 77.6667 | 79.3333 |
| correct_calculation_wrong_final_answer | 0.0 | 0.0 | 7.3333 | 6.0 | 4.3333 |
| incorrect_operands | 5.0 | 2.0 | 25.0 | 23.6667 | 14.6667 |
| incorrect_formula | 0.0 | 11.0 | 17.0 | 16.3333 | 15.6667 |
| incorrect_calculation | 0.0 | 0.0 | 2.6667 | 6.3333 | 5.6667 |

The taxonomy is heuristic (operand/operator comparison with the gold program) and is intended for error analysis, not as ground truth.

## 5. Pre-specified paired comparisons (reference arm → treatment arm)

### A0_zeroshot → A1 — correct_strict
- n = 200 questions; seeds: 1 vs 3.
- Accuracy (mean ± std over seeds): A0_zeroshot (0.03, None), A1 (0.3883, 0.0029).
- Seed-averaged difference (A1 − A0_zeroshot): 0.3583 (paired bootstrap over questions, 95% CI [0.295, 0.4217]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: A1-only 75, A0_zeroshot-only 3, p=0.0, Holm(family) p=0.0; seed baseline|42: A1-only 73, A0_zeroshot-only 1, p=0.0, Holm(family) p=0.0; seed baseline|456: A1-only 73, A0_zeroshot-only 2, p=0.0, Holm(family) p=0.0
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0)

### A0_fewshot → A1 — correct_strict
- n = 200 questions; seeds: 1 vs 3.
- Accuracy (mean ± std over seeds): A0_fewshot (0.11, None), A1 (0.3883, 0.0029).
- Seed-averaged difference (A1 − A0_fewshot): 0.2783 (paired bootstrap over questions, 95% CI [0.2117, 0.3467]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: A1-only 64, A0_fewshot-only 8, p=0.0, Holm(family) p=0.0; seed baseline|42: A1-only 64, A0_fewshot-only 8, p=0.0, Holm(family) p=0.0; seed baseline|456: A1-only 62, A0_fewshot-only 7, p=0.0, Holm(family) p=0.0
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0)

### B1_size_matched → A1 — correct_strict
- n = 200 questions; seeds: 3 vs 3.
- Accuracy (mean ± std over seeds): B1_size_matched (0.3283, 0.0058), A1 (0.3883, 0.0029).
- Seed-averaged difference (A1 − B1_size_matched): 0.06 (paired bootstrap over questions, 95% CI [0.0017, 0.1183]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: A1-only 29, B1_size_matched-only 18, p=0.143865, Holm(family) p=0.57546; seed 42|42: A1-only 30, B1_size_matched-only 17, p=0.078941, Holm(family) p=0.473646; seed 456|456: A1-only 28, B1_size_matched-only 16, p=0.096142, Holm(family) p=0.48071
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05

### B1_full → A1 — correct_strict
- n = 200 questions; seeds: 3 vs 3.
- Accuracy (mean ± std over seeds): B1_full (0.385, 0.01), A1 (0.3883, 0.0029).
- Seed-averaged difference (A1 − B1_full): 0.0033 (paired bootstrap over questions, 95% CI [-0.06, 0.065]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: A1-only 26, B1_full-only 23, p=0.77545, Holm(family) p=1.0; seed 42|42: A1-only 28, B1_full-only 27, p=1.0, Holm(family) p=1.0; seed 456|456: A1-only 27, B1_full-only 29, p=0.893853, Holm(family) p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05 bootstrap CI of the seed-averaged difference includes 0

### A0_zeroshot → A1 — trajectory_verified
- n = 200 questions; seeds: 1 vs 3.
- Accuracy (mean ± std over seeds): A0_zeroshot (0.0, None), A1 (0.38, 0.005).
- Seed-averaged difference (A1 − A0_zeroshot): 0.38 (paired bootstrap over questions, 95% CI [0.3183, 0.4433]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: A1-only 77, A0_zeroshot-only 0, p=0.0, Holm(family) p=0.0; seed baseline|42: A1-only 75, A0_zeroshot-only 0, p=0.0, Holm(family) p=0.0; seed baseline|456: A1-only 76, A0_zeroshot-only 0, p=0.0, Holm(family) p=0.0
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0)

### A0_fewshot → A1 — trajectory_verified
- n = 200 questions; seeds: 1 vs 3.
- Accuracy (mean ± std over seeds): A0_fewshot (0.045, None), A1 (0.38, 0.005).
- Seed-averaged difference (A1 − A0_fewshot): 0.335 (paired bootstrap over questions, 95% CI [0.2733, 0.3983]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: A1-only 69, A0_fewshot-only 1, p=0.0, Holm(family) p=0.0; seed baseline|42: A1-only 69, A0_fewshot-only 3, p=0.0, Holm(family) p=0.0; seed baseline|456: A1-only 68, A0_fewshot-only 1, p=0.0, Holm(family) p=0.0
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0)

### B1_size_matched → A1 — trajectory_verified
- n = 200 questions; seeds: 3 vs 3.
- Accuracy (mean ± std over seeds): B1_size_matched (0.32, 0.0087), A1 (0.38, 0.005).
- Seed-averaged difference (A1 − B1_size_matched): 0.06 (paired bootstrap over questions, 95% CI [0.0033, 0.1167]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: A1-only 28, B1_size_matched-only 17, p=0.135156, Holm(family) p=0.540624; seed 42|42: A1-only 29, B1_size_matched-only 17, p=0.103805, Holm(family) p=0.519025; seed 456|456: A1-only 27, B1_size_matched-only 14, p=0.059584, Holm(family) p=0.357504
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05

### B1_full → A1 — trajectory_verified
- n = 200 questions; seeds: 3 vs 3.
- Accuracy (mean ± std over seeds): B1_full (0.38, 0.01), A1 (0.38, 0.005).
- Seed-averaged difference (A1 − B1_full): -0.0 (paired bootstrap over questions, 95% CI [-0.0633, 0.0617]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: A1-only 25, B1_full-only 22, p=0.770867, Holm(family) p=1.0; seed 42|42: A1-only 26, B1_full-only 27, p=1.0, Holm(family) p=1.0; seed 456|456: A1-only 27, B1_full-only 29, p=0.893853, Holm(family) p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05 bootstrap CI of the seed-averaged difference includes 0


## 6. Training cost and data efficiency

| arm | train examples | supervised tokens | total tokens | optimizer steps | wall s (mean) | accuracy strict |
|---|---|---|---|---|---|---|
| A1 | 1798 | 263933 | 1111975 | 338.0 | 4639.2667 | 0.388 ± 0.003 |
| B1_size_matched | 288 | 24414 | 270271 | 54.0 | 761.5 | 0.328 ± 0.006 |
| B1_full | 2554 | 217446 | 2399185 | 479.0 | 7435.8667 | 0.385 ± 0.010 |

## 7. Limitations (generated from the actual run)

- The evaluation is on the development split only; no sealed-test claim is made unless Section 9 states it was opened.
- Retrieval is a ceiling for every arm: question-as-query top-5 retrieval surfaces all gold operands for roughly half of the questions.
- B1 contains only questions where one verbatim-question search grounds every operand, so it is skewed towards easier-retrieval questions.
- B1 has no rationale text and no language-core data; A1 has both (recipes differ by design).
- Failure categories are heuristic.
- Run scope: language-core + audited domain reasoning + tool use.
- Teacher trajectories require both tools; the student may over-call calculate.

## 8. Reproducibility

- config digest: 8db874cbeb4a195c
- protocol digest: 3fc3462fb6d163bb
- environment: {"python": "3.13.16", "gpu": "Tesla T4", "vram_gb": 14.6, "ram_gb": 31.3, "cpu_count": 4, "versions": {"torch": "2.11.0+cu130", "transformers": "4.57.6", "peft": "0.18.1", "datasets": "4.4.1", "accelerate": "1.12.0", "huggingface_hub": "0.36.0", "openai": "1.109.1"}, "data_seed": 42, "training_seeds_selected": [42, 123, 456]}

## 9. Sealed test

The sealed test split was NOT opened by this run.
