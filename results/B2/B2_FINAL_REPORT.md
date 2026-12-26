# B2 (SmartAD-style) Report (auto-generated)

Built offline by `scripts/build_b2_report.py` from the measured Kaggle files in this directory; the Kaggle session itself did not leave a report. Nothing was re-run. Interpretation: `B2_ANALYSIS.md`.

## 1. What was run
- Evaluation: **dev883** (identical question ids for A1 and B2; A1 re-evaluated from its original adapters with the same harness).
- Completed on this preset: A1: seeds 123, 42, 456; B2: seeds 123, 42, 456.
- Seeds requested: 42, 123, 456. Sealed test split: **unopened**.

## 2. B2 design implemented
- K = 10 teacher attempts per question: attempt 0 = A1's verified trajectory (reused, temperature 0.6), attempts 1..K-1 new at temperature 1.0 with per-sample seeds.
- Selection: lowest macro-averaged per-turn mean token NLL under the UNTRAINED student among verified candidates (ties: smaller k).
- Loss: weights reason 1 / action 1.5 / final 2 on tool trajectories only (final = whole last assistant message); A1's batch token-weighted averaging; all other data and the recipe identical to A1.

- teacher: openai/gpt-oss-120b
- tool trajectories: 299 selected (A1 has 300; see Section 11)
- empty segment: the selected tool trajectories contain 0 reason tokens, so the reason weight never applied and the effective scheme was action 1.5 / final 2

## 3. Candidate sampling and selection

- questions: 300
- selected: 299
- dropped_no_scorable_candidate: 1
- questions_where_a1_trajectory_was_replaced: 263
- questions_where_a1_trajectory_was_kept: 36
- questions_with_only_the_a1_candidate: 2
- mean_scored_candidates: 9.177
- mean_selected_nll: 0.5569
- mean_a1_nll: 0.6597
- mean_nll_gain_vs_a1: 0.1027
- selected_k_distribution: {'0': 36, '1': 31, '2': 23, '3': 34, '4': 33, '5': 25, '6': 30, '7': 24, '8': 36, '9': 27}
- verified attempts per k (new samples): {'1': 273, '2': 278, '3': 268, '4': 272, '5': 271, '6': 271, '7': 270, '8': 276, '9': 274}
- verified candidates per question: {'1': 2, '2': 2, '3': 4, '4': 7, '5': 3, '6': 10, '7': 9, '8': 12, '9': 37, '10': 214}
- teacher endpoints: {'openrouter.ai': 9296, 'api.groq.com': 99}
- teacher request provenance (served_by): {'Crusoe': 6500, 'AkashML': 352, 'Amazon Bedrock': 48, 'PrimeIntellect': 1009, 'BaseTen': 1181, 'Near AI': 104, 'Groq': 87, 'Cerebras': 2, 'CoreWeave': 9, 'SambaNova': 2, 'unknown': 99, 'Parasail': 2}

## 4. Results on dev883 (mean ± sample std across training seeds)

| metric | A1 | B2 |
|---|---|---|
| accuracy, strict (all questions) | 0.421 ± 0.008 | 0.429 ± 0.013 |
| accuracy, strict (label-clean) | 0.443 ± 0.008 | 0.450 ± 0.013 |
| fully verified trajectory | 0.408 ± 0.008 | 0.413 ± 0.008 |
| used both tools | 0.855 ± 0.039 | 0.874 ± 0.026 |
| answered within turn limit | 0.833 ± 0.042 | 0.856 ± 0.024 |
| calculate result matches gold | 0.449 ± 0.009 | 0.455 ± 0.011 |
| retrieval operand coverage | 0.805 ± 0.013 | 0.805 ± 0.006 |
| mean tool calls per question | 2.937 ± 0.194 | 2.823 ± 0.127 |

Accuracy and tool-use success are separate rows by design. Per-seed values are in `b2_results.json`.

### Failure taxonomy (mean questions per category; mutually exclusive)

| category | A1 | B2 |
|---|---|---|
| verified_correct | 360.6667 | 364.3333 |
| correct_answer_unverified_trajectory | 11.0 | 14.6667 |
| tool_protocol_failure | 17.0 | 13.6667 |
| no_final_answer | 134.6667 | 117.3333 |
| formatting_failure | 0.0 | 0.0 |
| never_called_calculate | 0.0 | 0.3333 |
| retrieval_failure | 143.3333 | 151.0 |
| correct_calculation_wrong_final_answer | 25.0 | 24.3333 |
| incorrect_operands | 109.6667 | 118.3333 |
| incorrect_formula | 60.0 | 59.3333 |
| incorrect_calculation | 21.6667 | 19.6667 |

## 5. Paired comparisons

Multiple-testing correction: Holm across all 6 per-seed tests of 2 comparisons x metrics.

### A1 → B2 — correct_strict
- n = 883 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): A1 [0.4209, 0.0077], B2 [0.4292, 0.0128].
- Seed-averaged difference (B2 − A1): **0.0083** (paired bootstrap over questions, 95% CI [-0.0072, 0.0234]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 64, A1-only 55, p=0.463488, Holm p=1.0; seed 42|42: B2-only 45, A1-only 53, p=0.479692, Holm p=1.0; seed 456|456: B2-only 70, A1-only 49, p=0.066291, Holm p=0.397746
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.

### A1 → B2 — trajectory_verified
- n = 883 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): A1 [0.4085, 0.008], B2 [0.4126, 0.0082].
- Seed-averaged difference (B2 − A1): **0.0042** (paired bootstrap over questions, 95% CI [-0.0102, 0.0185]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 54, A1-only 54, p=1.0, Holm p=1.0; seed 42|42: B2-only 41, A1-only 45, p=0.746534, Holm p=1.0; seed 456|456: B2-only 62, A1-only 47, p=0.179671, Holm p=0.898355
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.


## 6. Secondary: the 200-question subset (all arms, existing A1-run scores reused)

B2 is restricted to the same 200 dev questions A1/A0/B1 were evaluated on; A0 and B1 scores are the original ones from the A1 notebook output.

| metric | A0_zeroshot | A0_fewshot | A1 | B1_size_matched | B1_full | B2 |
|---|---|---|---|---|---|---|
| accuracy, strict (all questions) | 0.030 | 0.110 | 0.388 ± 0.003 | 0.328 ± 0.006 | 0.385 ± 0.010 | 0.402 ± 0.003 |
| accuracy, strict (label-clean) | 0.034 | 0.124 | 0.424 ± 0.006 | 0.356 ± 0.000 | 0.422 ± 0.006 | 0.435 ± 0.006 |
| fully verified trajectory | 0.000 | 0.045 | 0.380 ± 0.005 | 0.320 ± 0.009 | 0.380 ± 0.010 | 0.397 ± 0.006 |
| used both tools | 0.070 | 0.200 | 0.827 ± 0.049 | 0.997 ± 0.003 | 1.000 ± 0.000 | 0.858 ± 0.015 |
| answered within turn limit | 1.000 | 0.995 | 0.813 ± 0.056 | 0.993 ± 0.003 | 1.000 ± 0.000 | 0.843 ± 0.015 |

### A1 → B2 — correct_strict
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): A1 [0.3883, 0.0029], B2 [0.4017, 0.0029].
- Seed-averaged difference (B2 − A1): **0.0133** (paired bootstrap over questions, 95% CI [-0.015, 0.0417]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 13, A1-only 10, p=0.677639, Holm p=1.0; seed 42|42: B2-only 12, A1-only 10, p=0.831812, Holm p=1.0; seed 456|456: B2-only 15, A1-only 12, p=0.701108, Holm p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.

### A0_zeroshot → B2 — correct_strict
- n = 200 questions; seeds 1 vs 3; accuracy (mean ± std over seeds): A0_zeroshot [0.03, None], B2 [0.4017, 0.0029].
- Seed-averaged difference (B2 − A0_zeroshot): **0.3717** (paired bootstrap over questions, 95% CI [0.305, 0.4383]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: B2-only 77, A0_zeroshot-only 2, p=<1e-6, Holm p=<1e-6; seed baseline|42: B2-only 76, A0_zeroshot-only 2, p=<1e-6, Holm p=<1e-6; seed baseline|456: B2-only 76, A0_zeroshot-only 2, p=<1e-6, Holm p=<1e-6
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0).

### A0_fewshot → B2 — correct_strict
- n = 200 questions; seeds 1 vs 3; accuracy (mean ± std over seeds): A0_fewshot [0.11, None], B2 [0.4017, 0.0029].
- Seed-averaged difference (B2 − A0_fewshot): **0.2917** (paired bootstrap over questions, 95% CI [0.2233, 0.3617]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: B2-only 65, A0_fewshot-only 6, p=<1e-6, Holm p=<1e-6; seed baseline|42: B2-only 65, A0_fewshot-only 7, p=<1e-6, Holm p=<1e-6; seed baseline|456: B2-only 65, A0_fewshot-only 7, p=<1e-6, Holm p=<1e-6
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0).

### B1_size_matched → B2 — correct_strict
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): B1_size_matched [0.3283, 0.0058], B2 [0.4017, 0.0029].
- Seed-averaged difference (B2 − B1_size_matched): **0.0733** (paired bootstrap over questions, 95% CI [0.0133, 0.1333]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 28, B1_size_matched-only 14, p=0.043559, Holm p=0.653385; seed 42|42: B2-only 30, B1_size_matched-only 15, p=0.035698, Holm p=0.571168; seed 456|456: B2-only 32, B1_size_matched-only 17, p=0.044384, Holm p=0.653385
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05.

### B1_full → B2 — correct_strict
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): B1_full [0.385, 0.01], B2 [0.4017, 0.0029].
- Seed-averaged difference (B2 − B1_full): **0.0167** (paired bootstrap over questions, 95% CI [-0.0483, 0.0817]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 27, B1_full-only 21, p=0.470879, Holm p=1.0; seed 42|42: B2-only 27, B1_full-only 24, p=0.779768, Holm p=1.0; seed 456|456: B2-only 30, B1_full-only 29, p=1.0, Holm p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.

### A1 → B2 — trajectory_verified
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): A1 [0.38, 0.005], B2 [0.3967, 0.0058].
- Seed-averaged difference (B2 − A1): **0.0167** (paired bootstrap over questions, 95% CI [-0.01, 0.0433]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 12, A1-only 9, p=0.663624, Holm p=1.0; seed 42|42: B2-only 11, A1-only 8, p=0.647606, Holm p=1.0; seed 456|456: B2-only 15, A1-only 11, p=0.557197, Holm p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.

### A0_zeroshot → B2 — trajectory_verified
- n = 200 questions; seeds 1 vs 3; accuracy (mean ± std over seeds): A0_zeroshot [0.0, None], B2 [0.3967, 0.0058].
- Seed-averaged difference (B2 − A0_zeroshot): **0.3967** (paired bootstrap over questions, 95% CI [0.3333, 0.4617]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: B2-only 80, A0_zeroshot-only 0, p=<1e-6, Holm p=<1e-6; seed baseline|42: B2-only 78, A0_zeroshot-only 0, p=<1e-6, Holm p=<1e-6; seed baseline|456: B2-only 80, A0_zeroshot-only 0, p=<1e-6, Holm p=<1e-6
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0).

### A0_fewshot → B2 — trajectory_verified
- n = 200 questions; seeds 1 vs 3; accuracy (mean ± std over seeds): A0_fewshot [0.045, None], B2 [0.3967, 0.0058].
- Seed-averaged difference (B2 − A0_fewshot): **0.3517** (paired bootstrap over questions, 95% CI [0.285, 0.4167]; conditional on the seeds run).
- Per-seed exact sign tests: seed baseline|123: B2-only 73, A0_fewshot-only 2, p=<1e-6, Holm p=<1e-6; seed baseline|42: B2-only 71, A0_fewshot-only 2, p=<1e-6, Holm p=<1e-6; seed baseline|456: B2-only 72, A0_fewshot-only 1, p=<1e-6, Holm p=<1e-6
- **Evidence: supported (second arm better).** all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0).

### B1_size_matched → B2 — trajectory_verified
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): B1_size_matched [0.32, 0.0087], B2 [0.3967, 0.0058].
- Seed-averaged difference (B2 − B1_size_matched): **0.0767** (paired bootstrap over questions, 95% CI [0.0183, 0.1367]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 28, B1_size_matched-only 14, p=0.043559, Holm p=0.653385; seed 42|42: B2-only 29, B1_size_matched-only 14, p=0.031539, Holm p=0.536163; seed 456|456: B2-only 33, B1_size_matched-only 16, p=0.021294, Holm p=0.383292
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05.

### B1_full → B2 — trajectory_verified
- n = 200 questions; seeds 3 vs 3; accuracy (mean ± std over seeds): B1_full [0.38, 0.01], B2 [0.3967, 0.0058].
- Seed-averaged difference (B2 − B1_full): **0.0167** (paired bootstrap over questions, 95% CI [-0.05, 0.0833]; conditional on the seeds run).
- Per-seed exact sign tests: seed 123|123: B2-only 27, B1_full-only 21, p=0.470879, Holm p=1.0; seed 42|42: B2-only 27, B1_full-only 25, p=0.889884, Holm p=1.0; seed 456|456: B2-only 30, B1_full-only 28, p=0.895683, Holm p=1.0
- **Evidence: not supported.** not every seed's Holm-adjusted sign test is significant at 0.05; bootstrap CI of the seed-averaged difference includes 0.


## 7. Consistency checks

- A1 seed 123: re-evaluation (dev883, restricted to dev200) vs original dev200 scores: {'n_common': 200, 'agreement': 1.0, 'only_first_correct': 0, 'only_second_correct': 0}
- A1 seed 42: re-evaluation (dev883, restricted to dev200) vs original dev200 scores: {'n_common': 200, 'agreement': 1.0, 'only_first_correct': 0, 'only_second_correct': 0}
- A1 seed 456: re-evaluation (dev883, restricted to dev200) vs original dev200 scores: {'n_common': 200, 'agreement': 1.0, 'only_first_correct': 0, 'only_second_correct': 0}

## 8. Limitations

- Questions with a single verified candidate (only A1's) are unchanged by selection; the effect of selection is bounded by how many questions have several candidates.
- The 300 questions are those where A1's attempt verified, so the new attempts are drawn on a favourable subset of questions.
- Candidate 0 was sampled at temperature 0.6, candidates 1..K-1 at 1.0 (documented departure from SmartAD's uniform temperature).
- Selection and weighting are tested together (as B2 is defined); their separate contributions are the planned X3 ablation.
- Evaluation is on the development split only; the sealed test was not opened.
- SmartAD's reported effects are about 1-2 points; the confidence intervals above show what this experiment could and could not resolve.
- The reason segment was empty, so SmartAD's three-way weighting was not exercised as designed.
- Weighting also raised the tool layer's share of the loss relative to the other layers (15.8% of supervised tokens, 24.6% of the weighted loss).
- Teacher sampling mixed two endpoints and more than ten upstream providers; the request cache has 15 duplicate keys, 12 with differing responses.
- Per-question scores, traces, training logs and adapters' hashes were not downloaded; see Section 12.

## 9. Reproducibility

- protocol digest: 3fc3462fb6d163bb
- environment: {"python": "3.13.16", "gpu": "Tesla T4", "vram_gb": 14.6, "transformers": "4.57.6", "peft": "0.18.1", "torch": "2.11.0+cu130", "source": "candidate-sampling session (executed notebook); the training/evaluation session's env.json was not downloaded"}

## 10. Training cost

| arm | train examples | supervised tokens | total tokens | optimizer steps | wall s (mean per seed) |
|---|---|---|---|---|---|
| A1 | 1798 | 263933 | 1111975 | 338.0 | 4639.2667 |
| B1_size_matched | 288 | 24414 | 270271 | 54.0 | 761.5 |
| B1_full | 2554 | 217446 | 2399185 | 479.0 | 7435.8667 |
| B2 | 1799 | 265271 | 1120961 | 338.0 | 5007.8333 |

B2 additionally needed 9,395 recorded teacher requests and one scoring pass of the untrained student over the candidate pool.

## 11. Why 299 tool trajectories

Proven from the counts: One question had no candidate that could be scored, and it sat in A1's training split. Selection skips a candidate only if it exceeds the 3,072-token window or its score is not finite. A1's own length filter had dropped two tool trajectories from the same split. In total 9 of 2,753 pooled candidates were not scorable.

Most likely (inference): All of that question's candidates, A1's included, were longer than the window. Neither arm would then have trained on it, and a second question whose A1 trajectory was too long gained a usable one, which matches B2's one extra trained example (1,799 vs 1,798).

Not recoverable here: The question id and the recorded reason (they need work/selection/selection.jsonl and nll_scores.jsonl from the Kaggle output).

## 12. Audit of these files

19 of 19 checks pass (`b2_audit.json`).

- PASS: A1 and B2 each completed seeds 42, 123, 456 on 883 questions
- PASS: identical question ids: each arm scored 883 and each paired table (an id intersection) also has 883
- PASS: dev883: means, sample stds, integer counts, failure categories sum to 883 and agree with accuracy
- PASS: dev883: every paired 2x2 table sums to 883, reproduces both arms' per-seed rates and the exact sign tests
- PASS: dev883: whole-family Holm p-values and evidence labels recomputed
- PASS: dev200: means, sample stds, integer counts, failure categories sum to 200 and agree with accuracy
- PASS: dev200: every paired 2x2 table sums to 200, reproduces both arms' per-seed rates and the exact sign tests
- PASS: dev200: whole-family Holm p-values and evidence labels recomputed
- PASS: dev200: A0, A1 and B1 values are identical to results/A1/final_results.json
- PASS: re-evaluated A1 adapters reproduce the original dev200 outcome on 200/200 questions for every seed
- PASS: b2_results.csv equals the dev883 block of b2_results.json
- PASS: selection and candidate summaries embedded in b2_results.json equal the standalone files
- PASS: 2,700 new attempts finished; verified new + 300 reused = pooled candidates
- PASS: every rejected attempt has a recorded reason
- PASS: teacher cache: no corruption; endpoint and provider counts sum to all entries
- PASS: all pooled candidates passed independent re-verification (as recorded on Kaggle)
- PASS: selection: 299 selected + 1 dropped = 300; replaced + kept = 299
- PASS: tokenization preflight covers A1's examples minus the dropped question
- PASS: training-example counts are consistent with the dropped question

Not verifiable from the downloaded files:

- bootstrap intervals (need per-question scores; only bounded for plausibility)
- adapter hashes, training logs and validation losses
- the generated text behind any score
- the exact notebook version that ran the training and evaluation phases

## 13. Sealed test

The sealed test split was NOT opened: no B2 code path reads it.
