# Follow-up experiments (no teacher API): results

Generated 2026-12-28T10:08:50Z from measured files only. FinQA **development** questions; the sealed test was not evaluated.
"Supported" = three seeds, every per-seed test below 0.05 after correction within the family, and a 95% interval that excludes zero.
There are several families and many arms, so treat a single supported result as a lead to confirm, not as proof.

## Not finished

Every requested job is finished.

## Questions without an answer

| arm | seeds | unanswered % | of these, had the correct result % | accuracy % | accuracy % if those were answered | unanswered in every seed | main patterns |
|---|---|---|---|---|---|---|---|
| A1 | 3 | 16.7 ± 4.2 | 1.3 ± 0.4 | 42.1 ± 0.8 | 42.3 ± 0.8 | 77 | repeats the same call 67%; returns to an earlier call 21%; searches only 8% |
| B2 | 3 | 14.4 ± 2.4 | 1.4 ± 0.6 | 42.9 ± 1.3 | 43.1 ± 1.2 | 70 | repeats the same call 52%; searches only 28%; returns to an earlier call 16% |
| B1_full | 3 | 0.0 ± 0.1 | 0.0 | 39.5 ± 0.6 | 39.5 ± 0.6 | 0 | malformed tool call 100% |
| B1_size_matched | 3 | 0.6 ± 0.4 | 0.0 ± 0.0 | 32.6 ± 0.4 | 32.6 ± 0.4 | 0 | malformed tool call 62%; repeats the same call 38% |
| X1_no_domain | 3 | 15.8 ± 0.9 | 0.9 ± 1.6 | 41.3 ± 1.0 | 41.5 ± 1.0 | 87 | repeats the same call 59%; returns to an earlier call 21%; searches only 16% |
| X2_no_tools | 3 | 0.3 ± 0.3 | 0.0 ± 0.0 | 0.7 ± 0.5 | 0.7 ± 0.5 | 0 | repeats the same call 62%; malformed tool call 25%; returns to an earlier call 12% |
| X3_selection_only | 3 | 13.9 ± 1.7 | 1.3 ± 1.1 | 41.8 ± 1.2 | 42.0 ± 1.4 | 71 | repeats the same call 55%; searches only 26%; returns to an earlier call 14% |
| X3_weighting_only | 3 | 16.1 ± 3.4 | 1.8 ± 0.4 | 43.3 ± 0.9 | 43.6 ± 1.0 | 77 | repeats the same call 63%; returns to an earlier call 22%; searches only 11% |
| X4_unverified | 3 | 22.7 ± 7.6 | 1.0 ± 0.7 | 40.5 ± 1.4 | 40.8 ± 1.2 | 106 | repeats the same call 58%; searches only 22%; returns to an earlier call 15% |
| X5_staged | 3 | 17.7 ± 3.3 | 1.0 ± 0.2 | 40.7 ± 1.0 | 40.8 ± 1.0 | 92 | repeats the same call 69%; searches only 14%; returns to an earlier call 13% |
| L0 | 3 | 17.6 ± 4.0 | 1.1 ± 0.9 | 42.1 ± 0.4 | 42.3 ± 0.4 | 86 | repeats the same call 61%; returns to an earlier call 21%; searches only 14% |
| L1 | 3 | 16.6 ± 2.8 | 0.9 ± 0.4 | 41.3 ± 1.2 | 41.4 ± 1.2 | 84 | repeats the same call 64%; returns to an earlier call 20%; searches only 13% |
| L2 | 3 | 15.8 ± 2.4 | 0.7 ± 0.1 | 42.7 ± 1.3 | 42.8 ± 1.3 | 81 | repeats the same call 70%; returns to an earlier call 15%; searches only 11% |

"Accuracy if those were answered" uses the gold answer, so it is an upper bound for a stopping fix, not a result.

## All arms, 1.5B student, 883 questions (%, mean ± sample std over seeds)

| arm | what it is | seeds | strict accuracy | verified trajectory | answered |
|---|---|---|---|---|---|
| A0_zeroshot | untrained base model, zero-shot, same tool protocol | 1 | 4.4 | 0.1 | 99.7 |
| A0_fewshot | untrained base model with 2 tool-executed demonstrations in the prompt | 1 | 12.6 | 3.5 | 99.7 |
| B1_size_matched | LoRA on human gold-program trajectories, same number of questions as A1's tool layer | 3 | 32.6 ± 0.4 | 31.9 ± 0.4 | 99.4 ± 0.4 |
| B1_full | LoRA on all verified human gold-program trajectories | 3 | 39.5 ± 0.6 | 38.9 ± 0.5 | 100.0 ± 0.1 |
| X1_no_domain | A1 without the domain-reasoning layer | 3 | 41.3 ± 1.0 | 40.4 ± 1.0 | 84.2 ± 0.9 |
| X2_no_tools | A1 without the tool-trajectory layer | 3 | 0.7 ± 0.5 | 0.0 ± 0.0 | 99.7 ± 0.3 |
| X3_selection_only | B2's selected trajectories, A1's uniform loss (B2 without weighting) | 3 | 41.8 ± 1.2 | 40.0 ± 0.5 | 86.1 ± 1.7 |
| X3_weighting_only | A1's trajectories, B2's weighted loss (B2 without selection) | 3 | 43.3 ± 0.9 | 42.1 ± 0.8 | 83.9 ± 3.4 |
| X4_unverified | A1 with unfiltered teacher trajectories (same number, verifier ignored) | 3 | 40.5 ± 1.4 | 38.7 ± 0.9 | 77.3 ± 7.6 |
| X5_staged | staged: language + domain first (= X2), then the tool layer | 3 | 40.7 ± 1.0 | 39.5 ± 1.0 | 82.3 ± 3.3 |
| L0 | A1 with 0 language-core training examples | 3 | 42.1 ± 0.4 | 41.1 ± 0.2 | 82.4 ± 4.0 |
| L1 | A1 with 250 language-core training examples | 3 | 41.3 ± 1.2 | 40.1 ± 1.3 | 83.4 ± 2.8 |
| L2 | A1 with 1,000 language-core training examples | 3 | 42.7 ± 1.3 | 41.5 ± 1.3 | 84.2 ± 2.4 |
| A1_Q8_0 | A1 adapter merged and quantized to Q8_0 | 3 | 39.4 ± 0.6 | 37.9 ± 0.7 | 82.5 ± 2.8 |
| A1_Q4_K_M | A1 adapter merged and quantized to Q4_K_M | 3 | 38.2 ± 1.9 | 36.6 ± 2.1 | 91.1 ± 0.7 |
| A1 | LoRA on language core + teacher-generated verified tool trajectories (+ audited domain layer if any) | 3 | 42.1 ± 0.8 | 40.8 ± 0.8 | 83.3 ± 4.2 |
| B2 | A1 + SmartAD-style student-aware trajectory selection (min untrained-student NLL of K) + segment-weighted loss (1:1.5:2) | 3 | 42.9 ± 1.3 | 41.3 ± 0.8 | 85.6 ± 2.4 |

## Does distillation beat human supervision? (all 883 questions)

| comparison | metric | difference (points) | 95% CI | corrected p per seed | evidence |
|---|---|---|---|---|---|
| A1 − B1_size_matched | accuracy | +9.5 | +6.8 to +12.2 | 0, 0, 0 | supported (second arm better) |
| A1 − B1_full | accuracy | +2.6 | -0.3 to +5.6 | 0.368, 0.807, 1 | not supported |
| B2 − B1_size_matched | accuracy | +10.3 | +7.5 to +13.1 | 0, 0, 0 | supported (second arm better) |
| B2 − B1_full | accuracy | +3.5 | +0.4 to +6.5 | 0.0898, 1, 0.561 | not supported |
| A1 − B1_size_matched | verified trajectory | +8.9 | +6.2 to +11.6 | 0, 0, 0 | supported (second arm better) |
| A1 − B1_full | verified trajectory | +1.9 | -1.1 to +4.8 | 0.807, 1, 1 | not supported |
| B2 − B1_size_matched | verified trajectory | +9.4 | +6.6 to +12.1 | 0, 0, 0 | supported (second arm better) |
| B2 − B1_full | verified trajectory | +2.3 | -0.7 to +5.3 | 0.807, 1, 1 | not supported |

**Gate not passed.**

## X3: what selection and weighting do separately

| comparison | metric | difference (points) | 95% CI | corrected p per seed | evidence |
|---|---|---|---|---|---|
| X3_selection_only − A1 | accuracy | -0.3 | -1.9 to +1.3 | 1, 1, 1 | not supported |
| X3_weighting_only − A1 | accuracy | +1.2 | +0.1 to +2.3 | 1, 1, 1 | not supported |
| B2 − X3_weighting_only | accuracy | -0.3 | -1.8 to +1.2 | 1, 1, 1 | not supported |
| B2 − X3_selection_only | accuracy | +1.1 | +0.1 to +2.1 | 0.0256, 1, 1 | not supported |
| X3_selection_only − A1 | verified trajectory | -0.8 | -2.4 to +0.7 | 1, 1, 1 | not supported |
| X3_weighting_only − A1 | verified trajectory | +1.2 | +0.2 to +2.2 | 1, 1, 0.846 | not supported |
| B2 − X3_weighting_only | verified trajectory | -0.8 | -2.2 to +0.7 | 1, 1, 1 | not supported |
| B2 − X3_selection_only | verified trajectory | +1.2 | +0.3 to +2.2 | 0.209, 1, 1 | not supported |

## X1, X2, X4, X5: one change to A1 each

| comparison | metric | difference (points) | 95% CI | corrected p per seed | evidence |
|---|---|---|---|---|---|
| X1_no_domain − A1 | accuracy | -0.8 | -2.1 to +0.7 | 1, 1, 1 | not supported |
| X2_no_tools − A1 | accuracy | -41.4 | -44.3 to -38.4 | 0, 0, 0 | supported (first arm better) |
| X4_unverified − A1 | accuracy | -1.6 | -3.3 to +0.1 | 1, 0.309, 1 | not supported |
| X5_staged − A1 | accuracy | -1.4 | -3.0 to +0.1 | 0.214, 1, 1 | not supported |
| X1_no_domain − A1 | verified trajectory | -0.5 | -1.8 to +0.9 | 1, 1, 1 | not supported |
| X2_no_tools − A1 | verified trajectory | -40.8 | -43.8 to -37.9 | 0, 0, 0 | supported (first arm better) |
| X4_unverified − A1 | verified trajectory | -2.1 | -3.7 to -0.5 | 0.201, 0.479, 1 | not supported |
| X5_staged − A1 | verified trajectory | -1.4 | -2.8 to +0.1 | 0.137, 1, 1 | not supported |

## RQ3: amount of language core, compared with none

| comparison | metric | difference (points) | 95% CI | corrected p per seed | evidence |
|---|---|---|---|---|---|
| L1 − L0 | accuracy | -0.8 | -2.2 to +0.6 | 1, 1, 1 | not supported |
| L2 − L0 | accuracy | +0.6 | -0.8 to +1.9 | 1, 1, 1 | not supported |
| A1 − L0 | accuracy | -0.0 | -1.4 to +1.4 | 1, 1, 1 | not supported |
| L1 − L0 | verified trajectory | -1.0 | -2.4 to +0.3 | 1, 1, 1 | not supported |
| L2 − L0 | verified trajectory | +0.4 | -0.9 to +1.7 | 1, 1, 1 | not supported |
| A1 − L0 | verified trajectory | -0.3 | -1.6 to +1.1 | 1, 1, 1 | not supported |

Not run yet: L3 vs L0; L4 vs L0.

## Q1, Q2: quantized A1 against A1

| comparison | metric | difference (points) | 95% CI | corrected p per seed | evidence |
|---|---|---|---|---|---|
| A1_Q8_0 − A1 | accuracy | -2.7 | -4.4 to -1.1 | 0.125, 0.0945, 0.125 | not supported |
| A1_Q4_K_M − A1 | accuracy | -3.9 | -5.7 to -2.1 | 0.125, 0.000704, 0.0248 | not supported |
| A1_Q8_0 − A1 | verified trajectory | -2.9 | -4.5 to -1.4 | 0.0443, 0.125, 0.0443 | not supported |
| A1_Q4_K_M − A1 | verified trajectory | -4.3 | -6.0 to -2.5 | 0.125, 0.000168, 0.00464 | not supported |

## Language probes (%)

| arm | runs | IFEval prompts fully followed | IFEval instructions | SQuAD exact match | SQuAD F1 |
|---|---|---|---|---|---|
| A0_zeroshot | 1 | 39.9 | 50.5 | 69.0 | 80.2 |
| A1 | 3 | 45.5 ± 0.6 | 55.4 ± 0.9 | 46.4 ± 5.4 | 66.9 ± 3.7 |
| B1_full | 3 | 38.4 ± 1.1 | 48.3 ± 0.8 | 62.4 ± 1.2 | 75.7 ± 0.9 |
| L0 | 3 | 33.7 ± 1.0 | 44.6 ± 1.1 | 42.3 ± 8.9 | 64.8 ± 6.1 |
| L1 | 3 | 44.7 ± 1.6 | 55.2 ± 1.8 | 58.1 ± 1.6 | 75.2 ± 1.1 |
| L2 | 3 | 45.0 ± 1.1 | 54.8 ± 0.9 | 47.0 ± 2.5 | 67.4 ± 1.6 |

IFEval answers are cut at 512 tokens: compare the arms with each other, not with published scores.

## Typos in the question (200 questions, strict accuracy %)

| arm | clean | with typos | drop |
|---|---|---|---|
| A0_fewshot | 11.0 | 10.5 | 0.5 |
| A1 | 38.8 ± 0.3 | 38.5 ± 0.5 | 0.3 ± 0.3 |
| B1_size_matched | 32.8 ± 0.6 | 28.2 ± 2.0 | 4.7 ± 1.6 |
| B1_full | 38.5 ± 1.0 | 33.7 ± 1.2 | 4.8 ± 0.6 |
| B2 | 40.2 ± 0.3 | 36.8 ± 1.9 | 3.3 ± 1.6 |

## Confidence

| arm | calibration error (ECE) | Brier score | accuracy % on the most confident 20% | 50% | 100% |
|---|---|---|---|---|---|
| A1 | 0.422 | 0.419 | 68.4 ± 2.3 | 60.0 ± 2.7 | 42.1 ± 0.8 |
| B1_full | 0.585 | 0.580 | 48.4 ± 1.2 | 40.9 ± 1.8 | 39.5 ± 0.6 |
| B1_size_matched | 0.643 | 0.632 | 37.7 ± 1.8 | 33.3 ± 1.6 | 32.6 ± 0.4 |
| B2 | 0.437 | 0.432 | 65.2 ± 1.7 | 60.3 ± 1.2 | 42.9 ± 1.3 |

Confidence is exp(mean token log-probability) of the final message. ECE and Brier cover answered questions; unanswered questions count as wrong and least confident in the last three columns.

## Quantized files

| run | size (GB) | size vs 16-bit | tokens/s per slot, Kaggle GPU |
|---|---|---|---|
| A1_Q4_K_M/seed_123 | 0.99 | 32% | 15.99 |
| A1_Q4_K_M/seed_42 | 0.99 | 32% | 15.96 |
| A1_Q4_K_M/seed_456 | 0.99 | 32% | 16.01 |
| A1_Q8_0/seed_123 | 1.65 | 53% | 14.31 |
| A1_Q8_0/seed_42 | 1.65 | 53% | 15.25 |
| A1_Q8_0/seed_456 | 1.65 | 53% | 14.92 |

Laptop speed and memory still have to be measured on the laptop with the files in `gguf/`.
