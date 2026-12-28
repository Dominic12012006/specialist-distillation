# Confidence, typos and quantization

Run on Kaggle on 28 December 2026. Numbers come from `../quant,robust,conf/` and are checked in `reliability_audit.json` (19 of 19 checks pass). FinQA **development** questions, 1.5B student, seeds 42, 123 and 456.

"Supported" uses the project rule: three seeds, every per-seed Holm-corrected sign test below 0.05, and a 95% bootstrap interval that excludes zero. Only the four comparisons of quantized A1 with A1 were planned. Every other test here was chosen after seeing the results and is **exploratory**.

## Answers

1. **Confidence is useful for ranking A1's answers, not as a probability.** On its most confident half of the questions A1 is 60.0% right, against 42.1% overall. But it reports about 93% confidence on answers that are right 51% of the time.
2. **The human-data arms (B1) have almost no such signal.** On the same half, B1 full is 40.9% right, against 39.5% overall.
3. **Typos barely change A1 (−0.3 points) and cost both B1 arms about 5 points.** B1 copies the question, typos included, into its search; A1 writes its own query. The accuracy differences do not meet the evidence rule.
4. **Quantized A1 scores 2.7 points (8-bit) and 3.9 points (4-bit) lower.** Neither meets the rule, and the inference software changed at the same time, so the loss cannot be blamed on quantization alone.
5. **Gate M9 is still not passed.** Nothing here changes an earlier conclusion.

## 1. Confidence

Confidence is exp(mean token log-probability) of the final message only. It does not cover the search or the calculation.

![Accuracy by coverage](figures/risk_coverage.png)

| Arm | ECE | Brier | AUROC, answered questions | Accuracy on top 20% | top 50% | all |
|---|---|---|---|---|---|---|
| A1 | 0.422 | 0.419 | 0.66 | 68.4 ± 2.3 | 60.0 ± 2.7 | 42.1 ± 0.8 |
| B2 | 0.437 | 0.432 | 0.67 | 65.2 ± 1.7 | 60.3 ± 1.2 | 42.9 ± 1.3 |
| B1 full | 0.585 | 0.580 | 0.53 | 48.4 ± 1.2 | 40.9 ± 1.8 | 39.5 ± 0.6 |
| B1 size-matched | 0.643 | 0.632 | 0.53 | 37.7 ± 1.8 | 33.3 ± 1.6 | 32.6 ± 0.4 |

Unanswered questions count as wrong and least confident in the accuracy columns. ECE and Brier use answered questions only. An AUROC of 0.5 means no signal.

- **A1 − B1 full, exploratory:** +20.0 points on the top 20% (+11.3 to +28.1) and +19.1 on the top 50% (+14.2 to +24.1). These are question-bootstrap intervals; the per-seed test in the project rule does not apply to them.
- **Not only a matter of skipped questions.** A1's AUROC counts answered questions only, and it is still above B1's in every seed.
- **Every arm is badly overconfident.** The raw number must not be shown to a user as a probability. Recalibration was not tried.
- **Possible confound:** the arms word their final messages differently, and that affects a token-based score.

## 2. Typos

Two neighbouring letters were swapped in about 20% of the longer words. This changed 167 of 200 questions. The reports were not changed.

![Typos](figures/typos.png)

| Arm | Clean | With typos | Change (95% CI) | Evidence |
|---|---|---|---|---|
| A0 few-shot (one run) | 11.0 | 10.5 | −0.5 | not tested |
| A1 | 38.8 | 38.5 | −0.3 (−3.2 to +2.3) | not supported |
| B2 | 40.2 | 36.8 | −3.3 (−6.0 to −0.8) | not supported |
| B1 full | 38.5 | 33.7 | −4.8 (−8.5 to −1.5) | not supported |
| B1 size-matched | 32.8 | 28.2 | −4.7 (−8.2 to −1.3) | not supported |

- **A1 loses less than B1 full** by 4.5 points (+0.2 to +8.8) and less than B1 size-matched by 4.3 (0.0 to +8.7). Both intervals only just reach zero or stop short of it.
- **A likely reason.** B1's first search is the question itself in at least 98% of cases, because its training data was built that way. A1 never does this. With typos, the share of needed numbers found falls from 66.1% to 61.8% for B1, and from 79.7% to 78.9% for A1.
- **B2 also loses 3.3 points**, although it writes its own queries too, so this reason is not the whole story. A1 and B2 are not reliably different (3.0, −0.2 to +6.2).
- With 200 questions, only large effects could be confirmed.

## 3. Quantization

Each A1 adapter was merged into the model, converted, and run in llama.cpp with the same questions, prompt, tools and greedy decoding.

![Quantization](figures/quantization.png)

| Version | Size | Accuracy | Difference from A1 (95% CI) | Corrected p, seeds 42 / 123 / 456 | Evidence | Answered |
|---|---|---|---|---|---|---|
| A1, 16-bit | 3.09 GB | 42.1 ± 0.8 | – | – | – | 83.3 ± 4.2 |
| 8-bit (Q8_0) | 1.65 GB | 39.4 ± 0.6 | −2.7 (−4.4 to −1.1) | 0.094 / 0.125 / 0.125 | not supported | 82.5 ± 2.8 |
| 4-bit (Q4_K_M) | 0.99 GB | 38.2 ± 1.9 | −3.9 (−5.7 to −2.1) | 0.0007 / 0.125 / 0.025 | not supported | 91.1 ± 0.7 |

The Kaggle report computes these p-values over both metrics. For verified trajectories the differences are −2.9 (−4.5 to −1.4) and −4.3 (−6.0 to −2.5), also not supported.

- **A loss is likely.** Both intervals exclude zero and all seeds point the same way. "Not supported" does not mean "no loss".
- **The cause is open.** A1 ran in Transformers, the quantized files in llama.cpp, and no 16-bit file was run in llama.cpp. The two effects cannot be separated. That 8-bit already loses 2.7 points, and 4-bit only 1.2 more (−2.6 to +0.3), makes a software effect worth testing.
- **4-bit answers more questions but gets fewer right.** It answers 7.7 points more (+6.1 to +9.4; exploratory, rule met) and repeats calls less often. This agrees with the earlier finding that A1's unanswered questions are mostly hard ones.
- **Speed is not a laptop result.** About 15-16 tokens/s per request was measured on a Kaggle GPU with 8 requests in parallel.

## 4. A gap in the earlier audits is closed

The confidence files contain A1's and B2's correctness for each of the 883 questions. All 17 planned accuracy comparisons were therefore recomputed, including the gate, X1-X5 and B2: **every bootstrap interval and sign test is identical to the Kaggle value.** Verified-trajectory intervals that involve A1 or B2 still cannot be recomputed.

## 5. What was checked

- The 373 earlier run files in this download are byte-identical to the previous ones.
- For the 19 new evaluation runs, answers and correctness were re-derived from the traces and every calculator call was repeated with the same result.
- The typo questions were regenerated from the clean ones. Calibration metrics were recomputed from the per-question confidence.
- All 35 jobs finished, no log has an error, and llama.cpp truncated nothing. The sealed test was not evaluated.

**Not checkable here:** the confidence values themselves, and that the quantized and typo runs used the original A1 and B2 adapters (their hashes are on Kaggle).

## 6. Limitations and what is left

1. Development data, one student size, one domain, three seeds; typos on 200 questions only.
2. One kind of typo. Paraphrases and informal wording were not tested.
3. **To finish quantization:** run the 16-bit GGUF file in llama.cpp (three evaluations, no training), and measure speed and memory on the laptop.
4. **To finish confidence:** fit a calibration on training-split questions, then test it on development questions.

## Files

`reliability_audit.json` (checks and exploratory statistics), `raw_audit.json`, `per_question.csv` (ids, flags and confidence; no dataset text), `reliability_summary.csv`, `reliability_comparisons.csv`, `run_log_redacted.txt`, `figures/`. Rebuild with `python3 scripts/build_reliability_report.py [--raw] [--figures]`. In the flag columns: 1 answered, 2 correct, 4 verified, 8 repeated a call, 16 reached the right result.
