# B2 analysis: what the results establish

> **Update, 27 December 2026:** B1 has since been scored on all 883 questions. There B2 beats B1 size-matched (+10.3 points, supported) but not B1 full (+3.5, not supported). The unanswered questions have been diagnosed too. See `../followup/FOLLOWUP_ANALYSIS.md`. Ablation X3 has now separated selection (−0.3 points) from weighting (+1.2 points); neither is supported (`../followup/ablations/ABLATION_ANALYSIS.md`). The text below describes the results as of 26 December.

Numbers come from `b2_results.json` and are checked in `b2_audit.json`. "Supported" uses the rule fixed before the run: at least 100 questions, three seeds per trained arm, every per-seed Holm-corrected sign test below 0.05, and a bootstrap interval that excludes zero.

## Answer

**B2 did not show an improvement over A1.** On all 883 dev questions B2 scored 42.9% and A1 42.1%: a difference of +0.8 points, with a 95% interval from -0.7 to +2.3. B2 was ahead in two seeds and behind in one. The result is inconclusive rather than negative: it rules out a large gain or loss, but not an effect of one or two points.

![Accuracy per seed](figures/a1_vs_b2_per_seed.png)

## Primary comparison: A1 vs B2, 883 questions, three seeds

| Metric | A1 | B2 | Difference (95% CI) | Evidence |
|---|---|---|---|---|
| Strict accuracy | 0.421 ± 0.008 | 0.429 ± 0.013 | +0.008 (-0.007, +0.023) | not supported |
| Fully verified trajectory | 0.408 ± 0.008 | 0.413 ± 0.008 | +0.004 (-0.010, +0.019) | not supported |

| Seed | A1 | B2 | Only A1 right | Only B2 right | Sign test p | Holm p |
|---|---|---|---|---|---|---|
| 42 | 0.4236 | 0.4145 | 53 | 45 | 0.480 | 1.000 |
| 123 | 0.4270 | 0.4371 | 55 | 64 | 0.463 | 1.000 |
| 456 | 0.4122 | 0.4360 | 49 | 70 | 0.066 | 0.398 |

Both arms were scored on the same 883 questions by the same code. The re-evaluated A1 adapters matched their original outcome on 200 of 200 shared questions for every seed.

## Secondary comparison: all arms, 200 questions

| Reference | Reference accuracy | B2 (0.402) minus reference (95% CI) | Evidence |
|---|---|---|---|
| A0 zero-shot | 0.030 | +0.372 (+0.305, +0.438) | **supported** |
| A0 few-shot | 0.110 | +0.292 (+0.223, +0.362) | **supported** |
| B1 size-matched | 0.328 | +0.073 (+0.013, +0.133) | not supported |
| B1 full | 0.385 | +0.017 (-0.048, +0.082) | not supported |
| A1 | 0.388 | +0.013 (-0.015, +0.042) | not supported |

![Effect sizes](figures/b2_effects.png)

B1 size-matched is the closest call. Its interval excludes zero and each seed's uncorrected p is 0.036 to 0.044, but the corrected values are 0.57 to 0.65. It is a lead to test, not a finding. B1 size-matched also trained on far fewer examples (288 vs 1,799), so the contrast is not only about who wrote the trajectories.

The 200-question set is harder than the full set for A1 (0.388 vs 0.421). Do not compare a dev200 number with a dev883 number.

## Where the difference comes from (descriptive, not tested)

- **B2 answers slightly more often:** 85.6% vs 83.3%, about 17 fewer "no final answer" cases per seed.
- **It is not more accurate when it answers:** 50.1% vs 50.5% of answered questions.
- Retrieval failures (151 vs 143) and wrong operands (118 vs 110) rose by about as much as non-answers fell.
- The non-answer rate still varies widely by seed in both arms. It remains the largest known reliability problem of the A1 recipe.

![Failure categories](figures/failure_categories.png)

## Did the B2 ingredients do what they were meant to do?

- **Selection worked mechanically.** The chosen trajectory differs from A1's for 263 of 299 questions, and its mean score under the untrained student fell from 0.660 to 0.557. Trajectories the student finds more likely did not produce a detectable accuracy gain.
- **Weighting was only partly exercised.** The selected trajectories contain no reasoning tokens before tool calls, so the 1 : 1.5 : 2 scheme became 1.5 : 2.
- **Weighting had a side effect.** Other data keeps weight 1, so the tool layer's share of the loss rose from 15.8% to 24.6%. B2 therefore also tests "more emphasis on tool data".

## Limitations

1. **Power.** From the observed interval, this design would detect a true difference of about 2.2 points with 80% probability. SmartAD reports effects of about 1 to 2 points.
2. **Seeds.** The bootstrap interval treats the three seeds as fixed. A t interval over the three seed differences is much wider: -3.3 to +4.9 points.
3. **Joint test.** Selection and weighting were changed together; neither can be credited or blamed (ablation X3 is still to do).
4. **Not a replication of SmartAD.** Different teacher, student, task and protocol; an empty reason segment; mixed teacher providers; candidate 0 sampled at another temperature.
5. **Favourable questions.** The 300 training questions are those the teacher had already solved once.
6. **Development data only.** The dev set has now informed several decisions. The sealed test is still needed for an unbiased number.
7. **Missing artifacts.** Bootstrap intervals could not be recomputed. See `docs/B2_EXECUTION_NOTES.md`.

Limitations 1 and 2 use calculations made after seeing the results; they are not part of the planned tests.

## Consequence for the project

- The gate "A1 beats B1 in-domain beyond seed noise" (M9) remains **not passed**, and B2 does not pass it either.
- B2 stands as the completed SmartAD-style baseline. The evidence gives no reason to replace A1's simpler recipe with it.
- The most useful next step is diagnosing the roughly 15% of questions that get no final answer, using the evaluation traces on Kaggle.
