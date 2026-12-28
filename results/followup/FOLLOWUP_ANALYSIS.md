# Follow-up analysis: human-data gate and language core

> **Update after the reliability run, 28 December 2026:** confidence, typos and quantization have been measured (`reliability/RELIABILITY_ANALYSIS.md`). A1's and B2's per-question correctness is now available, and every planned accuracy interval was recomputed exactly. The findings below are unchanged.

> **Update, 28 December 2026:** the ablations X1-X5 have run, and the traces and probe replies are now available. See `ablations/ABLATION_ANALYSIS.md`. Two statements below need correcting. (1) The SQuAD drop is mostly longer answers; a loss of reading comprehension is not shown. (2) Stopping the loops alone would gain about 0.2 points, but answering those questions another way could gain up to about 2.5. The text below describes the results as of 27 December.

Run on Kaggle on 26-27 December 2026. Numbers come from `followup_results.json` and are checked in `followup_audit.json` (15 of 15 checks pass). All results are on FinQA **development** questions with the 1.5B student.

"Supported" uses the project rule: three seeds, every per-seed Holm-corrected sign test below 0.05, and a 95% bootstrap interval that excludes zero. The comparisons and correction families for FinQA were fixed in the code before the run. The probe statistics were **not** planned and are marked exploratory.

## Answers

1. **A1 beats human programs at equal question count, but not the full human set.** A1 is 9.5 points above B1 size-matched (supported) and 2.6 points above B1 full (not supported). Gate M9 needs both, so it is **not passed**.
2. **The language core has no detectable effect on FinQA accuracy.** Training with no language examples (L0) scores the same as A1: 42.1% each.
3. **The language core does protect instruction following.** Without it, IFEval drops below the untrained model (33.7% vs 39.9%). With 250 examples it is 44.7%, and 1,000 adds nothing visible.
4. **No size tested protects reading comprehension.** Every trained arm scores below the untrained model on SQuAD.
5. **Unanswered questions are not hidden correct answers.** Only about 1% of them had already computed the right result. Removing the language core does not remove the problem.

## 1. Distillation against human supervision (883 questions)

![All arms](figures/all_arms_dev883.png)

| Comparison | Accuracy difference (95% CI) | Holm p, seeds 42 / 123 / 456 | Evidence |
|---|---|---|---|
| A1 − B1 size-matched | +9.5 (+6.8 to +12.2) | <0.001 / <0.001 / <0.001 | **supported** |
| A1 − B1 full | +2.6 (−0.3 to +5.6) | 0.81 / 0.37 / 1.00 | not supported |
| B2 − B1 size-matched | +10.3 (+7.5 to +13.1) | <0.001 / <0.001 / <0.001 | **supported** |
| B2 − B1 full | +3.5 (+0.4 to +6.5) | 1.00 / 0.09 / 0.56 | not supported |

Verified-trajectory rates give the same four labels.

- **This changes one earlier conclusion.** On 200 questions neither B1 comparison was supported. With 883 questions the size-matched one is. Those 200 questions are part of the 883, so this is a larger sample, not an independent replication.
- **"Size-matched" means the same number of tool questions, not the same amount of data.** B1 size-matched trained on 288 examples. A1 trained on 1,798: tool trajectories plus domain reasoning and language data. The gain belongs to the whole A1 recipe, not to teacher trajectories alone.
- **A1 vs B1 full is inconclusive, not equal.** A1 was ahead in all three seeds, but this design needs a true difference of about 4.2 points to detect it 80% of the time.

## 2. Amount of language core and FinQA (RQ3)

| Arm | Language examples | Total examples | Strict accuracy | Verified trajectory | Answered |
|---|---|---|---|---|---|
| L0 | 0 | 662 | 42.1 ± 0.4 | 41.1 ± 0.2 | 82.4 ± 4.0 |
| L1 | 250 | 912 | 41.3 ± 1.2 | 40.1 ± 1.3 | 83.4 ± 2.8 |
| L2 | 1,000 | 1,662 | 42.7 ± 1.3 | 41.5 ± 1.3 | 84.2 ± 2.4 |
| A1 | 1,136 | 1,798 | 42.1 ± 0.8 | 40.8 ± 0.8 | 83.3 ± 4.2 |

| Comparison | Accuracy difference (95% CI) | Evidence |
|---|---|---|
| L1 − L0 | −0.8 (−2.2 to +0.6) | not supported |
| L2 − L0 | +0.6 (−0.8 to +1.9) | not supported |
| A1 − L0 | 0.0 (−1.4 to +1.4) | not supported |

For these three seeds, effects larger than about 2 points are unlikely. Smaller ones remain possible. Allowing for seed variation, the intervals are wider (up to about ±4.5 points).

## 3. Language probes

![Language core](figures/language_core.png)

| Arm | IFEval prompts followed | IFEval instructions | SQuAD exact match | SQuAD F1 |
|---|---|---|---|---|
| Untrained (one run) | 39.9 | 50.5 | 69.0 | 80.2 |
| L0 | 33.7 ± 1.0 | 44.6 ± 1.1 | 42.3 ± 8.9 | 64.8 ± 6.1 |
| L1 | 44.7 ± 1.6 | 55.2 ± 1.8 | 58.1 ± 1.6 | 75.2 ± 1.1 |
| L2 | 45.0 ± 1.1 | 54.8 ± 0.9 | 47.0 ± 2.5 | 67.4 ± 1.6 |
| A1 | 45.5 ± 0.6 | 55.4 ± 0.9 | 46.4 ± 5.4 | 66.9 ± 3.7 |
| B1 full | 38.4 ± 1.1 | 48.3 ± 0.8 | 62.4 ± 1.2 | 75.7 ± 0.9 |

**Exploratory statistics.** `probe_contrasts_exploratory.csv` holds 33 contrasts chosen after seeing the results. They use the three seed scores only, with one Holm correction across all 33.

- **IFEval, any language core vs none:** +11.0 to +11.8 points. All three contrasts survive the correction (p = 0.006 to 0.039). This is the only probe finding that does.
- **IFEval, L0 vs untrained:** −6.2 points (−8.8 to −3.7), corrected p = 0.20. Suggestive only.
- **SQuAD:** no contrast survives. L1 is about 11 points above L2 and A1 on exact match, so more language data did not mean better reading scores. We have no tested explanation for that.

**How to read the probes**

- The language mix contains `smol-constraints`, whose tasks resemble IFEval. Training text was checked for overlap with the IFEval prompts, but part of the gain may still be practice on the same format.
- SQuAD exact match fell much more than F1. Longer answers than the reference would produce that pattern, so the drop may be partly format, not lost comprehension. Checking this needs the saved answers from Kaggle.
- IFEval replies were cut at 512 tokens. Do not compare them with published scores.

**Is there a minimum language core?** `HANDOFF.md` §11.3 defines it as the smallest size that keeps 95% of the best FinQA scores **and** 95% of the untrained model's probe scores (5% is the example tolerance given there).

| Requirement | Sizes that meet it |
|---|---|
| FinQA accuracy and verified trajectories | 0, 250, 1,000 |
| IFEval | 250, 1,000 |
| SQuAD (exact match and F1) | none |

**No tested size meets the full definition.** 250 is enough for instruction following alone; it narrowly misses on SQuAD F1 (75.2 against a threshold of 76.2).

## 4. Why questions go unanswered

![Outcomes](figures/outcomes.png)

| Arm | Unanswered | Already had the right result | Accuracy if those had answered |
|---|---|---|---|
| A1 | 16.7% | 1.3% of them | 42.3 (from 42.1) |
| B2 | 14.4% | 1.4% | 43.1 (from 42.9) |
| L0 | 17.6% | 1.1% | 42.3 (from 42.1) |
| B1 full | 0.0% | 0.0% | 39.5 |

- **The model is stuck in a loop.** In A1, 67% of unanswered questions end by repeating the same call and 21% by returning to an earlier one.
- **A fix that only makes it stop would gain about 0.2 points.** The earlier guess that these questions hide A1's real accuracy is not supported.
- **The language core is not the cause.** L0 loops as often as A1. The remaining suspects are the teacher trajectories and the domain layer, which ablations X1 and X2 would separate.
- **The human-trained arms fail differently.** They search once and answer, right or wrong. Retrieval failures are 376 of 883 for B1 full and 143 for A1. Even if all 135 unanswered A1 questions were also retrieval failures, A1 would have fewer.

## 5. Hypotheses after this run

| Item | Status |
|---|---|
| RQ1: the recipe makes a small specialist | **Partly supported.** Beats the untrained model and human data on equal question count; not shown to beat all human data |
| RQ2: verified tool use is learnable at 1.5B | **Supported on FinQA dev:** 40.8% verified trajectories vs 0.1% (zero-shot) and 3.5% (few-shot) on 883 questions |
| RQ3: minimum language core | **Partly answered.** Not needed for FinQA accuracy up to 1,000 examples; 250 is enough for IFEval; none was enough for SQuAD |
| RQ4: payoff | **Open.** No calibration, robustness, quantization or speed results |
| H1: keeps ~X% of the teacher | **Untested.** The teacher has not been scored |
| H2: every layer earns its place | **Not supported for the language layer on FinQA** (no detectable loss without it); it does matter for IFEval. Domain and tool layers untested |
| H3: a compact core is enough, and staging beats domain data alone | **First half mixed** (yes for IFEval, no for SQuAD); **second half untested** (X5) |

## 6. Limitations

1. Development data only, one student size, one domain. The dev questions have now informed many decisions.
2. Three seeds. The bootstrap intervals treat them as fixed.
3. **Size and training length are confounded.** Language data was added on top, so L0 trained for 125 steps and L2 for 312. The planned token-matched variant was not run.
4. The sweep stops at 1,000 examples. It cannot show what 5,000 or 20,000 would do.
5. Per-question scores, probe answers, training logs and the executed notebook were not downloaded. Bootstrap intervals and probe scores could not be recomputed here.
6. Several correction families were tested. Correction is within each family, not across them.
7. The sealed test questions were read once by the pipeline to keep overlapping text out of training. They were not evaluated.

## 7. What did not run

`FOLLOWUP_REPORT.md` says "Every requested job is finished". That covers only the groups selected on Kaggle.

| Experiment | Status |
|---|---|
| L3 (5,000 examples) | **Failed to build its data.** The scan found 968 of the 970 new `smol-constraints` examples it needed. Scanning further (`oversample_scan` in `configs/followup.yaml`) should fix this; it has not been changed |
| C1-C3 (type of language data) | Not in the job list. They need the same new data as L3 |
| X1-X5 (ablations), 3B student, confidence, typos, quantization | Not started |
| L4, A6 | Optional; not started |

The two training runs L0 seeds 42 and 123 were interrupted and resumed from checkpoints.

## Files

- **From Kaggle, unedited:** `followup_results.json`, `diagnosis_a1_b2.json`, `status.json`, `environment.json`, `FOLLOWUP_REPORT.md`, `effects.png`, `language_sweep.png`.
- **From Kaggle, account name removed:** `run_log_redacted.txt`.
- **Built by** `python3 scripts/build_followup_report.py --figures`**:** `followup_audit.json`, the four CSV files and `figures/`.
