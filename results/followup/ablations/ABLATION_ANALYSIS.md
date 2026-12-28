# Ablation analysis: what each part of the recipe contributes

> **Update after the reliability run, 28 December 2026:** confidence, typos and quantization have been measured (`../reliability/RELIABILITY_ANALYSIS.md`). A1's and B2's per-question correctness is now available, and every planned accuracy interval was recomputed exactly. The findings below are unchanged.

Run on Kaggle on 27-28 December 2026. Numbers come from `../ablations_results/` and are checked in `ablation_audit.json` (23 of 23 checks pass). All results are on the 883 FinQA **development** questions with the 1.5B student and seeds 42, 123 and 456.

"Supported" uses the project rule: three seeds, every per-seed Holm-corrected sign test below 0.05, and a 95% bootstrap interval that excludes zero. The comparisons in sections 1 to 3 were fixed in the code before the run. Everything marked **exploratory** was chosen after seeing the results.

## Answers

1. **The tool-trajectory layer is the only part with a supported effect.** Without it, accuracy falls from 42.1% to 0.7%.
2. **No effect was detected for the domain layer, verification, staged training, or trajectory selection.** Effects of about 1 to 3 points remain possible.
3. **The weighted loss is a lead, not a finding.** It adds about 1.2 points with or without selection, but fails the evidence rule.
4. **The loops need neither the domain layer nor the language layer.** The teacher's tool trajectories are the main remaining suspect. No run isolates them.
5. **Unanswered questions are mostly hard questions.** B1 full answers almost all of them and gets only 15% right.

## 1. One change to A1 at a time

![Arms](figures/ablation_arms.png)

| Arm | Change to A1 | Examples / steps | Strict accuracy | Verified trajectory | Answered |
|---|---|---|---|---|---|
| A1 | none | 1,798 / 338 | 42.1 ± 0.8 | 40.8 ± 0.8 | 83.3 ± 4.2 |
| X1 | no domain layer | 1,424 / 267 | 41.3 ± 1.0 | 40.4 ± 1.0 | 84.2 ± 0.9 |
| X2 | no tool layer | 1,510 / 284 | 0.7 ± 0.5 | 0.0 ± 0.0 | 99.7 ± 0.3 |
| X4 | teacher trajectories not verified | 1,783 / 335 | 40.5 ± 1.4 | 38.7 ± 0.9 | 77.3 ± 7.6 |
| X5 | staged: X2 first, then the tool layer | 1,510 + 288 / 284 + 54 | 40.7 ± 1.0 | 39.5 ± 1.0 | 82.3 ± 3.3 |

| Comparison | Accuracy difference (95% CI) | Verified trajectory (95% CI) | Evidence, both metrics |
|---|---|---|---|
| X1 − A1 | −0.8 (−2.1 to +0.7) | −0.5 (−1.8 to +0.9) | not supported |
| X2 − A1 | **−41.4 (−44.3 to −38.4)** | **−40.8 (−43.8 to −37.9)** | **supported** |
| X4 − A1 | −1.6 (−3.3 to +0.1) | −2.1 (−3.7 to −0.5) | not supported |
| X5 − A1 | −1.4 (−3.0 to +0.1) | −1.4 (−2.8 to +0.1) | not supported |

- **Tool layer (X2).** The model stops using tools: 13.5% of questions get any tool call, against 99.1% for the untrained model. It answers from memory without reading the report. It even scores below the untrained model (−3.7 points, −5.1 to −2.4; meets the rule, but exploratory). Training on data without tool calls suppressed a habit the base model already had.
- **Domain layer (X1).** All three seeds are slightly below A1, but the difference is small. A loss larger than about 2 points is unlikely for these seeds.
- **Verification (X4).** The direction favours verification on both metrics, but one seed goes the other way on accuracy and the rule is not met. This test is weaker than its name suggests: 208 of the 300 "unverified" trajectories would have passed, and 49 teacher episodes without a final answer were left out. It also uses partly different questions and 277 tool examples instead of 290.
- **Staged training (X5).** No sign that it helps; all three seeds are below A1. The total number of steps is the same (338), but the learning-rate schedule restarts for the second stage.

## 2. Selection and weighting separately (X3)

![Effects](figures/ablation_effects.png)

| | Uniform loss | Weighted loss |
|---|---|---|
| **A1's trajectories** | A1: 42.1 ± 0.8 | X3 weighting only: 43.3 ± 0.9 |
| **Selected trajectories** | X3 selection only: 41.8 ± 1.2 | B2: 42.9 ± 1.3 |

| Comparison | What it adds | Accuracy difference (95% CI) | Evidence |
|---|---|---|---|
| X3 selection only − A1 | selection | −0.3 (−1.9 to +1.3) | not supported |
| B2 − X3 weighting only | selection | −0.3 (−1.8 to +1.2) | not supported |
| X3 weighting only − A1 | weighting | +1.2 (+0.1 to +2.3) | not supported |
| B2 − X3 selection only | weighting | +1.1 (+0.1 to +2.1) | not supported |

- **Selection:** no gain in either setting. It costs nine extra teacher attempts per question, so there is no reason to keep it in this recipe.
- **Weighting:** both intervals exclude zero, and no seed is worse. But only one of six per-seed tests passes the correction. Averaged over both settings, the effect is +1.2 points with a seed-level interval of −1.5 to +3.8 (exploratory). More seeds would be needed.
- **No sign of an interaction:** 0.0 points (−3.3 to +3.3, exploratory).
- Weighting also raises the tool layer's share of the loss from 15.8% to 24.6% in B2. A gain could come from "more emphasis on tool data", not from the segment weights themselves.
- X3 weighting only has the highest mean of all arms. Choosing it for that reason would be selection on development data.

## 3. Compared with B2

B2 is A1 plus selection plus weighting, so its small lead over A1 (+0.8, not supported) is what the weighting alone would give. The other ablations change A1, not B2, and were not planned or tested against B2.

## 4. Where the loops and unanswered questions come from

![Loops](figures/loops.png)

| Arm | Layers | Unanswered | Questions with a repeated identical call |
|---|---|---|---|
| A1 | language, domain, teacher tools | 16.7% | not available |
| L0 | domain, teacher tools | 17.6% | 15.4% |
| X1 | language, teacher tools | 15.8% | 13.4% |
| X2 | language, domain | 0.3% | 2.2% |
| X4 | as A1, unverified | 22.7% | 17.1% |
| B1 full | human tools only | 0.0% | 0.0% |

**What the runs show (descriptive)**

- **Neither the domain nor the language layer is needed for looping.** Removing either one leaves the rate about where it was.
- **The remaining common factor is the teacher's tool layer.** This is an inference by elimination. X2 does not loop, but it hardly uses tools at all. B1 uses tools without looping, but its human programs always follow one pattern: one search, one calculation, answer. A run on teacher tool trajectories alone would settle it.
- **A repeated call is close to a dead end.** In the ablations with a tool layer, 93-97% of questions with a repeated identical call never get an answer. Decoding is deterministic and the tool returns the same text, so nothing pushes the model onto a new path.
- **Failed retrieval goes with it.** When the searches did not find all the needed numbers, 32-47% of questions stay unanswered; when they did, 6-13%. This is an association: hard questions may cause both.
- **Unverified trajectories may make it worse.** X4 answers 6.0 points fewer questions than A1 (−7.6 to −4.3), but only one of three seeds is significant, so this is not supported (exploratory).
- **Seeds matter as much as arms.** A1 leaves 121 to 190 questions unanswered depending on the seed. No arm's answered rate differs from A1's under the evidence rule (exploratory).

**What a fix could gain**

- Making the model stop, with no other change: about 0.2 points, because only about 1% of unanswered questions had already reached the right result.
- Sending those questions to B1 full instead: at most about 2.5 points. B1 full gets 15% of them right, against 39% overall. This is a calculation from existing outputs, not a measured system.

So the loops are a real reliability problem, and fixing them could add a little accuracy, but they do not hide a much stronger model.

## 5. Correction to the earlier reading-comprehension finding (exploratory)

The saved SQuAD replies are now available. The earlier report said every trained arm loses reading comprehension. The replies do not support that:

| Arm | Exact match | Reply contains a reference answer | Mean words per reply |
|---|---|---|---|
| Untrained | 69.0 | 81.4 | 3.9 |
| L0 | 42.3 | 84.9 | 8.0 |
| L1 | 58.1 | 84.1 | 5.6 |
| L2 | 47.0 | 82.2 | 6.9 |
| A1 | 46.4 | 82.0 | 7.1 |
| B1 full | 62.4 | 82.8 | 5.8 |

Trained arms give the right answer about as often, but in longer sentences, which exact match and F1 punish. Longer replies also have more chances to contain the answer, so this does not prove that comprehension is intact. The safe statement is: **answers got longer; a loss of comprehension is not shown.**

## 6. Evidence levels

| Level | Findings |
|---|---|
| **Supported** (planned test, rule met) | The tool layer is necessary: X2 − A1 = −41.4 points. From earlier runs: A1 and B2 beat B1 size-matched |
| **Exploratory** | X2 falls below the untrained model; weighting adds about 1.2 points; the source of the loops; X4 answers less often; SQuAD drop is mostly answer length; the language core protects IFEval |
| **No detectable effect** (inconclusive, not proof of zero) | Domain layer, verification, selection, staging, language core on FinQA; B2 vs A1; A1 vs B1 full |
| **Unfinished** | L3, C1-C3, 3B student, teacher score, confidence, typos, quantization, sealed test |

## 7. Hypotheses after this run

| Item | Status |
|---|---|
| RQ1: the recipe makes a small specialist | Partly supported, unchanged. The gain comes from the tool trajectories; the other parts are not shown to add accuracy |
| RQ2: verified tool use is learnable at 1.5B | **Supported on FinQA dev**, and X2 shows the tool layer is what teaches it. That *verification* is needed is not shown |
| H2: every layer earns its place | **Not supported as stated.** True for the tool layer only |
| H3: a compact core is enough, and staging beats domain data alone | **Staging half not supported.** X5 is not better than mixed training (A1), nor than domain and tool data without a language core (L0: −1.4, −2.8 to −0.1, exploratory, rule not met) |

## 8. What was checked

- **Coverage:** 18 ablation runs, each on the same 883 questions in the same order.
- **Configuration:** all runs share A1's recipe and tool protocol. The recorded hashes show that each evaluation used the adapter its run produced, under A1's evaluation settings.
- **Scores:** answers and correctness were re-derived from the traces, and 23,585 calculator calls were executed again with the same results.
- **Statistics:** paired tables, sign tests, corrections and labels were recomputed.

**Not checkable here:** the bootstrap intervals of comparisons with A1 or B2, because their per-question scores were not downloaded. These intervals were checked for plausibility. The same code reproduced four other intervals exactly.

## 9. Limitations

1. Development data only, one student size, one domain, three seeds. The bootstrap treats the seeds as fixed.
2. Power: these comparisons can detect about 1.5 to 2.4 points 80% of the time. Smaller effects would be missed.
3. X1 and X2 have fewer examples and steps than A1, so layer and training length are mixed.
4. The two planned families are corrected separately, and so are the ten exploratory comparisons.
5. In the Kaggle report, "second arm better" next to "A1 − B1" means that A1, the arm named first there, is better. The label refers to the internal order (reference, treatment).

## Files

- `../ablations_results/`: Kaggle output, unedited. Traces, scores, probe replies and logs stay on the author's machine because they contain dataset text; the raw run log also shows an account name (`run_log_redacted.txt` is the clean copy).
- `per_question_outcomes.csv`: one number per question and run. Add up 1 = answered, 2 = correct, 4 = verified, 8 = repeated a call, 16 = reached the right result.
- `raw_audit.json`, `ablation_audit.json`, the three other CSV files and `figures/`: built by `scripts/build_ablation_report.py`.
