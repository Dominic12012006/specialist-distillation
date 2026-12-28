# Paper readiness (28 December 2026)

**Verdict: enough experiments for a focused paper draft, not enough to submit.** The ablations close the main gap in the experiment matrix. Two measurements are still missing for any version: the sealed test and the teacher's own score. The broader paper planned in `HANDOFF.md` §7-9 (two domains, deployment) is far from ready.

**Updated the same day** after the confidence, typo and quantization run. The verdict is unchanged: the run adds a useful section, but not the sealed test, the teacher's score or a second student size.

This is an assessment by the project's assistant, not a reviewer's opinion. No new literature search was done for it.

## The paper the evidence supports

**Question:** when a 1.5B model learns tool use from a large teacher, which parts of the recipe matter?

**Claims the development results can carry today**

| Claim | Evidence |
|---|---|
| 300 verified teacher trajectories, with language and domain data, take the student from 4.4% (12.6% few-shot) to 42.1% | supported on dev200; same direction on dev883 |
| That recipe beats human programs on the same number of questions (+9.5 points) | supported; A1 also has extra language and domain data |
| The tool trajectories carry the gain: without them, accuracy is 0.7% | supported |
| Domain data, language core, verification, staging, and trajectory selection show no detectable accuracy effect | negative results; effects of 1-3 points not excluded |
| The recipe causes a new failure, repeated calls, that human programs do not | descriptive |
| A1's confidence ranks its answers (AUROC 0.66 against 0.53 for human programs), but is badly overconfident | exploratory; large and the same in every seed |
| A1 writes its own search queries, human-program arms copy the question; typos hurt A1 less | query behaviour measured; accuracy difference exploratory |

**Claims to avoid**

- "A1 beats human supervision" without naming the size-matched set. Against the full set it is +2.6 points (−0.3 to +5.6), not supported.
- "Verification is unnecessary." The test is weak: 208 of 300 trajectories were valid anyway.
- "Weighting improves accuracy", or presenting the best development arm as the method.
- "Quantization costs 3 to 4 points." Quantized models also ran in different software, and the rule is not met.
- "A1 is calibrated" or "robust to typos". Say that no loss was detected on 200 questions.
- Any claim about held-out accuracy, the teacher's level, deployment, or other domains.

The original headline (how much language data a specialist needs) is weaker: FinQA accuracy is flat, the sweep stops at 1,000 examples, and the SQuAD drop is mostly longer answers.

## Essential before submission

| # | Work | Why | Needs |
|---|---|---|---|
| E1 | Freeze the arms and the analysis, then score the **sealed test once** (at least A0, A1, both B1; ideally B2 and X2) | Every number so far is on questions that guided decisions | GPU; your decision |
| E2 | **T0:** score the teacher on the same questions | Without it, there is no upper bound and H1 cannot be answered | teacher API |
| E3 | Download A1's and B2's traces for dev883 | **Partly done:** all accuracy intervals are now recomputed exactly. The traces are still needed for the verified-trajectory intervals and A1's loops | copy from Kaggle |
| E4 | Literature search, positioning, and the manuscript | The last search was not exhaustive | writing |

## Strongly recommended

| # | Work | Why |
|---|---|---|
| S1 | **3B student:** A0, A1, both B1 | One student size is the most likely objection, and gate M9 was planned for 3B. **Essential** if the paper claims more than "for this 1.5B model" |
| S2 | A run on **teacher tool trajectories only** | Settles the source of the loops, and separates trajectories from extra data in A1 vs B1 size-matched. Not in the notebook yet |
| S3 | More seeds for A1 and X3 weighting only | The only way to turn the +1.2-point lead into a result |

S1 and the other planned runs should be finished **before** E1, because the test can be opened only once.

## Optional or future work

- L3, L4, C1-C3 and a token-matched sweep: only if the language core is the headline.
- A 16-bit llama.cpp control (three evaluations, no training) and laptop speed: needed before any quantization or deployment claim. Confidence and typos are done.
- Second domain: needed for the original ESWA plan and any claim of generality.
- Loop fixes, such as blocking repeated calls: a new method, so a new experiment.
- Logit-level arms A2-A5: on hold, because gate M9 has not passed.
- Licensing decisions: required before releasing adapters, not before writing.
