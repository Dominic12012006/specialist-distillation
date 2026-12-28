# Project Completion Status: where we are (28 December 2026)

This is the single up-to-date answer to "what is done, what is not, and what comes next". It supersedes the "NOT RUN" statements in `PROJECT_STATUS.md`, `A1_REMAINING_WORK.md` and `A1_COMPLETION_REPORT.md` (those were written before the full-scale Kaggle run).
Legend: ✅ done and evidenced · 🟡 partly done / needs a follow-up · ❌ not done · ⛔ blocked by a decision or a failed gate.
Evidence tags: **[V]** verified in this repository (tests or re-derivation) · **[R]** recorded by a Kaggle run, aggregate files only · **[A]** assumption.

---

## 1. Summary

- **Complete:** A0, A1, B1 and B2 on all 883 dev questions, the language-core sweep L0-L2 with IFEval and SQuAD probes, the ablations X1-X5, and confidence, typos and quantization of A1. 3 seeds for every trained arm.
- **A1 clearly beats the untrained model** (0.388 vs 0.030 zero-shot and 0.110 few-shot; supported).
- **A1 beats size-matched human supervision but not the full human set** (dev883: +0.095, supported; +0.026, CI -0.003 to +0.056, not supported). Gate M9 needs both, so it has **not passed**.
- **Only the tool layer has a supported effect in the ablations** (X2 without it: 0.007 vs 0.421). Domain layer, verification, staging, selection and weighting: not supported.
- **The language core has no detectable effect on FinQA accuracy** (0 examples: 0.421; A1: 0.421). It does protect IFEval, where 250 examples are enough; no tested size protects the SQuAD scores, but that drop is mostly longer answers (exploratory).
- **B2 does not beat A1** beyond noise: 0.429 vs 0.421, +0.008 (95% CI -0.007 to +0.023; not supported). It does not pass the M9 gate either.
- **Reliability of A1 (exploratory):** its confidence ranks answers (most confident half: 0.600 correct) but is badly overconfident; typos cost it 0.003, against 0.048 for B1 full.
- **Quantized A1 scores lower:** 8-bit -0.027, 4-bit -0.039; not supported, and the inference software also changed.
- **Not done:** the teacher's own score (T0), L3/L4 and C1-C3, the logit-level arms, the 3B student, laptop speed and memory, the second domain and the paper.
- **The sealed test set has not been evaluated.** The pipeline read its questions only to keep overlapping text out of training (logged).

| Experiment | State |
|---|---|
| A0 zero-shot, A0 few-shot, A1, B1 size-matched, B1 full | ✅ complete (dev200 and dev883) |
| B2 | ✅ complete (dev883; dev200 secondary) |
| Non-answer diagnosis | ✅ complete (dev883, all arms) |
| L0, L1, L2 with IFEval and SQuAD probes | ✅ complete (dev883) |
| X1-X5 (both X3 variants), 18 trained runs | ✅ complete (dev883) |
| L3 | ❌ attempted; its training data could not be built (968 of 970 examples found) |
| Confidence (A1, B2, B1), typos (dev200), Q1-Q2 accuracy | ✅ complete |
| 16-bit llama.cpp control, laptop speed and memory | ❌ needed to interpret Q1-Q2 |
| C1–C3, 3B student | **pending**: notebook ready, not started |
| T0, sealed test | **pending**: needed to close the current claims |
| L4, A6, D2 | **proposed**: not started |
| A2–A5 (logit-level) | **proposed, blocked** by gate M9 |

---

## 2. The original checkpoints (HANDOFF §15, milestones M0–M9)

| # | Milestone | Gate in the plan | Status | Evidence / what is missing |
|---|---|---|---|---|
| **M0** | Lock domain and setup | domain has executable tools and checkable answers | ✅ | FinQA chosen; `configs/m0.yaml`; GitHub, Hugging Face, teacher API and Kaggle all in use (`.env`, Kaggle secrets) |
| **M1** | Tools and data | tools deterministic; test set sealed | ✅ | `search_report`, `calculate`, verifier with exact parity to the official executor (6,251 / 6,251), official splits 6,251 / 883 / 1,147, sealed test never opened [V] |
| **M2** | Eval harness | runs end to end | ✅ | `a1/eval_harness.py` (corrected calculator metric, 11-category taxonomy, few-shot prefix, resumable chunks) [V]; ran on Kaggle for all arms |
| **M3** | A0 baseline | scored on dev **and test**; harness trusted | 🟡 | A0 zero-shot and few-shot scored on **dev** (200 questions) [R]. **Test not scored** (sealed, by design) |
| **M4** | Teacher data | cached trajectories; **teacher's own dev score sensible (T0 row)** | 🟡 | 500 questions attempted, **300 verified** (60%), 2,090 requests, provenance recorded for all [R]. **T0 (the teacher evaluated on dev) was never run** |
| **M5** | Verifier and filter | `a1_train.jsonl` + pass-rate report; enough verified examples | ✅ | independent re-execution verifier; 300 ≥ the 250 target; Fino1 audit repaired (1,563 accepted, 400 used) [V] |
| **M6** | Training dry run (0.5B, ~50 examples) | pipeline runs without manual fixes | 🟡 | never done as specified; superseded by the 1.5B smoke-scale pilot (24 dev questions, 1 epoch) which proved the pipeline [V] |
| **M7** | B1 baseline | scores recorded | ✅ (dev) | B1 size-matched and B1 full × 3 seeds scored on dev200 [R]. Test not scored |
| **M8** | A1 on 1.5B | beats A0 clearly; plausible against B1 | ✅ | A1 0.388 ± 0.003 vs A0 0.030 / 0.110, "supported" [R]; **on par with B1_full** (0.385) |
| **M9** | A1 on 3B with ≥3 seeds | **Go/No-Go: A1 beats B1 in-domain beyond seed noise** | ⛔ **gate NOT passed** | 3 seeds done, but on the **1.5B** student (3B never run). On dev883: A1 − B1_size_matched = +0.095 (CI +0.068 … +0.122, **supported**); A1 − B1_full = +0.026 (CI −0.003 … +0.056, not supported). On dev200 neither was supported |

**Reading the gate honestly:** the plan said "If M9 passes → logit-level arms (A2 onward). If not → fix data/recipe first." The gate was **not** met on the 1.5B student, so under the plan the next work is diagnosing and improving A1's recipe, **not** starting A2–A5.

---

## 3. Results to date

### Follow-up: all arms on dev883 and the language core [R, audited: `results/followup/followup_audit.json`]

| Arm | Accuracy, strict | Verified trajectory | Answered | IFEval prompts | SQuAD F1 |
|---|---|---|---|---|---|
| A0 zero-shot / few-shot | 0.044 / 0.126 | 0.001 / 0.035 | 0.997 / 0.997 | 0.399 / – | 0.802 / – |
| B1 size-matched | 0.326 ± 0.004 | 0.319 ± 0.004 | 0.994 ± 0.004 | – | – |
| B1 full | 0.395 ± 0.006 | 0.389 ± 0.005 | 1.000 ± 0.001 | 0.384 ± 0.011 | 0.757 ± 0.009 |
| L0 (no language core) | 0.421 ± 0.004 | 0.411 ± 0.002 | 0.824 ± 0.040 | 0.337 ± 0.010 | 0.648 ± 0.061 |
| L1 (250) | 0.413 ± 0.012 | 0.401 ± 0.013 | 0.834 ± 0.028 | 0.447 ± 0.016 | 0.752 ± 0.011 |
| L2 (1,000) | 0.427 ± 0.013 | 0.415 ± 0.013 | 0.842 ± 0.024 | 0.450 ± 0.011 | 0.674 ± 0.016 |
| A1 (1,136) | 0.421 ± 0.008 | 0.408 ± 0.008 | 0.833 ± 0.042 | 0.455 ± 0.006 | 0.669 ± 0.037 |

Interpretation and limits: `results/followup/FOLLOWUP_ANALYSIS.md`.

### Ablations (dev883) [R, audited from the traces: `results/followup/ablations/ablation_audit.json`]

| Arm | Accuracy, strict | Verified trajectory | Answered | Accuracy − A1 (95% CI) | Evidence |
|---|---|---|---|---|---|
| X1 no domain layer | 0.413 ± 0.010 | 0.404 ± 0.010 | 0.842 ± 0.009 | -0.008 (-0.021, +0.007) | not supported |
| X2 no tool layer | 0.007 ± 0.005 | 0.000 ± 0.000 | 0.997 ± 0.003 | -0.414 (-0.443, -0.384) | **supported** |
| X3 selection only | 0.418 ± 0.012 | 0.400 ± 0.005 | 0.861 ± 0.017 | -0.003 (-0.019, +0.013) | not supported |
| X3 weighting only | 0.433 ± 0.009 | 0.421 ± 0.008 | 0.839 ± 0.034 | +0.012 (+0.001, +0.023) | not supported |
| X4 unverified | 0.405 ± 0.014 | 0.387 ± 0.009 | 0.773 ± 0.076 | -0.016 (-0.033, +0.001) | not supported |
| X5 staged | 0.407 ± 0.010 | 0.395 ± 0.010 | 0.823 ± 0.033 | -0.014 (-0.030, +0.001) | not supported |

Interpretation: `results/followup/ablations/ABLATION_ANALYSIS.md`.

### Confidence, typos, quantization [R, audited from the traces: `results/followup/reliability/reliability_audit.json`]

| Arm | ECE | Accuracy, most confident 50% | Typos: clean → typo (dev200) |
|---|---|---|---|
| A1 | 0.422 | 0.600 ± 0.027 | 0.388 → 0.385 |
| B2 | 0.437 | 0.603 ± 0.012 | 0.402 → 0.368 |
| B1 full | 0.585 | 0.409 ± 0.018 | 0.385 → 0.337 |
| B1 size-matched | 0.643 | 0.333 ± 0.016 | 0.328 → 0.282 |

| A1 version | Size | Accuracy, strict | Accuracy − A1 (95% CI) | Evidence |
|---|---|---|---|---|
| 8-bit | 1.65 GB | 0.394 ± 0.006 | -0.027 (-0.044, -0.011) | not supported |
| 4-bit | 0.99 GB | 0.382 ± 0.019 | -0.039 (-0.057, -0.021) | not supported |

Interpretation: `results/followup/reliability/RELIABILITY_ANALYSIS.md`.

### B2 vs A1 (dev883, 3 seeds; mean ± sample std) [R, audited: `results/B2/b2_audit.json`]

| Metric | A1 | B2 | Difference (95% CI) | Evidence |
|---|---|---|---|---|
| Accuracy, strict | 0.421 ± 0.008 | 0.429 ± 0.013 | +0.008 (-0.007, +0.023) | not supported |
| Fully verified trajectory | 0.408 ± 0.008 | 0.413 ± 0.008 | +0.004 (-0.010, +0.019) | not supported |
| Answered within turn limit | 0.833 ± 0.042 | 0.856 ± 0.024 | not tested | – |

On dev200, B2 scores 0.402 ± 0.003: supported against both A0 arms, not supported against A1, B1 size-matched or B1 full. Interpretation: `results/B2/B2_ANALYSIS.md`.

### A1 matrix (dev200, 3 seeds; mean ± sample std) [R, internally audited]

| Metric | A0 zero-shot | A0 few-shot | **A1** | B1 size-matched | B1 full |
|---|---|---|---|---|---|
| Accuracy, strict | 0.030 | 0.110 | **0.388 ± 0.003** | 0.328 ± 0.006 | 0.385 ± 0.010 |
| Accuracy, label-clean questions | 0.034 | 0.124 | 0.424 ± 0.006 | 0.356 ± 0.000 | 0.422 ± 0.006 |
| Fully verified trajectory | 0.000 | 0.045 | 0.380 ± 0.005 | 0.320 ± 0.009 | 0.380 ± 0.010 |
| Used both tools | 0.070 | 0.200 | 0.827 ± 0.049 | 0.997 ± 0.003 | 1.000 |
| Answered within turn limit | 1.000 | 0.995 | **0.813 ± 0.056** | 0.993 | 1.000 |
| Training wall time per run | – | – | 4,639 s | 762 s | 7,436 s |
| Training examples | – | – | 1,798 | 288 | 2,554 |

Statistical conclusions (pre-specified comparisons): A0 → A1 **supported** for both accuracy and verified trajectories; B1_size_matched → A1 and B1_full → A1 **not supported**.
Total GPU training time was about **10.7 hours** (3 × (4,639 + 762 + 7,436) s), in line with the 10–11 h estimate.

---

## 4. Work completed (everything below is done)

### Data and verification
- ✅ FinQA prepared (official splits, hashes verified), label audit (≈7.6% of train answers conflict with their own programs; excluded), leakage audit; sealed test never read by any training or analysis code [V].
- ✅ Language core (SmolTalk, 4 subsets, decontaminated), 1,136 train examples.
- ✅ **Fino1 problem solved:** the 0 / 5,499 yield was a parser defect (`Question: …\nAnswer:` layout); repaired with no verification standard weakened; 400 audited examples used (375 in the training split; the other 25 presumably validation, inferred [A] because the validation counts are not in the local results) (`docs/A1_FINO1_DECISION.md`).
- ✅ Teacher trajectories: 300 verified of 500 attempted, independently re-executed; request-level provenance recorded (OpenRouter; 8 upstream providers).
- ✅ B1 datasets independently verified (2,699 and 109 pilot records, 0 failures; the final run used 2,554 and 288 training examples after splits and length drops).
- ✅ UltraData audited and rejected; datasets, licences and provenance documented (`docs/A1_DATASET_AUDIT.md`).

### Engineering
- ✅ `a1/` pipeline (19 modules plus `__init__`), `configs/a1_final.yaml`, final notebook `notebooks/A1_FINAL_COMPLETE.ipynb` (executed on Kaggle), frozen pilot notebook.
- ✅ Corrected calculator metric and failure taxonomy; pilot traces re-scored offline (`runs/a1_corrected/`).
- ✅ Multi-seed isolation, resume logic, session-budget planner, statistics (exact sign tests, Holm, paired bootstrap, conservative evidence labels), automatic report.
- ✅ Sealed-test protection (single logged reader, freeze + typed confirmation, one-time opening).
- ✅ **253 tests pass**, pyflakes clean, a CPU dry run of the whole orchestration, a scan of 405 files confirming no credentials leaked.
- ✅ Repository reorganized (`runs/`), pilot outputs preserved byte-for-byte (17 key hashes verified).

### Experiments
- ✅ Pilot (smoke scale) A0 vs A1: done and audited.
- ✅ **Full A1 matrix on dev200: done** (5 arms, 9 trained runs).
- ✅ **Follow-up, first part, done**: B1 and A0 on dev883, L0-L2 (9 trained runs), 16 language-probe runs, non-answer diagnosis; audited, with analysis and figures in `results/followup/`.
- ✅ **Ablations X1-X5 done** (18 trained runs), audited from the traces, with analysis and figures in `results/followup/ablations/`.
- ✅ **Confidence, typos and quantization done** (12 confidence runs, 13 typo runs, 6 quantized runs), audited from the traces, in `results/followup/reliability/`.
- ✅ **B2 done** (3 trained runs; A1 and B2 evaluated on dev883), audited, with report and figures in `results/B2/`.

---

## 5. Open issues found in the A1 results (fix before final analysis)

B2 issues are in `docs/B2_EXECUTION_NOTES.md`. Issue 1 also affects B2: about 117 of 883 questions per seed end with no final answer (A1: 135).

| # | Issue | Severity | Action |
|---|---|---|---|
| 1 | **A1 often fails to produce an answer:** answered rate 0.813 (seed 123: 0.75); ≈ 36 of 200 questions end with no final answer, versus ≈ 0 for B1. Among answered questions A1 scores ≈ 0.48 (derived), above B1_full's 0.385 | Medium (was High) | **Diagnosed 27 Dec 2026.** 67% end by repeating the same call. Only 1.3% had the right result, so making the model stop would add about 0.2 points: it does **not** hide A1's real accuracy. L0 loops as much, so the language core is not the cause. **Update 28 Dec:** X1 loops as much, so the domain layer is not needed either; the teacher's tool trajectories remain the main suspect. B1 full gets 15% of these questions right, so a fallback could add at most about 2.5 points |
| 2 | **Holm correction is described as "across the whole family" (24 tests) but is implemented per metric (12 tests)** in `a1/experiments.py` / `a1/stats.py` and in the report text. No label changes either way | Medium (a documentation / code mismatch) | Fix the wording or the code (needs your approval to change the harness; offline re-score only) |
| 3 | Per-run artifacts are not local: scores, traces, `train_result`, training logs, `acceptance_checks.json`, `runs_manifest.json`, `run_log.txt`. The results cannot be cross-checked against logs here | Medium | **Partly closed 28 Dec 2026:** scores, traces, logs and probe replies of the follow-up and ablation runs are now local and audited. A1's and B2's per-question correctness is local too, and all 17 planned accuracy comparisons were recomputed exactly. Still missing: their dev883 traces (`b2_smartad/runs/{A1,B2}`) and A1's training logs |
| 4 | Report cosmetics: p-values print as `0.0`; two evidence reasons run together without a separator | Low | Cosmetic generator fix |
| 5 | Teacher requests were served by 8 different upstream providers via OpenRouter | Low | Mention as a limitation |

---

## 6. Work remaining

### 6a. Immediate (finish A1 properly)
| # | Task | Needs you? | Rough size |
|---|---|---|---|
| R1 | Bring the per-run Kaggle artifacts of A1 and B2 locally (follow-up and ablations: ✅ done) and re-audit them (issue 3; B2 list in `docs/B2_EXECUTION_NOTES.md` §4) | copy the files | ≈ 1 h |
| R2 | Diagnose A1's non-answering (issue 1) | – | ✅ done. X1 and X2 have run. Whether to change the recipe is still **your decision** |
| R3 | Fix the Holm description / code and report cosmetics (issues 2, 4); re-score offline | approval | ≈ 1 h |
| R4 | **T0:** evaluate the teacher on the same 200 dev questions (needed for the "teacher's own score" gate and for H1) | API spend | ≈ 200 questions × ~4 requests ≈ 800 requests, small cost (estimate) |
| R5 | dev883 | – | ✅ done for every arm |
| R6 | Update the status docs and commit | – | ✅ done, 27 Dec 2026 |
| R7 | Make L3's data buildable: scan more of the stream (`oversample_scan`), regenerate the notebook. C1-C3 need the same data | approval | small code change |

### 6b. Closing the A1 claim
| # | Task | Notes |
|---|---|---|
| C1 | Choose the final arm/seed selection, freeze, and open the **sealed test once** | only after R2/R3 are settled; this is the first and only test-set number |
| C2 | Decide the M9 outcome: accept "A1 is not shown to beat B1_full" as the finding, or improve the recipe and re-run | the plan says fix data/recipe first when the gate fails |
| C3 | Licensing decisions before sharing any adapter (Llama-3.1 outputs in SmolTalk, GPT-4o text in Fino1, teacher-provider terms) | unresolved, blocks release only |

### 6c. The rest of the project plan (`HANDOFF.md` §11)
| Group | Items | Status |
|---|---|---|
| Teacher baseline | **T0** | ❌ (see R4) |
| SmartAD-style baseline | **B2** | ✅ done (no supported gain over A1; X3 separates its two parts) |
| Logit-level arms | A2, A3, A6 (compute-matched control), A4, A5 | ⛔ blocked by the gate until A1 beats both B1 arms (A6 is not logit-level and is optional in the follow-up notebook); also needs a tokenizer-compatibility check with the teacher |
| Full framework | row **F** (full framework) not yet added to the tracker; ablations X1–X5 | 🟡 X1-X5 done (as changes to A1); F not defined |
| Language-core experiment (the headline RQ3) | sweep L0–L4, composition C1–C3, language probes (IFEval, SQuAD, paraphrase/typo) | 🟡 L0-L2 with IFEval and SQuAD done; typos done for A1, B2 and B1 but not for L0-L2; L3, L4, C1-C3 and paraphrases not |
| Deployment | quantization Q1/Q2 (GGUF), latency and memory on the laptop CPU, calibration (ECE, Brier), risk–coverage, robustness to perturbed inputs | 🟡 accuracy, calibration, risk-coverage and typos done; 16-bit llama.cpp control and laptop measurements not |
| Transfer domain | D2 (e.g. AI coding) | ❌ |
| Student size | 3B student (the plan's main student; all results so far are 1.5B) | ❌ |
| Paper | ESWA manuscript: abstract slots, results sections, related-work updates, novelty search, framework name, guide/registration placeholders | ❌ (drafts exist in HANDOFF only; result slots can now be partly filled from §3) |

### 6d. Research questions and hypotheses: current standing
| Item | Standing |
|---|---|
| RQ2 (tool use learnable by a small model) | **Supported on FinQA dev:** verified trajectories 0.001 (zero-shot) and 0.035 (few-shot) → 0.408 on 883 questions |
| RQ1 (recipe turns a generalist into a specialist) | Partly: beats the untrained model and size-matched human data; not shown to beat the full human set |
| RQ3 (how much language core is needed) | **Partly answered.** No effect on FinQA accuracy from 0 to 1,000 examples; 250 are enough for IFEval (exploratory); none was enough for SQuAD, so no tested size meets the full definition. The SQuAD drop is mostly longer answers, so this part of the definition may measure format. The earlier lead that the language core causes looping is **ruled out as the main cause**: L0 loops as much |
| RQ4 (payoff vs generalist, small fine-tuned model, efficiency, calibration, robustness) | Partly: accuracy vs A0 and B1 done. A1 ranks its answers better than B1 and loses less to typos (exploratory). Quantized accuracy measured but not isolated; laptop efficiency and a comparison with a small generalist's calibration missing |
| H1 (≥ X% of teacher performance) | Cannot be evaluated: T0 missing |
| H2 (each layer earns its place) | Language layer: **not supported on FinQA** (no detectable loss without it), though it matters for IFEval. **Tool layer: supported** (X2, -41.4 points). Domain layer: no detectable loss (X1). **As stated, H2 is not supported** |
| H3 (staged beats fine-tuning alone) | Compact core: mixed (enough for IFEval, not for SQuAD). Staging: **not supported** (X5 vs A1: -1.4 points, CI -3.0 to +0.1) |

---

## 7. Suggested order from here
1. **R1** download the dev883 traces of A1 and B2 (accuracy per question is already here).
2. **R4** evaluate T0 (API), needed for H1 and as the upper bound.
3. **3B student** (the plan's main student, and where gate M9 was meant to be decided); ideally also a run on teacher tool trajectories alone.
4. **C1** choose and freeze the final arms and analysis, and open the sealed test once.
5. Write the focused paper; **C3** the licensing decision before releasing adapters.
6. Optional: L3 and C1-C3 (after **R7**), the 16-bit llama.cpp control and laptop measurements, second domain. Logit-level arms only if the gate passes.

### What the paper still needs

`docs/PAPER_READINESS.md` separates what a focused paper needs from optional work. The table below is for the full original plan.

| Section | Missing evidence |
|---|---|
| Main result | sealed-test numbers; the 3B student |
| Teacher retention (H1) | T0 |
| Ablations (H2, H3) | done on dev; a run on teacher tool trajectories alone would settle the source of the loops |
| Language core (RQ3) | L3, C1-C3; a token-matched variant; typo robustness of L0-L2 |
| Deployment (RQ4) | 16-bit llama.cpp control, laptop speed and memory |
| Generality | second domain |
| Release | licensing decisions |

---

## 8. Quick reference
| Need | Where |
|---|---|
| A1/B1 results | `results/A1/` |
| B2 results, analysis, figures | `results/B2/` (start with `B2_ANALYSIS.md`) |
| Follow-up results, analysis, figures | `results/followup/` (start with `FOLLOWUP_ANALYSIS.md`) |
| Ablation results, analysis, figures | `results/followup/ablations/` (start with `ABLATION_ANALYSIS.md`) |
| Confidence, typos, quantization | `results/followup/reliability/` (start with `RELIABILITY_ANALYSIS.md`) |
| What the paper needs | `docs/PAPER_READINESS.md` |
| B2 run history and corrections | `docs/B2_EXECUTION_NOTES.md` |
| Final notebook (executed) | `notebooks/A1_FINAL_COMPLETE.ipynb` |
| How the pipeline works / runs | `docs/A1_NOTEBOOK_GUIDE.md`, `docs/A1_EVALUATION_FRAMEWORK.md` |
| Fino1 decision | `docs/A1_FINO1_DECISION.md` |
| Pilot audit | `A1_COMPLETION_REPORT.md`, `runs/a1_pilot/`, `runs/a1_corrected/` |
| Original plan, milestones, arms | `HANDOFF.md` (§11 arms, §15 milestones) |
| Tests | `python3 -m pytest -q` |
