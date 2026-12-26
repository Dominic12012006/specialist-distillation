# Project Completion Status: where we are (26 December 2026)

This is the single up-to-date answer to "what is done, what is not, and what comes next". It supersedes the "NOT RUN" statements in `PROJECT_STATUS.md`, `A1_REMAINING_WORK.md` and `A1_COMPLETION_REPORT.md` (those were written before the full-scale Kaggle run).
Legend: ✅ done and evidenced · 🟡 partly done / needs a follow-up · ❌ not done · ⛔ blocked by a decision or a failed gate.
Evidence tags: **[V]** verified in this repository (tests or re-derivation) · **[R]** recorded by a Kaggle run, aggregate files only · **[A]** assumption.

---

## 1. Summary

- **Complete:** A0, A1 and B1 on 200 dev questions, and B2 against A1 on all 883 dev questions, with 3 seeds for every trained arm.
- **A1 clearly beats the untrained model** (0.388 vs 0.030 zero-shot and 0.110 few-shot; supported).
- **A1 does not beat human supervision (B1)** beyond noise, so gate M9 has not passed.
- **B2 does not beat A1** beyond noise: 0.429 vs 0.421, +0.008 (95% CI -0.007 to +0.023; not supported). It does not pass the M9 gate either.
- **Not done:** the teacher's own score (T0), all ablations, the language-core sweep, the logit-level arms, the 3B student, deployment, the second domain and the paper.
- **The sealed test set has not been opened.**

| Experiment | State |
|---|---|
| A0 zero-shot, A0 few-shot, A1, B1 size-matched, B1 full | ✅ complete (dev200) |
| B2 | ✅ complete (dev883; dev200 secondary) |
| T0, non-answer diagnosis, sealed test | **pending**: needed to close the current claims |
| X1–X5, L0–L4, C1–C3, Q1–Q2, D2, 3B student | **proposed**: not started |
| A2–A6 (logit-level) | **proposed, blocked** by gate M9 |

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
| **M9** | A1 on 3B with ≥3 seeds | **Go/No-Go: A1 beats B1 in-domain beyond seed noise** | ⛔ **gate NOT passed** | 3 seeds done, but on the **1.5B** student (3B never run). A1 − B1_full = +0.003 (CI −0.06 … +0.065); A1 − B1_size_matched = +0.060 (CI +0.002 … +0.118, per-seed Holm p > 0.05, "not supported") |

**Reading the gate honestly:** the plan said "If M9 passes → logit-level arms (A2 onward). If not → fix data/recipe first." The gate was **not** met on the 1.5B student, so under the plan the next work is diagnosing and improving A1's recipe, **not** starting A2–A5.

---

## 3. Results to date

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
- ✅ **B2 done** (3 trained runs; A1 and B2 evaluated on dev883), audited, with report and figures in `results/B2/`.

---

## 5. Open issues found in the A1 results (fix before final analysis)

B2 issues are in `docs/B2_EXECUTION_NOTES.md`. Issue 1 also affects B2: about 117 of 883 questions per seed end with no final answer (A1: 135).

| # | Issue | Severity | Action |
|---|---|---|---|
| 1 | **A1 often fails to produce an answer:** answered rate 0.813 (seed 123: 0.75); ≈ 36 of 200 questions end with no final answer, versus ≈ 0 for B1. Among answered questions A1 scores ≈ 0.48 (derived), above B1_full's 0.385 | **High:** it likely hides A1's real accuracy and decides the M9 gate | Diagnose from the per-run traces (not available locally): probably repeated tool calls until the turn limit. Candidate fixes are recipe changes (needs your decision) |
| 2 | **Holm correction is described as "across the whole family" (24 tests) but is implemented per metric (12 tests)** in `a1/experiments.py` / `a1/stats.py` and in the report text. No label changes either way | Medium (a documentation / code mismatch) | Fix the wording or the code (needs your approval to change the harness; offline re-score only) |
| 3 | Per-run artifacts are not local: scores, traces, `train_result`, training logs, `acceptance_checks.json`, `runs_manifest.json`, `run_log.txt`. The results cannot be cross-checked against logs here | Medium | Copy `a1_final/runs/*` and `a1_final/work/{audit,teacher}` from Kaggle into `runs/` and re-audit |
| 4 | Report cosmetics: p-values print as `0.0`; two evidence reasons run together without a separator | Low | Cosmetic generator fix |
| 5 | Teacher requests were served by 8 different upstream providers via OpenRouter | Low | Mention as a limitation |

---

## 6. Work remaining

### 6a. Immediate (finish A1 properly)
| # | Task | Needs you? | Rough size |
|---|---|---|---|
| R1 | Bring the per-run Kaggle artifacts of A1 **and B2** locally and re-audit them (issue 3; B2 list in `docs/B2_EXECUTION_NOTES.md` §4) | copy the files | ≈ 1 h |
| R2 | Diagnose A1's non-answering (issue 1) from traces; decide whether to change the recipe and rerun | **decision** | diagnosis ≈ 1–2 h CPU; a rerun of A1 ≈ 4 GPU-h (3 seeds, estimate from measured 4,639 s/run) |
| R3 | Fix the Holm description / code and report cosmetics (issues 2, 4); re-score offline | approval | ≈ 1 h |
| R4 | **T0:** evaluate the teacher on the same 200 dev questions (needed for the "teacher's own score" gate and for H1) | API spend | ≈ 200 questions × ~4 requests ≈ 800 requests, small cost (estimate) |
| R5 | dev883 | – | ✅ done for A1 and B2; B1 and A0 are still dev200 only (optional) |
| R6 | Update the status docs and commit | – | ✅ done, 26 Dec 2026 |

### 6b. Closing the A1 claim
| # | Task | Notes |
|---|---|---|
| C1 | Choose the final arm/seed selection, freeze, and open the **sealed test once** | only after R2/R3 are settled; this is the first and only test-set number |
| C2 | Decide the M9 outcome: accept "A1 ≈ B1_full" as the finding, or improve the recipe and re-run | the plan says fix data/recipe first when the gate fails |
| C3 | Licensing decisions before sharing any adapter (Llama-3.1 outputs in SmolTalk, GPT-4o text in Fino1, teacher-provider terms) | unresolved, blocks release only |

### 6c. The rest of the project plan (not started, except B2, `HANDOFF.md` §11)
| Group | Items | Status |
|---|---|---|
| Teacher baseline | **T0** | ❌ (see R4) |
| SmartAD-style baseline | **B2** | ✅ done (no supported gain over A1) |
| Logit-level arms | A2, A3, A6 (compute-matched control), A4, A5 | ⛔ blocked by the gate until A1 ≥ B1; also needs a tokenizer-compatibility check with the teacher |
| Full framework | row **F** (full framework) not yet added to the tracker; ablations X1–X5 | ❌ |
| Language-core experiment (the headline RQ3) | sweep L0–L4, composition C1–C3, language probes (IFEval, SQuAD, paraphrase/typo) | ❌ |
| Deployment | quantization Q1/Q2 (GGUF), latency and memory on the laptop CPU, calibration (ECE, Brier), risk–coverage, robustness to perturbed inputs | ❌ |
| Transfer domain | D2 (e.g. AI coding) | ❌ |
| Student size | 3B student (the plan's main student; all results so far are 1.5B) | ❌ |
| Paper | ESWA manuscript: abstract slots, results sections, related-work updates, novelty search, framework name, guide/registration placeholders | ❌ (drafts exist in HANDOFF only; result slots can now be partly filled from §3) |

### 6d. Research questions and hypotheses: current standing
| Item | Standing |
|---|---|
| RQ2 (tool use learnable by a small model) | **Supported on FinQA dev:** verified tool use 0 → 0.38 at 1.5B, with real tools |
| RQ1 (recipe turns a generalist into a specialist) | Partly: works for the tool protocol; not shown to beat plain human supervision (B1) |
| RQ3 (how much language core is needed) | Not started; note A1 (with language core) looped more than B1 (without), which is a lead worth testing |
| RQ4 (payoff vs generalist, small fine-tuned model, efficiency, calibration, robustness) | Partly: accuracy vs A0 and B1 done; efficiency, calibration, robustness not |
| H1 (≥ X% of teacher performance) | Cannot be evaluated: T0 missing |
| H2 (each layer earns its place) | Cannot be evaluated: no ablations |
| H3 (staged beats fine-tuning alone) | Not tested (A1 here is single-stage mixed training) |

---

## 7. Suggested order from here
1. **R1** bring the Kaggle artifacts locally and re-audit (so every number can be checked against logs).
2. **R2** diagnose why A1 does not answer ≈ 19% of questions; this decides whether M9 can pass without more experiments.
3. **R3** fix the Holm wording/code and cosmetics, re-score offline.
4. **R4** evaluate T0 (cheap), then decide the recipe change and rerun A1 if warranted.
5. **C1** freeze and open the sealed test once, then **C3** the licensing decision.
6. Only after the A1-vs-B1 gate is resolved: the language-core sweep (the stated headline contribution), then logit-level arms if the gate passes, then deployment measurements, then the second domain, then the paper.

---

## 8. Quick reference
| Need | Where |
|---|---|
| A1/B1 results | `results/A1/` |
| B2 results, analysis, figures | `results/B2/` (start with `B2_ANALYSIS.md`) |
| B2 run history and corrections | `docs/B2_EXECUTION_NOTES.md` |
| Final notebook (executed) | `notebooks/A1_FINAL_COMPLETE.ipynb` |
| How the pipeline works / runs | `docs/A1_NOTEBOOK_GUIDE.md`, `docs/A1_EVALUATION_FRAMEWORK.md` |
| Fino1 decision | `docs/A1_FINO1_DECISION.md` |
| Pilot audit | `A1_COMPLETION_REPORT.md`, `runs/a1_pilot/`, `runs/a1_corrected/` |
| Original plan, milestones, arms | `HANDOFF.md` (§11 arms, §15 milestones) |
| Tests | `python3 -m pytest -q` |
