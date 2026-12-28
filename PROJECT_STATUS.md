> **SUPERSEDED (19 Dec 2026):** the full-scale A1 run has since been executed on Kaggle (results in `results/A1/`), and so have B2 (`results/B2/`), the first follow-up experiments (`results/followup/`) the ablations X1-X5 (`results/followup/ablations/`), and confidence, typos and quantization (`results/followup/reliability/`). Statements below that say the full experiment is "NOT RUN" are out of date. The current status is in `PROJECT_COMPLETION_STATUS.md`.

# Distilled Specialist AI: Project Status

As of the final A1 engineering pass (16 December 2026). Tags: **[V]** verified by re-deriving from raw files or by tests in this repository ·
**[R]** recorded by the Kaggle pilot run, not re-derived · **[PENDING]** requires the GPU / API / Kaggle run · **[U]** unresolved.
Detail: `A1_COMPLETION_REPORT.md` (pilot audit + final pass), `A1_REPRODUCIBILITY.md`, `A1_REMAINING_WORK.md`, `docs/A1_FINO1_DECISION.md`, `docs/A1_EVALUATION_FRAMEWORK.md`,
`docs/A1_NOTEBOOK_GUIDE.md`, `docs/A1_DATASET_AUDIT.md`, `docs/A1_METRIC_CORRECTION.md`.

## 1. Where A1 stands

| Layer | Status |
|---|---|
| **Pilot (smoke scale, executed on Kaggle)** | **PILOT COMPLETE, audited.** 1 epoch, 24 dev questions, 109 verified trajectories, no domain layer; A1 9/24 vs A0 1/24. Not a validated result. |
| **Engineering of the full A1 experiment** | **COMPLETE and tested on CPU** (253 tests). Everything that does not need a GPU, the teacher API at scale, or the sealed test is implemented. |
| **Execution of the full A1 experiment** | **NOT RUN.** No full-scale training, no B1 training, no multi-seed result, no few-shot A0 result, no 200-question evaluation exists. |
| **Scientific validation** | **INCOMPLETE** until the final notebook has been run on Kaggle and the sealed test is evaluated once after a freeze. |

**Can the final notebook be imported into Kaggle and run to finish A1?** Yes, with the caveats in §6 and `A1_REMAINING_WORK.md`: it needs your secrets and Fino1 access, **several Kaggle sessions** (≈12–13 GPU-hours is an estimate, B1-full alone ≈ 8–9 h), and its new code paths have been verified only on CPU with fakes.

## 2. Final deliverable
**`notebooks/A1_FINAL_COMPLETE.ipynb`**: self-contained (all tested sources embedded), 16 sections, one configuration cell, resumable, session-budget-aware, secure (Kaggle Secrets only), with a guarded and auditable sealed-test stage.
The pilot notebook `notebooks/A1_complete_kaggle.ipynb` is frozen exactly as executed.

## 3. What was done in the final engineering pass
1. **Fino1 resolved [V].** Diagnostic with the real gated data (aggregate output only): all 5,499 prompts end with `Question: <q>\nAnswer:`; the parser kept the `Answer:` text, so 0 rows matched. Parser repaired, **no verification standard weakened**; repaired audit accepts **1,563** rows (train-only, 0 dev) against a cap of 400. Decision: keep the three-layer A1 (`docs/A1_FINO1_DECISION.md`).
2. **Evaluation framework completed [V].** Corrected calculator metric (already done) now the only path; **11-category mutually exclusive failure taxonomy**; few-shot A0; evaluation presets `pilot24` ⊂ `dev200` ⊂ `dev883` (pilot24 reproduces the pilot's exact ids); chunked resumable evaluation scored purely from traces; per-question exports; Wilson CIs, exact paired sign tests, Holm correction, paired bootstrap, conservative evidence labels.
3. **B1 implemented and verified [V].** Existing B1 files re-verified independently: **2,699 and 109 records, 0 failures**; train/val splits for B1 added; the training recipe is identical to A1 and audited from the recorded run configs.
4. **Multi-seed infrastructure [V on CPU].** Isolated `runs/<arm>/seed_<n>/`, overwrite protection (`RunConflict`), protocol-digest guard, stage markers, checkpoint cleanup, session-budget planner, CSV/JSON aggregation, automatic final report.
5. **Full-scale readiness [V on CPU].** Tool-description example removed from the student schema (the pilot model copied it once); the teacher keeps a **frozen** copy so the 698-request pilot cache stays valid (tested against the real cache); request-level provenance from the real client (endpoint host, upstream provider, returned model); cache integrity verifier; `Retry-After`; wall-clock budget.
6. **Sealed-test protection [V on CPU].** The only reader of the sealed file is `read_sealed` (logged with purpose, caller and hash); a final-evaluation read requires a verified multi-adapter freeze **and** a typed confirmation, and can happen once.
7. **Repository organized.** Pilot outputs moved out of the source package: `runs/a1_pilot/` and `runs/a1_pilot_shareable/` (17 key artifact hashes verified identical after the move, `audit_results/original_artifact_hashes.txt`); stub archive deleted; `runs/` placeholders marked NOT RUN.

## 4. Pilot results (unchanged, measured on Kaggle) [R, re-derived in the audit]
24 dev questions, seed-42 subset: A0 strict accuracy 1/24, A1 9/24; both tools used 0% vs 95.8%; fully verified trajectories 0 vs 7; paired exact sign test 8 vs 0 (p = 0.0078). The corrected calculator metric (A1 0.125 → 0.333) is the only reported number that changed.
Under the new taxonomy A0's failures are **21 × never called `calculate`** (the original labels conflated this); A1: 7 verified, 2 correct-unverified, 2 protocol failures, 1 no answer, 6 retrieval, 1 operands, 4 formula, 1 calculation (`runs/a1_corrected/`).
Limits: n = 24, one seed, 1 epoch, no domain layer, no B1 result. These do not support claims beyond "the pipeline works and the adapter learned the tool protocol".

## 5. Test and verification status
- **253 tests pass** (52 original + 201 added), pyflakes clean on all sources and tests of the final pass; notebook static checks (JSON, per-cell syntax, undefined names across cells, call signatures against real functions, configuration keys, secret scan, embedded-source sync, sealed-path isolation, section order); a **CPU dry run of the full notebook orchestration** with synthetic data and fakes.
- **Not verifiable on a laptop:** GPU training and generation, real tokenizer/chat-template behaviour with few-shot multi-turn prompts, dependency behaviour with Kaggle's torch, live teacher calls, Fino1 yield on Kaggle after the test-overlap and pool filters. These are listed in `A1_REMAINING_WORK.md`.

## 6. Known risks and open items
| # | Item | Status |
|---|---|---|
| 1 | First GPU execution of the new code paths (runner, chunked eval, few-shot prompts) | [PENDING]; the pilot-proven `train()` and `make_hf_generate_fn` are reused unchanged in behaviour |
| 2 | Compute: complete matrix ≈ 12–13 GPU-hours (estimate), more than one session; weekly quota | handled by session planning; check your quota |
| 3 | Teacher API: ≈ 1,240 new requests (≈ 1.24 M prompt tokens), ≈ $0.3 at illustrative prices (unverified) | needs your key; hard budget in config |
| 4 | Licensing: Llama-3.1 outputs in `smol-magpie-ultra`, GPT-4o text in Fino1, teacher-provider terms | **[U]**; blocks any release of adapters |
| 5 | B1 skews to easier-retrieval questions (only questions where one verbatim-question search grounds every operand); B1 has no rationale or language core | disclosed in the report |
| 6 | Retrieval ceiling: question-as-query top-5 retrieves all operands for ≈ 55% of questions | design limitation |
| 7 | Pilot teacher provider is unprovable from the artifacts (cache stores model only) | fixed for all new requests; pilot entries are labelled "legacy" |
| 8 | Qwen / Kaggle image drift (Python 3.13, torch 2.11 in the pilot) | pinned non-torch libraries; record `pip freeze` |

## 7. Repository state
- Branch `a1-kaggle-pipeline`; last commit `799c1f4` (pilot pipeline). **Everything from the audit and this pass is uncommitted** (by instruction).
- Modified tracked files: `a1/eval_harness.py`, `a1/fino1_audit.py`, `a1/pipeline.py`, `a1/protocol.py`, `a1/teacher.py`, `a1/train.py`, `.gitignore`, `docs/M1_VALIDATION.md`.
- New: `a1/{b1_verify,experiments,fewshot,report,runner,stats}.py`, `configs/a1_final.yaml`, `notebooks/A1_FINAL_COMPLETE.ipynb`, `scripts/*` (builders, audits, diagnostics), 200+ tests, docs, `audit_results/`, `runs/` (git-ignored except READMEs).
- `.env` is git-ignored and untracked; no secret appears in any tracked or new file [V, scanned against the actual values]. `HANDOFF.md` remains untracked (personal details).
- The sealed test split was never opened by any code or audit in this pass [V: no code path outside `read_sealed`; no evaluation artifact].
- **No GPU training, no GPU evaluation, no teacher generation, no commit, no push.**

## 8. Next steps (exact)
1. Review and commit the work (your decision).
2. Add the Kaggle secrets; attach the pilot output as an input (imports the teacher cache); run `notebooks/A1_FINAL_COMPLETE.ipynb` session 1 (see `docs/A1_NOTEBOOK_GUIDE.md`).
3. Sessions 2–5: B1 arms and remaining seeds; download `a1_final_shareable.zip` each time and place `a1_final/runs/*` under `runs/`.
4. Read the generated `A1_FINAL_REPORT.md`; decide the final selection; freeze; open the sealed test once.
5. Resolve the licensing questions before sharing any adapter.
