> **Note (19 Dec 2026):** this report audits the *pilot*. The full-scale run has since been executed; see `PROJECT_COMPLETION_STATUS.md` and `results/A1/`.

# A1 Completion Report

Audit date: 16 December 2026. Source of truth: the extracted Kaggle outputs under `a1/` (work directory `runs/a1_pilot/a1_work/`, shareable bundle `runs/a1_pilot_shareable/`).
Evidence files: `audit_results/a1_audit_results.json`, `a1_eval_deep.json`, `a1_mask_audit.json` (produced by `scripts/audit_a1_*.py`, read-only).

> **Update (offline metric correction applied):** the `calc_result_matches_gold_rate` defect described in §7 has been corrected offline; see `docs/A1_METRIC_CORRECTION.md`. **Original reported values are kept and labelled "original"; corrected values are labelled "corrected"** and live in `audit_results/corrected_eval/`. Only that one metric changes (A1 0.125 → 0.333); accuracy, other tool-use metrics, error categories and paired tests are identical.

> **Update (final engineering pass, 16 Dec 2026).** This report remains the audit of the **pilot** run. Since then (details in `PROJECT_STATUS.md`): the Fino1 alignment failure was diagnosed with the real gated data and **repaired** (`docs/A1_FINO1_DECISION.md`; the 0 / 5,499 yield was a parser defect, the repaired audit accepts 1,563 rows with no verification standard weakened); the corrected metric is the only evaluation path; an 11-category failure taxonomy, few-shot A0, B1 verification and training orchestration, 3-seed isolation, statistics and an automatic report were added; teacher provenance/cache integrity were fixed; the outputs were moved to `runs/`; and the authoritative notebook is now `notebooks/A1_FINAL_COMPLETE.ipynb`. **Final status: the pilot is complete and audited; the full A1 experiment is fully engineered and CPU-tested (253 tests) but NOT yet executed; scientific validation remains INCOMPLETE.** Pilot measurements below are unchanged.

Tags: **[V]** verified by re-deriving from raw files in this audit · **[R]** recorded by the Kaggle run, not independently re-derived · **[A]** assumption / inference · **[U]** unresolved.
The sealed test split was never opened by this audit, and no training, teacher call, or regeneration was performed.

---

## 1. Verdict

| Dimension | Status |
|---|---|
| IMPLEMENTATION | **COMPLETE**, with one open defect (Fino1 alignment) and one corrected defect (secondary metric, §7) |
| TRAINING | **COMPLETE** at smoke scale (1 epoch, 78 steps); the default 3-epoch configuration was not run |
| EVALUATION | **COMPLETE at pilot scale only** (A0 and A1, same harness, 24 dev questions); B1 not run; test sealed |
| ACCEPTANCE CHECKS | **PASSED** (9/9 recorded; 8 independently re-verified, 1 by absence of artifacts) |
| REPRODUCIBILITY | **COMPLETE with caveats** (§8): private artifacts needed; teacher provider provenance inconsistent |
| RESEARCH VALIDATION | **INCOMPLETE** |
| **OVERALL A1 STATUS** | **PILOT COMPLETE** (a technically working end-to-end pilot; not a scientifically validated result) |

Bottom line: the pipeline works end to end and the trained adapter behaves very differently from the base model (it learned the two-tool protocol), but the evidence is 24 questions, one seed, one epoch, no domain layer, no B1 comparison. It supports "the recipe functions", not "A1 is better than alternatives".

---

## 2. What actually ran (important)

The run was **not** the default configuration. `export/config_used.yaml` **[V]**:

| Setting | Default (`configs/a1.yaml`) | Executed |
|---|---|---|
| teacher questions / request budget | 500 / 2,500 | **180 / 700** |
| epochs | 3 | **1** |
| dev questions evaluated | 200 | **24** |
| teacher `base_url` | Groq | **OpenRouter** (`https://openrouter.ai/api/v1`) |
| domain (Fino1) layer | up to 400 | **0** (see §5) |

The code that ran is byte-identical to commit `799c1f4` and to the current working tree for all 23 embedded source files **[V]**.

---

## 3. Inventory (locations under `runs/a1_pilot/a1_work/` unless stated)

| Item | Location | Present |
|---|---|---|
| Config + experiment record | `export/config_used.yaml`, `EXPERIMENT_RECORD.json`, `env.json`, `provenance.json`, `pip_freeze.txt` | yes |
| Teacher summary / ledger / accepted / cache | `teacher/summary.json`, `ledger.jsonl`, `accepted.jsonl`, `cache/teacher_requests.jsonl` | yes |
| A1 train / val | `data/a1_train.jsonl`, `a1_val.jsonl` | yes (private) |
| B1 datasets | `data/b1_full.jsonl` (2,699), `b1_size_matched.jsonl` (109) | yes |
| Manifest + checksums | `data/manifest.json`, `SHA256SUMS` | yes |
| Training logs / adapter | `train/train_log.jsonl/.csv`, `train_result.json`, `adapter_final/`, `checkpoints/step_75, step_78` | yes |
| A0 / A1 metrics, scores, traces, failures | `eval/A{0,1}_{metrics.json,scores.jsonl,traces.jsonl,failures.md}`, `metrics_dev.csv`, `dev_subset_ids.json` | yes |
| Paired comparison | `eval/paired_comparison.json` | yes |
| Fino1 audit | `audit/fino1_audit.json`, `fino1_ledger.jsonl` | yes (empty yield) |
| Other audits / figures | `audit/*`, `figures/*.png` (8) | yes |
| Shareable bundle | `runs/a1_pilot/a1_artifacts_shareable.zip` (+ extracted `runs/a1_pilot_shareable/`) | yes, valid |
| `runs/a1_pilot/a1_work.zip` | **128-byte stub, not a valid archive** (truncated download) | defective, unused |
| Sealed test | `processed/sealed/test.jsonl` exists (written by data prep); **not opened** | n/a |

Layout **[V, resolved in the final pass]**: the extraction had landed inside the source package directory `a1/`; the outputs were moved to `runs/a1_pilot/` and `runs/a1_pilot_shareable/` (17 key file hashes verified identical afterwards; `audit_results/original_artifact_hashes.txt`).

---

## 4. Technical completion audit

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Teacher completed; ≥100 verified | **PASS [V]** | 180/180 attempted, 109 verified (60.6%); ledger = summary = accepted file; budget 700, 698 requests used |
| 2 | Dataset assembly correct | **PASS [V]** | 1,241 train + 62 val; schema valid; ids unique; layers: 1,194 language + 109 tool + **0 domain** |
| 3 | Integrity / leakage / splits | **PASS [V]** | 0 FinQA ids in dev; all FinQA-derived ids inside the clean pool (5,697); tool examples ≡ teacher-accepted set; 0 A1/B1 id overlap; 8-gram overlap of language prompts with dev questions = 0 |
| 3b | Leakage vs sealed test | **[R]** | cannot be re-derived without opening test; guaranteed structurally (pool ⊂ train, ids disjoint from test per data-prep check) and by the in-notebook assertion |
| 4 | LoRA training completed | **PASS [V]** | status `completed`, 78/78 steps, no non-finite loss, fp16, 612 s |
| 5 | Adapter + tokenizer present/loadable | **PASS (structure) [V]** | safetensors header: 392 F32 tensors, 36.9M params, rank 32, config matches YAML; SHA matches record; tokenizer files present. **Not loaded into a model locally** (no torch/GPU by design); loadability inferred from successful A1 evaluation on Kaggle [R] |
| 6 | A0 evaluated | **PASS [V]** | 24 traces/scores; metrics recompute exactly from scores |
| 7 | A1 evaluated | **PASS [V]** | same; adapter SHA in metrics = record |
| 8 | Paired comparison generated | **PASS [V]** | recomputed identically |
| 9 | Mandatory acceptance checks | **PASS** | table below |
| 10 | Fino1 access + decontamination audits | **ACCESS OK, AUDIT NON-FUNCTIONAL [V]** | download succeeded (5,499 rows, 4 expected columns); alignment failed for 5,487 rows (`no_question_match`) and 12 (`no_context_in_prompt`); 0 accepted. Decontamination vs test could not be assessed; no Fino1 text entered training |
| 11 | Records / manifests / checksums consistent | **PASS [V]** | all four data SHAs match manifest, SHA256SUMS and experiment record; config digest recomputes to `19d363c1…1898`; adapter SHA matches; processed train/dev match their manifest |
| 12 | Shareable archive free of gated text | **PASS [V]** (see §9) | no secrets, no forbidden paths, no Fino1 text |

### Recorded acceptance checks (`EXPERIMENT_RECORD.json`)
| Check | Independent re-verification |
|---|---|
| no A1 example from FinQA dev/test | dev: re-verified; test: structural argument [R] |
| B1 absent from A1 | re-verified |
| all tool trajectories verified by re-execution | **re-executed all 109 and all 2,699 B1: 100% accepted** |
| verified tool trajectories ≥ 100 | 109 (re-verified) |
| loss-mask invariants (hardcoded `true` in the notebook; the cell raises otherwise) | **re-verified independently**: shipped `tokenizer.json` + chat template on all 1,303 examples: 0 violations; 375 assistant tool-call turns round-trip through the eval parser; 2 over-length examples with identical token counts (3,578; 3,195) |
| manifest checksums match | re-verified |
| adapter saved | re-verified |
| sealed test unopened | no `TEST_*` metrics, no `FREEZE.json` anywhere (supports; cannot prove a negative about the kernel) |
| A0/A1 same dev subset | re-verified (subset reproduces from seed 42; identical digests) |

---

## 5. Data actually used for A1 **[V]**

| Layer | Examples | Notes |
|---|---:|---|
| Language core (SmolTalk) | 1,194 (rewrite 250, summarize 250, magpie-ultra 400, constraints 294 of 300) | unverified_public by design |
| Domain reasoning (Fino1) | **0** | alignment failed on 5,499/5,499 rows |
| Tool trajectories (teacher `openai/gpt-oss-120b`, real tools, re-executed) | 109 (105 train, 4 val; 2 dropped as >3,072 tokens) | 83 have 2 tool calls, 15 have 3, 11 have 4–7 |

Consequences: A1 as run has **no domain-reasoning layer**; the tool layer is 8.4% of examples and only **7.0% of supervised tokens** (15,974 of 227,453), so the adapter is mostly a language-core fine-tune with a small tool signal.
Teacher rejections (71/180): final answer wrong 26, max turns 19, never used `calculate` 13, ungrounded numbers 11, tool-name formatting error 2 (`calculate<|channel|>commentary`, a provider/model formatting artifact).

### Fino1 finding (unresolved)
The matcher found no question match in 99.8% of rows. This is a **pipeline-vs-data format mismatch or a data-provenance fact, not evidence about Fino1's quality**: the cause cannot be determined from the outputs because no Fino1 text is stored (by design). The privacy-safe diagnostic `scripts/diagnose_fino1_alignment.py` was subsequently run (aggregate statistics only; unit-tested). **Resolved in the final pass:** the diagnostic was run with the real gated data (aggregate output only); the cause is a parser defect, now repaired (`docs/A1_FINO1_DECISION.md`).

---

## 6. Training **[V]**

1,240 train / 61 val sequences, micro-batch 2 × accumulation 8 = 16, lr 2e-4, LoRA r=32 α=64 on all linear projections, 78 steps, 612 s on a Tesla T4.
Train loss (5-step mean) 0.945 → 0.865; validation loss 0.885 (step 25) → 0.868 (50) → 0.862 (75) → 0.862 (78). Max grad norm 0.78. The decrease is modest and the validation set has only 4 tool examples, so loss says little about tool behaviour. Evaluation, not loss, is the evidence.

---

## 7. A0 vs A1 on the dev subset (24 questions, seed-42 random subset, 23 label-clean) **[V: recomputed from scores and re-scored from traces]**

### Accuracy (strict = requires the `FINAL ANSWER:` marker)
| Metric | A0 | A1 | Abs. change | Relative |
|---|---:|---:|---:|---:|
| all dev, strict | 1/24 = 4.2% (Wilson 0.7–20.2%) | 9/24 = 37.5% (21.2–57.3%) | **+33.3 pp** | ×9.0 |
| label-clean, strict | 1/23 = 4.3% | 9/23 = 39.1% (22.2–59.2%) | +34.8 pp | ×9.0 |
| all dev, lenient (last number) | 3/24 = 12.5% | 9/24 = 37.5% | +25.0 pp | ×3.0 |

Relative figures are shown only for completeness: the A0 baseline is a single correct question.

### Tool use (reported separately from accuracy)
| Metric | A0 | A1 |
|---|---:|---:|
| any tool call | 100% | 100% |
| used **both** tools | **0%** | 95.8% |
| search first | 100% | 100% |
| call validity (well-formed) | 100% | 100% |
| call execution success | 100% | 88.3% (7 failed calls) |
| fully verified trajectory (re-executed, grounded, answer derived from `calculate`, correct) | **0%** | **29.2% (7/24)** |
| answered within 6 turns | 100% | 87.5% (3 loops of 6 calls) |
| strict format marker | 41.7% | 87.5% |
| mean tool calls per question | 1.0 | 2.5 |
| mean retrieval operand coverage | 0.701 | 0.701 (**identical, per question**) |
| `calc_result_matches_gold_rate`, **original** (as reported by the run; understated) | 0.0 | 0.125 (3/24) |
| `calc_result_matches_gold_rate`, **corrected** (offline re-score, `docs/A1_METRIC_CORRECTION.md`) | 0.0 | **0.333 (8/24)** |

**Defect found and corrected [V]:** the harness's `calc_hit` compared the calculator's full-precision output to FinQA's 5-decimal-rounded `exe_ans` at the *prediction's* own precision, rejecting correct results such as 14.1363636 vs 14.136 (a latent second defect made yes/no gold match any successful calculation; no yes/no question was in this subset). The corrected definition compares up to the gold's own 5-decimal rounding (tighter than the verifier's 1e-4). The correction was applied **offline** to the saved traces: re-scoring with the original rule first reproduced all 48 stored score records exactly (reconstruction proven faithful), then the corrected rule changed exactly one reported number (A1 0.125 → 0.333; 5 questions flipped, all already correct). Accuracy, the error taxonomy and the paired tests are unchanged. The original outputs are preserved; corrected outputs are in `audit_results/corrected_eval/`.

### Paired significance
Exact two-sided sign test on discordant pairs (valid: same questions, paired outcomes, exact test, no distributional assumption; assumes questions are independent, and only 1 report contributes 2 questions here):
| Metric | A1 only correct | A0 only correct | p |
|---|---:|---:|---:|
| final answer (strict) | 8 | 0 | **0.0078** |
| fully verified trajectory | 7 | 0 | **0.0156** |

Post-hoc paired bootstrap 95% CI (20,000 resamples) for the A1−A0 difference: strict accuracy **[+0.17, +0.54]**; verified trajectories **[+0.13, +0.50]**. The test supports "A1 differs from A0 on this adapter and these questions"; it does not cover training-seed variance (one seed) or generalization beyond a 24-question subset.

### Category-wise (program shape; tiny n, descriptive)
| Shape | A0 correct | A1 correct |
|---|---:|---:|
| numeric, 1-step | 1/12 | 5/12 |
| numeric, 2-step | 0/9 | 4/9 |
| numeric, 3+-step | 0/3 | 0/3 |
(No yes/no questions in this subset.)

### Failure categories (questions)
| | correct | retrieval miss | calculation wrong* | max turns, no answer | format-only |
|---|---:|---:|---:|---:|---:|
| A0 | 1 | 9 | 12 | 0 | 2 |
| A1 | 9 | 6 | 6 | 3 | 0 |

*In A0 this label mostly means "never called `calculate`" (A0 used only search); in A1 it includes correct calculations on wrongly chosen numbers. The taxonomy is coarse.
A1's 12 answered-but-wrong cases (+3 loops) show wrong-number selection or wrong formula (e.g. a ratio instead of a difference), and one verbatim copy of the tool-description example expression `(120 - 100) / 100 * 100` (1/24 traces).

### Interpretation
- **Supported:** after LoRA training on 109 verified trajectories plus language data, the model reliably uses the two-tool protocol (0% → 96% using both tools), and its final-answer accuracy on this subset is much higher than the untrained base's.
- **Not shown:** that the gain reflects financial reasoning skill rather than protocol compliance (A0's failures are largely non-compliance); that retrieval improved (it did not: coverage is identical per question); that A1 beats a human-supervised B1 or a prompted/few-shot base; that results hold at scale, across seeds, or on the test split.

---

## 8. Limitations and confounders

1. **n = 24, one seed**, greedy decoding, 1 epoch. Wilson intervals span ~35 points.
2. **No B1 or stronger baseline.** The research gate in HANDOFF §11 ("A1 beats B1 beyond seed noise") is untested. B1 data exist (2,699 verified; 109 size-matched) but were not trained.
3. **A0 is a weak baseline:** it never uses `calculate`. A few-shot prompted base would be a fairer reference.
4. **Domain layer absent**; tool signal is 7% of supervised tokens; language-core data may contribute to format adherence.
5. **Retrieval is the ceiling:** question-as-query top-5 retrieval surfaces all gold operands for ~55% of questions; A1 retrieval equals A0 per question.
6. **Prompt-example leakage:** the tool description includes a numeric example expression; seen copied once in A1.
7. **Label noise:** ~7.6% of FinQA labels conflict with their programs; 1 of 24 evaluated questions is in conflict (reported in both all-dev and clean metrics).
8. **Teacher provenance:** teacher cache stores model name only. `config_used.yaml` shows OpenRouter, while `provenance.json` (recorded before a user-added notebook cell overwrote `base_url` from a secret) shows Groq. The executed-notebook snapshot is a later edit state (its `CFG_OVERRIDES` read 40/200, the run's `config_used` says 180/700). **[U]** which provider served the 698 requests; the authoritative record is `config_used.yaml` (OpenRouter) **[A]**.
9. **Dev contamination checks** (re-verified): 0 overlap between evaluated dev questions or reports and teacher questions; FinQA pretraining contamination of Qwen is untestable here.
10. Teacher selection bias (both tools required in every trajectory).

---

## 9. Shareable archive safety **[V]**

`a1_artifacts_shareable.zip` (SHA-256 `0584c6a9…e13b`, 52 files): no forbidden paths (no a1_train/val, no `_private_gated`, no sealed/processed/raw, no teacher cache, no checkpoints); no API-key or token patterns in any member or anywhere in the private work directory; extracted folder equals the zip. Three JSON files contain Fino1's four **column names** as schema metadata only; no Fino1 content exists (nothing from Fino1 was accepted or written). The Fino1 ledger holds row index/reason only.
**Not gated but worth a decision:** it includes `state/cache_language_core.json` (1,194 third-party SmolTalk conversations, some Llama-generated). A conservative copy without it, plus sharing notes, is at `audit_results/a1_artifacts_shareable_v2.zip` (SHA-256 `6a8c829f…66ea`). The original is untouched. Do not share `a1_work/` (contains the private A1 data, teacher cache, and the sealed test file).

---

## 10. Files created by this audit (none of the originals modified)
`scripts/audit_a1_outputs.py`, `audit_a1_eval_deep.py`, `audit_a1_mask.py`, `audit_notebook_diff.py`, `build_clean_archive.py`, `diagnose_fino1_alignment.py`, `rescore_a1_traces.py`; `tests/pipeline/test_fino1_diagnostic.py`, `test_calc_metric.py`; `audit_results/` (3 JSON, `corrected_eval/`, v2 archive); `docs/A1_METRIC_CORRECTION.md`; the three reports. Harness change: `a1/eval_harness.py` (and the regenerated notebook). Full suite: 164 passed. Nothing was committed or pushed.
