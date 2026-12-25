# Fino1 alignment: findings and methodological decision

Date: 16 December 2026. Evidence files (aggregate statistics only, no Fino1 text): `audit_results/fino1/fino1_diagnostic.json`,
`fino1_repaired_audit_local.json`, `fino1_response_format_local.json`. Tags: **[V]** verified in this pass · **[PENDING]** needs the Kaggle run.

## 1. Problem
The pilot audited 5,499 Fino1 rows and accepted **0**: 5,487 `alignment:no_question_match`, 12 `no_context_in_prompt`. A1 therefore trained without its domain-reasoning layer.

## 2. Access and method
`HF_TOKEN` (from the git-ignored `.env`, never printed) was valid and the gated dataset was accessible (HTTP 200, 14.8 MB) **[V]**. The privacy-safe diagnostic
(`scripts/diagnose_fino1_alignment.py`, driven by `scripts/run_fino1_diagnostic_local.py`) downloaded the parquet to `~/.cache/a1_fino1/` (outside the repository) and wrote only counts,
percentiles and booleans; unit tests assert that no row text can appear in its output. Only FinQA **train and dev** were read; the sealed test was not opened.

## 3. Diagnostic findings [V]
| Observation | Value |
|---|---|
| rows, columns | 5,499; the 4 expected columns, **0** missing/empty/non-string values |
| prompts containing exactly one `Question:` marker | **5,499 / 5,499** |
| prompts containing `Context:` and `Answer:` markers | 5,499 / 5,499 each |
| text after the marker is multi-line | **100%** (median 97 chars, none ends with "?") |
| pilot rule (question = everything after the last marker) matches a FinQA question | **0** |
| question = first line / text before the trailing `Answer:` matches a FinQA question | **5,499 / 5,499** |
| question-independent numeric check: report numbers match a FinQA **train** record at Jaccard ≥ 0.85 | 5,081 of 5,487 prompts with ≥ 8 numbers; **0 match dev** |

## 4. Root cause: a faulty parser, not a data problem
Every Fino1 prompt has the layout `… Question: <question>\nAnswer:`. `split_prompt` kept the trailing `Answer:` text as part of the question, so no normalised question ever equalled a FinQA question.
Neither question normalisation, nor context mismatch, nor dataset incompatibility is involved: the question is present verbatim in all rows, and the report numbers agree with FinQA train records.

## 5. Repair (and what was NOT changed)
`a1/fino1_audit.split_prompt` now cuts the question at the trailing `Answer:` text (regex, tested on the real layout, same-line and spacing variants).
**Unchanged (no verification standard was weakened):** exact question equality **and** report-number Jaccard ≥ 0.85 with a unique best candidate (margin 0.02); prompts without context are rejected;
the matched record must be official **train**; FinQA labels must be clean; `Ground-True Answer`, the final answer of `Response` and the conclusion of `Complex_CoT` must each equal the *program-executed* value; the CoT must cite ≥ 75% of the program's operands;
duplicates rejected. New: accepted records must also lie in the clean, unflagged train pool (assembly would otherwise raise).

## 6. Result of the repaired audit on the real rows (FinQA train + dev reference) [V]
| Outcome | Rows |
|---|---:|
| aligned to a **train** record (all at Jaccard 1.0) | 5,381 |
| aligned to a **dev** record | **0** |
| ambiguous (identical report + question) | 106 |
| no context in prompt | 12 |
| rejected: FinQA label conflict / empty human answer | 415 / 42 |
| rejected: `Response` final answer ≠ program | 2,898 |
| rejected: CoT conclusion ≠ program | 364 |
| rejected: CoT does not cite the operands | 99 |
| **accepted** | **1,563** distinct FinQA records |

The `Response` check is the largest filter. A follow-up aggregate analysis of the 4,924 eligible rows (aligned, clean labels, ground truth equal to the program): **2,026** pass under the unchanged rule; **1,122** state the program's answer but not as the last number;
**1,677** never state it (a genuine inconsistency inside Fino1, or different rounding/units). The rule was **deliberately not relaxed**: accepting "present but not last" would weaken the standard. 1,563 accepted rows far exceed the 400-example cap, so no relaxation is needed.

## 7. Leakage evidence without reading the test split
With train and dev indexed, **no** Fino1 row is `no_question_match`, so Fino1 draws from FinQA train questions (and from nothing that is absent from train+dev). Rows overlapping the sealed test would have appeared as unmatched. This is supporting evidence, not a proof;
the Kaggle notebook additionally indexes label-stripped test records and rejects any test match explicitly (logged read, hashes only) **[PENDING]**.

## 8. Decision
1. **Repair the parser; keep every verification standard; keep the three-layer A1** (language core + audited domain reasoning + verified tool trajectories).
2. The domain layer is capped at 400 examples (`data.domain_reasoning.max_examples`), target = `Response` (+ Fino1's own verified ground truth as `FINAL ANSWER:` only when the marker is missing).
3. If the gated dataset is unavailable on Kaggle, the notebook records it and the **final scope is stated as language-core + tool-use distillation**; `FINO1_REQUIRED=True` makes it a hard stop instead.

## 9. Residual risks
- Fino1 text is GPT-4o output: OpenAI terms may apply; gated: do not redistribute (the notebook keeps Fino1-derived text out of the shareable bundle).
- The domain layer teaches reading a report that is *in the prompt*, which differs from the tool protocol (report hidden behind tools); its supervised signal is short (the `Response`, median 134 characters).
- The per-row yield on Kaggle can differ slightly (test-overlap rows, pool filter, tokenizer length limit) **[PENDING]**.
