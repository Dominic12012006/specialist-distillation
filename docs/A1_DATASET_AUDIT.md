# A1 Dataset Audit and Decision Report

> **Addendum (final engineering pass).** §4 (Fino1) is superseded by `docs/A1_FINO1_DECISION.md`: the pilot's 0-row yield was a parser defect (every prompt ends `Question: <q>\nAnswer:`); after the repair the audit accepts **1,563** rows (aligned to train, 0 to dev) with every verification standard unchanged; the domain layer is kept (cap 400). Other changes: B1 datasets were re-verified independently (2,699 and 109 records, 0 failures; `audit_results/b1_verification.json`); the student-facing `calculate` description no longer contains a numeric example (the pilot model copied it once; the teacher keeps a frozen copy so the cached requests stay valid); accepted Fino1 records must also lie in the clean, unflagged train pool. Paths: pilot outputs now live under `runs/a1_pilot/`.

Status of every number below is tagged:

- **[MEASURED-LOCAL]** computed on this repository's CPU on public data that is small and was fetched for the audit
  (FinQA official **train and dev** JSON, 754 UltraData rows via HTTP range reads). The FinQA test file was **never downloaded locally**.
- **[MEASURED-META]** read from the dataset's public metadata/API/card.
- **[PENDING-KAGGLE]** can only be produced when `notebooks/A1_complete_kaggle.ipynb` runs (gated data, GPU, API). Not claimed.
- **[HANDOFF]** carried over from `HANDOFF.md`, not re-verified in this audit.

Nothing marked PENDING is a result. Model accuracy figures do not exist yet.

---

## 1. Decision summary

| Dataset | Role in A1 | Decision | Why (short) |
|---|---|---|---|
| FinQA official train/dev/test | questions, reports, gold programs (verification oracle), dev for model selection, test sealed | **Use** (train pool = clean + unflagged) | only source of reports + executable programs; official split, parity-tested executor |
| FinQA gold programs → `calculate()` trajectories | **B1 only** (human supervision) | **Use for B1, never in A1** | human labels, not teacher output; kept in separate files |
| SmolTalk (4 new Apache-2.0 subsets) | **language core** | **Use** (filtered, decontaminated) | permissive licence, teacher-produced, covers instruction following / rewrite / summarisation |
| Fino1 Reasoning Paths (gated) | **domain reasoning** layer | **Use only rows that pass an independent audit**; layer skipped if not accessible | labels cannot be trusted; every row aligned, executed and cross-checked (§4) |
| Teacher top-up (cached, real tools) | **tool-trajectory** layer | **Use, capped** | no public data has verified `search_report`/`calculate` trajectories over FinQA reports |
| UltraData-SFT-Agent-2609 Tool-Use | none | **Reject for the pilot** (audit cell kept for reproducibility) | wrong domain, observations missing in some sources, long, unverifiable (§5) |
| IFEval prompts | decontamination reference only | **Use as a blocklist** | probe contamination control |

Not selected (from HANDOFF §13.3, **[HANDOFF]**, not re-verified): FinCoT (CC-BY-NC-SA-4.0, non-commercial/share-alike),
Agentar-DeepFinance-100K (CoT only, not FinQA-specific), FinTrace (test split only listed; financial-API tools, not FinQA),
SWE trajectory corpora (too long for a free T4), Superior-Reasoning-SFT (only seen via a third-party README; no tools).

---

## 2. FinQA (official)

- **Source / licence:** https://github.com/czyssrs/FinQA, pinned commit `0f16e2867befa6840783e58be38c9efb9229d742` **[MEASURED-META]**
  (repository licence MIT; HF mirror `ibm-research/finqa` lists CC-BY-4.0 **[MEASURED-META]**).
- **Splits:** train 6,251 · dev 883 · test 1,147 (enforced by `prepare_dataset`; train/dev counts re-confirmed **[MEASURED-LOCAL]**).
- **Executor:** the project verifier matched the official executor on 6,251/6,251 train examples (`docs/M1_VALIDATION.md`).

### 2.1 Label audit (every label re-derived by executing the gold program) **[MEASURED-LOCAL]**

| split | n | clean | conflict | unlabeled answer |
|---|---:|---:|---:|---:|
| train | 6,251 | 5,725 | 478 | 48 |
| dev | 883 | 810 | 61 | 12 |

`clean` = program executes to `exe_ans` **and** the human `answer` string agrees (tolerating ×100 percent form, truncation, ×10³/×10⁶ unit scale).
`conflict` = value/sign/magnitude disagreement (474 train rows) or yes/no disagreement (4). Example: id `ADI/2009/page_49.pdf-1`
has `answer = "380"` but its program executes to `3.8`. 3,166 train answers are the executed value ×100 (percent), which is why scoring accepts both forms.
Conflicting and unlabeled rows are excluded from training layers and from the "label-clean" evaluation subset, and are **reported, not hidden**
(all-dev metrics are reported too).

### 2.2 Leakage audit **[MEASURED-LOCAL for train↔dev; PENDING-KAGGLE for anything involving test]**

- train↔dev: 0 shared filenames, **11 train examples share an identical table with a dev record** (4 share question+table); 23 share only a generic question.
  Rule: examples sharing id/filename/table/question+table with dev **or test** are excluded from every training layer (11 train examples vs dev locally).
  Question-only overlap is reported but not excluded (generic questions repeat across different reports).
- test: the sealed split is read only to compute hashed fingerprints and label-stripped records for exclusion matching (`a1.finqa_data.sealed_shadow`).
  Counts of train/dev↔test overlap are produced by notebook §3.1 **[PENDING-KAGGLE]**.
- Resulting **clean, unflagged train pool**: **5,714 after dev-only exclusion [MEASURED-LOCAL]**; test-based exclusion can only lower it and is **[PENDING-KAGGLE]**.

### 2.3 Retrieval, the real bottleneck **[MEASURED-LOCAL, first 1,500 train questions with arithmetic programs]**

Using the question verbatim as the only `search_report` query, fraction of gold-program operands that appear in the observation:

| top_k | mean operand coverage | all operands present |
|---:|---:|---:|
| 3 | 0.548 | 43.0% |
| **5 (protocol default)** | 0.659 | 54.6% |
| 8 | 0.756 | 65.9% |

So a one-search trajectory can ground all numbers for only about half of the questions; successful trajectories need targeted, repeated searches. This
caps both the teacher pass rate and the student's ceiling, and is why the verifier checks numeric grounding.

### 2.4 B1 (human) yield under the same verifier **[MEASURED-LOCAL]**
Gold programs convert to a single `calculate()` expression for 5,654 clean examples (66 rejected: `table_max`/`table_min` not expressible; 5 tool failures);
the expression equals the executed gold value in every case. With one question-as-query search and the **same** grounding verifier used for A1,
**2,717 of 6,251** B1 trajectories are accepted; the rest fail grounding (2,567) or the strict answer match (365: the human answer string is rounded or truncated).

---

## 3. Language core: SmolTalk

- **Source:** `HuggingFaceTB/smoltalk`, revision `5feaf2fd3ffca7c237fc38d1861bc30365d48ffa`; subsets `smol-constraints`, `smol-rewrite`,
  `smol-summarize`, `smol-magpie-ultra` (300/250/250/400 targets) **[config]**.
- **Licence:** the card states the four *new* subsets are Apache-2.0 and the older public subsets carry their own licences, so only the four new subsets are used **[MEASURED-META]**.
  `smol-magpie-ultra` is generated with Llama-3.1-405B-Instruct per the card: the Llama licence may attach naming/attribution terms to models trained on its outputs (**risk, §9**).
- **Provenance class:** public *teacher-produced* data, filtered but not re-labelled; verification status is literally `unverified_public`.
- **Deterministic filters (all rejection reasons counted):** role structure (first user→assistant exchange only), empty content, length (≤3,500/2,500 chars),
  non-English heuristic (ASCII ratio ≥ 0.95), protocol-token collision (`<tool_call>`, `FINAL ANSWER`, …), duplicate prompts, and **decontamination**
  (8-gram overlap with FinQA dev+test questions and IFEval prompts). `smol-constraints` is documented as already decontaminated against IFEval; we re-check anyway.
- **Accepted/rejected counts:** **[PENDING-KAGGLE]** (notebook §3.3).
- **Coverage gap:** reading comprehension is covered only indirectly (summarisation, rewriting). SQuAD and IFEval are deliberately **not** trained on because the language-core
  experiment (HANDOFF §11.3) needs them as clean probes.

---

## 4. Fino1 Reasoning Paths (FinQA) — audited, not trusted

- **Source / access:** `TheFinAI/Fino1_Reasoning_Path_FinQA`, gated (auto-approval request), revision `28a91882b67e0bdfce71501513c6c389932ebc96` **[MEASURED-META]**;
  5,499 rows; fields `Open-ended Verifiable Question` (prompt *with* FinQA context and question), `Ground-True Answer`, `Complex_CoT`, `Response` **[MEASURED-META via card]**.
- **Licence / terms:** card lists CC-BY-4.0 and says original sources keep their licences; reasoning was generated by GPT-4o, so OpenAI terms may apply **[MEASURED-META]**.
  Not redistributable from this repository (gated).
- **Source split is not documented on the card.** Overlap with FinQA dev/test is therefore treated as possible and tested, not assumed absent.
- **Why the earlier 92-record audit is discarded:** a question-text join cannot establish source alignment (FinQA repeats generic questions) and gave 92 records for 5,499 rows.
  It is not reused.

**Row acceptance (all must hold; implemented in `a1/fino1_audit.py`, unit-tested):**
1. schema: four non-empty string fields;
2. alignment: question matches **and** report-number Jaccard ≥ 0.85 with a unique best candidate (margin 0.02); prompts without context are rejected (`no_context_in_prompt`);
3. split: matched record must be official **train** (dev/test matches rejected and counted);
4. FinQA labels clean (§2.1);
5. `Ground-True Answer`, final answer in `Response`, and conclusion of `Complex_CoT` all equal the **program-executed** value;
6. the CoT cites ≥ 75% of the gold program's literal operands (reasoning consistency);
7. no duplicate of an accepted FinQA record.

**Local stress test of the alignment logic on real FinQA text [MEASURED-LOCAL]** (520 synthetic Fino1-style rows built from real train/dev records plus a stand-in test slice;
the real Fino1 is gated): 394/400 train rows matched to the correct record, 58/60 dev and 59/60 test rows matched to their own split (so would be rejected as overlap),
5+1+1 flagged ambiguous (identical report+question), 40/40 context-free prompts rejected, **0 misaligned matches**. This validates the matcher, not Fino1's real format.

- **Accepted/rejected on the real data:** **[PENDING-KAGGLE]**. If access is denied the layer is skipped and recorded; A1 then has no domain-reasoning layer.
- **Rendering:** assistant target = `Response` (config `target`), with Fino1's own verified ground-truth appended as `FINAL ANSWER: …` only if the marker is missing (format normalisation).
- **Fino1 rows never supply FinQA gold programs to A1 text;** the program is used only to verify.

---

## 5. UltraData-SFT-Agent-2609 (Tool-Use): inspected, rejected for the pilot

- **Source / licence:** `openbmb/UltraData-SFT-Agent-2609`, Apache-2.0 **[MEASURED-META]**; aggregates upstream data (upstream terms apply, **[HANDOFF]**).
  Tool_Use = 9 JSONL shards, 3.74 GB total **[MEASURED-META]**.
- **Schema facts [MEASURED-LOCAL, 754 rows: first ≈6 MB of part 1, ≈3 MB of parts 6 and 9]:**
  keys `uuid, messages, tools, source, domain`; assistant turns carry `tool_calls` and `reasoning_content`; observations are `role: "tool"` messages;
  one `loss` field on the system message. The Hugging Face viewer / Arrow loader **fails** on this config because the `tools` field has inconsistent types across rows, so
  `load_dataset` without a raw-JSONL reader can break.
- **Sources in the sample:** `areal_tau2` (202), `toolmind_graphsyn` (528), `synth_search_20260609` (24): retail/airline customer-service dialogues, synthetic API-call graphs, web search.
  No FinQA-style report reasoning.
- **Observation presence differs by source:** `toolmind_graphsyn` 0 of 528 rows contain any `tool` message (every row ends on a tool call, i.e. no recorded observation);
  `areal_tau2` 154 of 202 do; `synth_search` 24 of 24. An audit that counts tool *definitions* or assumes a single schema will mislead. The earlier census's "calculator: 16,382" counted
  keyword matches, not usage.
- **Defined vs called:** a calculator-like tool is *defined* in 162/754 rows but *called* in 2/754 (both `get_calculate_investment` market-API calls that end the trajectory with no observation).
- **Finance keywords:** 23/754 user turns, all `toolmind_graphsyn` live-market fetches (stock history, earnings history); not report-based numeric reasoning.
- **Length:** JSON size p50/p90/max = 6.1K / 34K / 434K characters; messages p50/p90/max = 4 / 18 / 47: mostly beyond a 3,072-token window.
- **Verification:** static dialogues, no environment or tests; cannot be re-executed (HANDOFF §13.3).
- **Decision:** accepted 0, rejected all, because the tools are not ours, observations cannot be reproduced, and the domain does not match. Notebook §3.4 re-runs a bounded audit
  (first 8 MB of each shard) so this finding is reproducible; `data.ultradata.use_for_training` is `false`.
- Limits of this evidence: a ≈0.02% prefix sample of file-order data, not a random sample of the 82,760 trajectories.

---

## 6. Teacher top-up: the only generated data

**Gap:** nothing public provides `search_report`/`calculate` trajectories over FinQA reports with real observations. Fino1 has no tool calls; UltraData is out-of-domain.

**Design:** for up to `teacher.max_questions` (500) seeded, clean, unflagged **train** questions, the teacher sees only the question and tool schemas, calls real tools
(observations come from our executor, not the model), and finishes with `FINAL ANSWER:`. Hard request budget (`max_requests` 2,500). Every request and response is appended
to a JSONL cache keyed by the SHA-256 of the full request; reruns replay from cache with zero API calls (tested). No key is stored in code or output.

**Acceptance (programmatic, no LLM judge; `a1/verify_traj.py`):**
every tool call is **re-executed** and must reproduce the stored observation; first call is `search_report`; `calculate` is used; each number in a `calculate` expression is grounded in an
earlier observation, the question, an earlier result, or a small constant set; the final answer carries the marker, equals the program-executed value (percent form allowed), and
is derived from a `calculate` result. Rejection reasons are recorded per question.

**Expected yield:** unknown **[PENDING-KAGGLE]**. §2.3 implies it is bounded by retrieval; the notebook aborts before training if fewer than 100 trajectories verify.
**Known bias:** requiring both tools means no pure-lookup trajectories; the student may over-call `calculate`.
**Disclosed design choice:** FinQA gold answers/programs are used as the verification oracle and for selecting clean questions. Gold text is never inserted into A1 data.

---

## 7. Split allocation

| Use | FinQA train pool (clean, unflagged) | FinQA dev (883) | FinQA test (1,147) | SmolTalk / Fino1 |
|---|---|---|---|---|
| teacher questions (tool layer) | ✔ (seeded subset) | ✘ | ✘ | – |
| Fino1 domain layer | ✔ only if aligned to train | ✘ rejected | ✘ rejected | audited rows |
| B1 | ✔ | ✘ | ✘ | – |
| model selection / A0-vs-A1 evaluation | – | ✔ (seeded subset of 200 by default) | ✘ | – |
| final evaluation | – | – | **sealed**; gated by `FREEZE.json` | – |
| train/val loss split | 5% hash split of assembled A1 examples (by example id) | | | |

Dev is used for iterative decisions only; any decision made on dev results should be recorded before the test is opened.

---

## 8. Provenance and reproducibility

The notebook writes `audit/provenance.json` (FinQA commit and source SHA-256, Fino1 requested/resolved revision and file hash, SmolTalk and student resolved revisions, environment and
package versions), `data/manifest.json` (SHA-256 and counts per file, layer counts, config digest, B1 construction outcomes, leakage statement), and `data/SHA256SUMS`.
Dependency pins (non-torch): transformers 4.57.6, tokenizers 0.22.1, huggingface_hub 0.36.0, peft 0.18.1, datasets 4.4.1, accelerate 1.12.0, openai 1.109.1
(existence and mutual constraints checked against PyPI metadata; **compatibility with Kaggle's preinstalled torch is PENDING-KAGGLE**).

---

## 9. Reconciliation with HANDOFF.md and open risks

**Supersedes in HANDOFF:** §13.4 "Tool layer from UltraData" (rejected), §13.5 census (misleading: counts definitions, one schema assumed), §18 next step (done differently:
the schema was inspected directly instead of keyword censuses). Teacher in `configs/m0.yaml` is `openai/gpt-oss-120b`, differing from HANDOFF's Qwen3-32B; `configs/a1.yaml` follows the repo config.
The model id and any `reasoning_effort` parameter are **unverified** and can be overridden with the `TEACHER_MODEL` secret / `teacher.extra_body`.

| Risk | Status |
|---|---|
| GPT-4o-generated text (Fino1) and OpenAI terms; Fino1 gated | unresolved; keep outputs private |
| Llama-3.1 outputs in `smol-magpie-ultra`: Llama licence naming clause if the adapter is distributed | unresolved; verify before publishing |
| Teacher provider terms for using outputs to train another model (Groq / gpt-oss Apache-2.0) | check provider terms |
| 7.6% FinQA label conflicts (train) | mitigated by exclusion; dev metrics reported both ways |
| Retrieval ceiling (§2.3) limits tool-use accuracy | design limitation, measured |
| Always-both-tools selection bias | disclosed |
| Single seed, 200-question dev subset, 1.5B student | pilot only; not paper-grade |
| FinQA is public and may be in Qwen pretraining | contamination not testable here |
| Kaggle dependency/memory behaviour (fp16 1.5B LoRA at 3,072 tokens) | PENDING-KAGGLE; fallback `micro_batch: 1` |
