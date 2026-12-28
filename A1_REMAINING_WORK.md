> **SUPERSEDED (19 Dec 2026):** the full-scale A1 run has since been executed on Kaggle (results in `results/A1/`), and so have B2 (`results/B2/`), the first follow-up experiments (`results/followup/`) the ablations X1-X5 (`results/followup/ablations/`), and confidence, typos and quantization (`results/followup/reliability/`). Statements below that say the full experiment is "NOT RUN" are out of date. The current status is in `PROJECT_COMPLETION_STATUS.md`.

# A1 Remaining Work (after the final engineering pass)

All CPU-feasible engineering is done and tested (253 tests). What remains is **execution** (GPU / API / Kaggle) and **decisions**. Nothing below was started.
Estimates marked *(est.)* extrapolate from the pilot (training 612 s for 1,301 sequences ≈ 780 tokens/s on a T4; evaluation 36 s A0 / 70 s A1 per 24 questions; teacher 3.88 requests per question, ≈ 995 prompt + 120 completion tokens per request); they are **not measurements at the new scale**.

## A. GPU-only execution tasks (all driven by `notebooks/A1_FINAL_COMPLETE.ipynb`)
| # | Task | Why it cannot be done locally | Estimated GPU time (T4) |
|---|---|---|---|
| G1 | A0 zero-shot and few-shot evaluation, `dev200` | model inference | ≈ 5 + 10 min |
| G2 | A1 training, 3 seeds × 3 epochs | training | ≈ 1.8 h total |
| G3 | B1 size-matched, 3 seeds | training | ≈ 0.3 h total |
| G4 | B1 full, 3 seeds (≈ 2.7 M tokens/epoch) | training | **≈ 8–9 h total** (own session(s)) |
| G5 | Evaluate the 9 trained runs on `dev200` | inference | ≈ 1.5 h total |
| G6 | Optional: `dev883` (all dev) evaluation of the same runs | inference | ≈ 4–5× G5 *(est.)* |
| G7 | Sealed-test evaluation of the frozen selection (once) | inference | ≈ 1–2 h *(est.)* |
| G8 | First on-GPU confirmation of the new code paths: few-shot multi-turn prompts through the real Qwen chat template, chunked evaluation, runner resume | real tokenizer/model | covered by G1–G5; **expect to watch the first cells** |
Total ≈ 12–13 GPU-hours (without G6/G7) across **several** Kaggle sessions; check your weekly quota.

## B. API-dependent tasks
| # | Task | Estimated expenditure |
|---|---|---|
| A1 | Teacher generation for questions 181–500 (the first 180 are replayed free if the pilot output is attached) | ≈ **1,240 requests, ≈ 1.24 M prompt + 0.15 M completion tokens** (measured basis). ≈ **$0.3** at illustrative $0.15 / $0.60 per M tokens [unverified: check your provider]. Hard cap `teacher.max_requests = 2500` |
| A2 | One start-up key validation request | negligible |
| A3 | If the pilot cache is NOT attached | ≈ 1,940 requests (≈ 1.9 M prompt tokens) |
Needs: your `TEACHER_API_KEY`, endpoint (`TEACHER_BASE_URL`) and a model id that exists on that provider (`openai/gpt-oss-120b` unverified on your endpoint).

## C. Decisions and manual steps (need you)
| # | Item | Notes |
|---|---|---|
| D1 | Commit the work | not done (instruction); see `PROJECT_STATUS.md` §7 |
| D2 | Kaggle secrets, Fino1 access for the account behind `HF_TOKEN`, attach the pilot output as an input | one-time |
| D3 | Choose the final arm/seed selection, freeze, and authorise the single sealed-test opening | only after the results are final |
| D4 | **Licensing before sharing any adapter**: Llama-3.1 terms for `smol-magpie-ultra` outputs (possible "Llama" naming clause), GPT-4o terms for Fino1-derived text, teacher-provider terms | unresolved; blocking for release only |
| D5 | Whether to run B1-full seeds 123/456 or accept a single B1-full seed | each is ~3 GPU-hours *(est.)*; the report states the seed count either way |

## D. Remaining limitations (not removable by more engineering)
- Retrieval ceiling: question-as-query top-5 retrieval surfaces all gold operands for ≈ 55% of questions; every arm inherits it.
- B1 contains only questions where one verbatim-question search grounds every operand (selection bias), has no rationale text and no language-core data.
- Failure categories are heuristic; the paired bootstrap is conditional on the seeds that ran; three seeds characterise seed variance only coarsely.
- No layer ablations (language core / domain / tools) are in the matrix; causal attribution to a layer is not possible from these runs.
- FinQA is public and may be in the base model's pretraining data (untestable here).
- Fino1's per-row yield on Kaggle can differ from the local estimate (1,563 accepted) because test-overlap rows and the tokenizer length limit are applied there [PENDING].

## E. Completed in this pass (previously listed as remaining)
Fino1 diagnostic and repair (`docs/A1_FINO1_DECISION.md`); corrected calculator metric and offline re-scoring; failure taxonomy; few-shot A0; evaluation presets; B1 verification, splits and orchestration; multi-seed isolation and resume; statistics and report generator;
teacher request provenance, cache integrity, frozen teacher schema, `Retry-After`, wall-clock budget; tool-description example removed; sealed-access log and multi-adapter freeze; repository organization; final notebook; documentation.

## F. Suggested order
D2 → G8/G1 (watch the first run) → A1 → G2 (+ G5 for A1) → G3 → G4 → decisions D3 → G7 → D4.
