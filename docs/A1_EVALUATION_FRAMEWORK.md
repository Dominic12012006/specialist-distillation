# A1 Evaluation Framework (final)

Authoritative for all future evaluations: `a1/eval_harness.py` (corrected metric, failure taxonomy, few-shot prefix, trace reconstruction),
`a1/experiments.py` (isolated runs, chunked resumable evaluation, collection, analysis), `a1/stats.py`, `a1/report.py`.
The pilot's original outputs are preserved unchanged; the pilot traces were re-scored offline into `runs/a1_corrected/`.

## 1. Arms and run layout
| Arm | Training | Notes |
|---|---|---|
| `A0_zeroshot` | none | base model, tool protocol only |
| `A0_fewshot` | none | 2 verified, tool-executed TRAIN trajectories (different reports) as prompt demonstrations; frozen once chosen (`work/fewshot.json`); excluded from scoring |
| `A1` | LoRA on language core + domain reasoning + verified teacher tool trajectories | seeds 42, 123, 456 |
| `B1_size_matched` | same recipe on human gold-program trajectories, N = number of A1 tool trajectories | 3 seeds |
| `B1_full` | same recipe on all verified gold-program trajectories | 3 seeds |

`runs/<arm>/seed_<n>/` (or `baseline/`): `config.json` (hyper-parameters, dataset SHA-256, protocol digest), `provenance.json`, `train_log.jsonl`, `train_result.json`, `adapter_final/`,
`eval/<preset>/{chunks/, scores.jsonl, traces.jsonl, metrics.json}`, `state/`. A directory is never overwritten: a different configuration raises `RunConflict`. Training-recipe parity across arms is audited from the *recorded* configs (`X.audit_parity`).
Training seeds change LoRA initialisation, dropout and data order; the data build seed (42) is fixed so every arm sees the same question pool and splits.

## 2. Evaluation presets (identical question ids for every arm and seed)
`pilot24` (reproduces the pilot's exact 24 ids **[V]**) ⊂ `dev200` (default) ⊂ `dev883` (all official dev). Seeded hash order (`evaluation.subset_seed: 42`), so the sets are nested and order-independent **[V, tested]**.
Greedy decoding, ≤ 6 turns, ≤ 320 new tokens per turn, real tool execution. The sealed test is never part of any preset.

## 3. Scoring
- Final answer: `answers_match` (unchanged): number rounded to the prediction's own decimals AND within 1% relative; ×1 or ×100 form; yes/no exact. *Strict* requires the `FINAL ANSWER:` marker; *lenient* accepts the last number. *Label-clean* excludes the ≈7.6% of questions whose FinQA answer conflicts with its own program.
- Tool use (reported separately from accuracy): any call, both tools used, search first, call validity, execution success, retrieval operand coverage, **`calc_result_matches_gold_rate` (corrected)**, fully verified trajectory (re-executed, grounded, answer derived from `calculate`, correct), answered rate, mean calls.
- Corrected calculator metric: `calc_result_matches_gold` compares an *unrounded* calculator output with the gold up to the gold's own 5-decimal rounding (×1 / ×100, sign-flip tolerated, yes/no by the `greater` convention). Details: `docs/A1_METRIC_CORRECTION.md`.
- Scores are a pure function of the saved traces (`state_from_trace` ⇒ `score_episode`), so resumed and uninterrupted evaluations are identical **[V, tested]**; evaluation is saved in 50-question chunks and resumes at the first missing chunk.

## 4. Failure taxonomy (`failure_category`; mutually exclusive, exhaustive, counts always sum to n)
Assigned by the first rule that applies:
1. `verified_correct`: strict-correct answer **and** fully verified trajectory.
2. `correct_answer_unverified_trajectory`: strict-correct answer, trajectory not verified (e.g. answered from memory, or the calculation did not produce the answer).
3. `tool_protocol_failure`: malformed call, unknown tool, bad arguments, or a tool execution error.
4. `no_final_answer`: loop / turn limit without an answer.
5. `formatting_failure`: answer correct (lenient) but the marker is missing.
6. `never_called_calculate`: answered wrongly without any `calculate` call (includes answering with no tool at all).
7. `retrieval_failure`: not every gold operand appeared in the search observations.
8. `correct_calculation_wrong_final_answer`: some `calculate` result equals the gold, but the final answer is wrong.
9. `incorrect_operands`: operands were retrieved, but the `calculate` expressions do not contain all gold operands.
10. `incorrect_formula`: operands present, but the set of operations differs from the gold program (or the program uses table aggregation that `calculate` cannot express).
11. `incorrect_calculation`: operands and operation set right, result wrong (grouping / order / precedence).
The taxonomy is **heuristic** (operand and operator comparison against the gold program): for error analysis, not ground truth. The pilot's coarse `category` field is kept unchanged so the original scores stay reproducible.

**Pilot traces under the new taxonomy** (`runs/a1_corrected/`; exact reproduction of the original stored scores was verified first **[V]**):
| Category | A0 | A1 |
|---|---:|---:|
| verified_correct | 0 | 7 |
| correct_answer_unverified_trajectory | 1 | 2 |
| tool_protocol_failure | 0 | 2 |
| no_final_answer | 0 | 1 |
| formatting_failure | 2 | 0 |
| **never_called_calculate** | **21** | 0 |
| retrieval_failure | 0 | 6 |
| incorrect_operands / incorrect_formula / incorrect_calculation | 0 / 0 / 0 | 1 / 4 / 1 |
The pilot's A0 labels ("calculation_wrong 12, retrieval_miss 9") conflated two different things; 21 of 24 A0 questions simply never called `calculate`.

## 5. Statistics (`a1/stats.py`)
- Per arm: mean ± **sample** std (ddof = 1) across training seeds (A0 arms are deterministic single runs); Wilson 95% intervals per run (`metrics.json`).
- Paired comparisons on identical questions, pre-specified family: A0 zero-shot → A1, A0 few-shot → A1, B1 size-matched → A1, B1 full → A1, for `correct_strict` and `trajectory_verified` (8 comparisons).
  1. **Per-seed exact sign tests** (McNemar-exact on discordant pairs) with **Holm correction across the whole family**.
  2. **Paired bootstrap over questions** (10,000 resamples) of the seed-averaged outcome difference. It is conditional on the seeds that ran and does not model seed-to-seed variance; seed spread is reported separately.
- **Evidence label** (`support_label`): "supported" only if ≥ 100 questions, ≥ 3 seeds for each *trained* arm (untrained arms have no training-seed variance), every per-seed Holm-adjusted p < 0.05, and the bootstrap CI excludes 0. Otherwise "not supported" or "not supported (descriptive only)" with the reasons listed. The generated report never writes "outperforms" without meeting this.
- Relative changes are never computed from a zero baseline.

## 6. What this framework does NOT establish
Anything about the sealed test (unopened), generalisation beyond FinQA dev, causal attribution of A1's behaviour to a particular data layer (no layer ablations are in the matrix), or seed variance beyond three seeds.
