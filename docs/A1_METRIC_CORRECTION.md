# A1 Metric Correction: `calc_result_matches_gold_rate`

Scope: an **offline evaluation-harness correction**. Model predictions, datasets, training, prompts, the verifier and the answer-matching standard are unchanged. No training, API call, or test-split access took place. All original Kaggle artifacts are preserved untouched.

## 1. The defect
`score_episode` decided whether a `calculate` result "matched gold" with
`answers_match(str(value), gold)`. `answers_match` is the standard for a **final answer written by a model**: it accepts a prediction that equals the gold **rounded to the prediction's own number of decimals**. A calculator result is not a rounded display value; `str(14.13636364)` has 8 decimals, so the rule demanded agreement to ~5e-9 with a gold value that FinQA stores only to **5 decimals** (`answer_verifier.execute_program` does `round(result, 5)`). Correct calculations such as 14.13636364 vs 0.14136 (×100 form 14.136) were therefore rejected.

A second, latent defect: for yes/no gold the original rule returned `True` for **any** successful calculation. No yes/no question was in the 24-question subset, so it did not affect the reported numbers.

Effect: the secondary metric `calc_result_matches_gold_rate` was understated. The primary accuracy metrics, the tool-use metrics other than this one, the error taxonomy and the paired tests do **not** use it to decide anything except the `calculation_wrong` vs `final_answer_mismatch` split, which turned out unaffected here (see §4).

## 2. Corrected definition (`a1.eval_harness.calc_result_matches_gold`)
For a numeric gold `g` (FinQA `exe_ans`) and a calculator result `v`:
`v` matches iff, for scale `s ∈ {1, 100}` (FinQA stores ratios as fractions and answers as percents), `|v − g·s| ≤ 0.5·10⁻⁵·s + 10⁻⁹·|g·s| + 10⁻¹²`, or the same for `−v`.
- **Why 5 decimals:** the project executor rounds results to 5 decimals, so the gold carries ±5e-6 of rounding. The tolerance is exactly that, and is **tighter** than the verifier's own `numeric_tolerance` of 1e-4, so nothing the verifier rejects is accepted.
- **10⁻⁹ relative slack:** `calculate` observations are formatted to 10 significant digits.
- **Sign-flip leniency** and the ×100 form are preserved from the original rule (they are not part of the defect).
- **yes/no gold:** follows the project's `greater` convention used in B1 construction (`a − b`; positive ⇒ "yes", otherwise "no").
- Non-numeric, boolean, NaN/inf values and unparseable gold are rejected.
`answers_match` (the final-answer standard) is **unchanged**.

## 3. How the existing traces were re-scored (offline)
`scripts/rescore_a1_traces.py` rebuilds each episode from the saved traces (`a1.eval_harness.state_from_trace`) and re-scores. Before applying the correction it proves the reconstruction is faithful: re-scoring with the **original rule** reproduces **all 48 stored per-question score records and both aggregate metric files exactly** (0 mismatches). Only then is the corrected rule applied. Re-running the script gives byte-identical output.

Outputs (separate from the originals): `audit_results/corrected_eval/`
`A0_scores_corrected.jsonl`, `A1_scores_corrected.jsonl`, `A0_metrics_corrected.json`, `A1_metrics_corrected.json` (each records the SHA-256 of the original metrics, scores and traces it was derived from), `metrics_dev_corrected.csv`, `paired_comparison_corrected.json`, `correction_diff.json`.

## 4. Original vs corrected (24 dev questions, same traces)
| Metric | A0 original | A0 corrected | A1 original | A1 corrected |
|---|---:|---:|---:|---:|
| `calc_result_matches_gold_rate` | 0.0 (0/24) | 0.0 (0/24) | 0.125 (3/24) | **0.3333 (8/24)** |
| all accuracy metrics (strict/lenient, all/clean) | | unchanged | | unchanged |
| all other tool-use metrics | | unchanged | | unchanged |
| error taxonomy | | unchanged | | unchanged |
| paired sign tests (strict accuracy p=0.0078; verified trajectories p=0.0156) | | unchanged | | unchanged |

- Exactly **one** reported number changes. Five A1 questions flip from "no calculation match" to "match"; all five were already counted correct, so no `category` changed.
- The ninth correct A1 question (`AES/2016/page_185.pdf-2`) correctly stays a non-match: the model computed `0.000158` (an unrelated calculation) and then stated the right answer; it is also correctly "not verified".
- New descriptive pairing (corrected rule): calculate result matches gold: A1 only 8, A0 only 0, p = 0.0078 (exact sign test). It overlaps heavily with the accuracy result and adds no independent evidence.
- Original files remain the record of what the run reported: `runs/a1_pilot/a1_work/eval/*` and the bundle zip. The earlier statement "0.125 → 0.333 (post-hoc)" in the completion report is now formalized and reproducible.

## 5. What did and did not change in the repository
Changed: `a1/eval_harness.py` (new `calc_result_matches_gold`, injectable `calc_matcher`, `state_from_trace`), the generated notebook `notebooks/A1_complete_kaggle.ipynb` (regenerated so its embedded harness matches), and tests (`tests/pipeline/test_calc_metric.py`, 32 tests: the original defect, boundaries of the tolerance, ×100/percent form, sign, large values, yes/no, invalid inputs, legacy reproducibility, and trace-reconstruction equivalence). **Not changed:** `answers_match`, the verifier, prompts, tool schemas, datasets, config, training code, the adapter, or any file under the extracted outputs.

Note for future runs: the Kaggle notebook that produced these outputs embedded the *old* harness. A new run will report the corrected metric directly; do not compare its `calc_result_matches_gold_rate` with the original value without this correction.


## 6. Addendum (final engineering pass)
- The corrected `calc_result_matches_gold` is the only calculator-matching path in the harness; the final notebook embeds it, runs regression assertions on it (Section 5) and re-scores nothing with the old rule. The legacy rule survives only inside tests and `scripts/rescore_a1_traces.py`, solely to prove that trace reconstruction reproduces the original stored scores.
- The pilot traces were re-scored again with the new 11-category failure taxonomy into `runs/a1_corrected/` (A1 `calc_result_matches_gold_rate` 0.125 → 0.3333 unchanged; the taxonomy shows A0's failures are 21 × `never_called_calculate`). See `docs/A1_EVALUATION_FRAMEWORK.md` §4.
- Original outputs moved (not modified) to `runs/a1_pilot/a1_work/eval/` (hashes verified).
