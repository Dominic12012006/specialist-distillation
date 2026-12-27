# runs/ : experiment outputs (never source code)

Everything here is OUTPUT. Source code lives in `a1/`, `domain/`, `scripts/`, `configs/`, `notebooks/`.
Outputs are git-ignored except these README files. Originals are never edited in place; corrected or derived results
live in their own directories.

| Directory | Status | Contents |
|---|---|---|
| `a1_pilot/` | **ORIGINAL Kaggle pilot outputs (smoke scale), untouched** | `a1_work/` (datasets, teacher cache, adapter, eval), `a1_project/` (code as executed), `a1_artifacts_shareable.zip`. SHA-256 of 17 key files in `audit_results/original_artifact_hashes.txt` |
| `a1_pilot_shareable/` | extracted copy of the pilot's shareable bundle (untouched) | audits, eval, figures, adapter |
| `a0_pilot/` | pointer | the pilot's A0 results are `a1_pilot/a1_work/eval/A0_*` (original) |
| `a1_corrected/` | derived, offline | the pilot A0/A1 traces re-scored with the corrected harness + new failure taxonomy (`scripts/rescore_a1_traces.py`) |
| `a0_fewshot/`, `a1_full/`, `b1_size_matched/`, `b1_full/` | **RUN on Kaggle; per-run files not downloaded** | aggregate results are in `results/A1/`; download the `a1_final/runs/` output here |
| `b2/` (not created) | **RUN on Kaggle; per-run files not downloaded** | aggregate results are in `results/B2/`; the files worth downloading are listed in `docs/B2_EXECUTION_NOTES.md` |
| `followup/` (not created) | **PARTLY RUN on Kaggle; per-run files not downloaded** | aggregate results are in `results/followup/`; download `followup_results.zip` here |

Final-notebook layout (after you download its output): `<arm>/seed_<n>/{config.json,provenance.json,adapter_final/,train_log.jsonl,train_result.json,eval/<preset>/...}`
and `<arm>/baseline/` for the untrained A0 arms. Every (arm, seed) is isolated; a run directory is never overwritten.
