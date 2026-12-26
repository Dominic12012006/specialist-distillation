# Results

Measured outputs and the reports built from them. All numbers are on FinQA **development** questions; the sealed test split has never been opened.

| Directory | Experiment | Start here |
|---|---|---|
| `A1/` | A0, A1 and B1 on 200 dev questions (18 Dec 2026) | `A1_FINAL_REPORT.md` |
| `B2/` | B2 vs A1 on all 883 dev questions, plus all arms on the 200 (25-26 Dec 2026) | `B2_ANALYSIS.md`, then `B2_FINAL_REPORT.md` |

**Measured on Kaggle, never edited:** everything in `A1/`; in `B2/`: `b2_results.{json,csv}`, `candidate_stats.json`, `cache_audit.json`, `selection_summary.json`, `b2_tokenization_preflight.json`.

**Built offline** by `python3 scripts/build_b2_report.py [--figures]`: `B2/B2_FINAL_REPORT.md`, `b2_audit.json`, `b2_summary.csv`, `b2_comparisons.csv`, `figures/`. `B2_ANALYSIS.md` is written by hand.

`A1/` was `results/` itself until 26 December 2026; the files were moved unchanged.
