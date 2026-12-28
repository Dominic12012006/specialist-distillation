# Results

Measured outputs and the reports built from them. All numbers are on FinQA **development** questions. The sealed test split has never been evaluated.

| Directory | Experiment | Start here |
|---|---|---|
| `A1/` | A0, A1 and B1 on 200 dev questions (18 Dec 2026) | `A1_FINAL_REPORT.md` |
| `B2/` | B2 vs A1 on all 883 dev questions, plus all arms on the 200 (25-26 Dec 2026) | `B2_ANALYSIS.md`, then `B2_FINAL_REPORT.md` |
| `followup/` | All arms on the 883 questions; language core L0-L2 with IFEval and SQuAD (26-27 Dec 2026) | `FOLLOWUP_ANALYSIS.md`, then `FOLLOWUP_REPORT.md` |
| `followup/ablations/` | Ablations X1-X5 on the 883 questions, and the source of the loops (27-28 Dec 2026) | `ABLATION_ANALYSIS.md` |
| `followup/reliability/` | Confidence, typos and quantization of A1 (28 Dec 2026) | `RELIABILITY_ANALYSIS.md` |

**Measured on Kaggle, never edited:** everything in `followup/ablations_results/` and `followup/quant,robust,conf/` (the second download contains the first); everything in `A1/`; in `B2/`: `b2_results.{json,csv}`, `candidate_stats.json`, `cache_audit.json`, `selection_summary.json`, `b2_tokenization_preflight.json`; in `followup/`: see the file list at the end of `FOLLOWUP_ANALYSIS.md`.

**Built offline** by `python3 scripts/build_b2_report.py [--figures]`: `B2/B2_FINAL_REPORT.md`, `b2_audit.json`, `b2_summary.csv`, `b2_comparisons.csv`, `figures/`. For `followup/`, use `scripts/build_followup_report.py`; for `followup/ablations/`, `scripts/build_ablation_report.py`; for `followup/reliability/`, `scripts/build_reliability_report.py`. `B2_ANALYSIS.md`, `FOLLOWUP_ANALYSIS.md`, `ABLATION_ANALYSIS.md` and `RELIABILITY_ANALYSIS.md` are written by hand.

`A1/` was `results/` itself until 26 December 2026; the files were moved unchanged.
