from a1 import experiments as X
from a1.report import render_final_report
from tests.pipeline.test_experiments import write_run


def build(tmp_path, n=24, seeds=(42,), arms=("A0_zeroshot", "A1")):
    ids = [f"q{i}" for i in range(n)]
    for arm in arms:
        if X.ARMS[arm]["trained"]:
            for s in seeds:
                write_run(tmp_path, arm, s, set(ids[: n // 2]), ids)
        else:
            write_run(tmp_path, arm, None, set(ids[:1]), ids)
    return X.analyze(X.collect_results(tmp_path, "dev200"), n_boot=200)


def test_report_marks_missing_arms_and_uses_cautious_evidence_wording(tmp_path):
    analysis = build(tmp_path)
    text = render_final_report(analysis, {"preset": "dev200", "seeds_requested": [42, 123, 456], "sealed_status": "unopened"})
    assert "NOT RUN:** A0_fewshot, B1_size_matched, B1_full" in text
    assert "not supported (descriptive only)" in text and "Evaluation size (24) is below 100" in text
    assert "outperforms" not in text.lower() and "significantly better" not in text.lower()
    assert "fewer than 3 seeds" in text or "fewer than 3 training seeds" in text
    assert "NOT opened" in text


def test_report_states_support_only_when_all_criteria_hold(tmp_path):
    analysis = build(tmp_path, n=150, seeds=(42, 123, 456))
    text = render_final_report(analysis, {"preset": "dev200", "seeds_requested": [42, 123, 456]})
    assert "Evidence: supported" in text
    assert "mean ± sample std" in text and "| accuracy, strict format (all dev) |" in text
    assert "## 4. Failure taxonomy" in text and "verified_correct" in text


def test_report_with_no_results_does_not_fabricate(tmp_path):
    text = render_final_report(X.analyze({}), {"preset": "dev200"})
    assert "No completed evaluations found." in text and "No comparison could be computed" in text
    assert "NOT RUN:** A0_zeroshot, A0_fewshot, A1, B1_size_matched, B1_full" in text
