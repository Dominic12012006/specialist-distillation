import pytest

from a1 import stats as S


def test_mean_std_sample_std():
    assert S.mean_std([1, 2, 3]) == (2.0, 1.0)
    assert S.mean_std([0.5]) == (0.5, None)
    assert S.mean_std([]) == (None, None)
    assert S.mean_std([None, 1.0, 3.0]) == (2.0, 1.4142)


def test_wilson_and_sign_test_known_values():
    lo, hi = S.wilson(5, 10)
    assert lo < 0.5 < hi and S.wilson(0, 0) == (None, None)
    assert S.exact_sign_test(8, 0) == pytest.approx(2 * 0.5 ** 8)      # the pilot's 8-vs-0 -> p = 0.0078
    assert S.exact_sign_test(0, 0) == 1.0
    assert S.exact_sign_test(3, 3) == 1.0


def test_paired_counts():
    a = {"q1": True, "q2": True, "q3": False, "q4": False}
    b = {"q1": True, "q2": False, "q3": True, "q4": False, "extra": True}
    t = S.paired_counts(a, b)
    assert (t["n"], t["both"], t["only_a"], t["only_b"], t["neither"]) == (4, 1, 1, 1, 1)


def test_holm_adjustment():
    adj = S.holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert all(v <= 1 for v in adj.values())


def test_bootstrap_is_deterministic_and_centered():
    a = {f"q{i}": 0.0 for i in range(50)}
    b = {f"q{i}": 1.0 if i < 30 else 0.0 for i in range(50)}
    r1, r2 = S.bootstrap_mean_diff(a, b, 2000, 1), S.bootstrap_mean_diff(a, b, 2000, 1)
    assert r1 == r2 and r1["mean_diff"] == 0.6 and r1["ci_low"] > 0.4
    same = S.bootstrap_mean_diff(a, a, 500, 0)
    assert same["mean_diff"] == 0 and same["ci_low"] == 0 == same["ci_high"]
    assert S.bootstrap_mean_diff({}, {})["mean_diff"] is None


def test_support_label_is_conservative():
    boot = {"ci_low": 0.2, "ci_high": 0.6, "mean_diff": 0.4}
    label, reasons = S.support_label(24, 3, 3, [0.001] * 3, boot)
    assert label.startswith("not supported") and any("descriptive only" in r for r in reasons)
    label, reasons = S.support_label(200, 1, 3, [0.001], boot)
    assert label == "not supported" and any("fewer than 3" in r for r in reasons)
    label, _ = S.support_label(200, 3, 3, [0.001, 0.2, 0.001], boot)
    assert label == "not supported"                                   # one seed not significant
    label, _ = S.support_label(200, 3, 3, [0.001] * 3, {"ci_low": -0.1, "ci_high": 0.5, "mean_diff": 0.2})
    assert label == "not supported"                                   # CI includes 0
    label, _ = S.support_label(200, 3, 3, [0.001] * 3, boot)
    assert label.startswith("supported")


def test_relative_change_never_divides_by_zero():
    assert S.relative_change(0, 0.3) is None and S.relative_change(None, 1) is None
    assert S.relative_change(0.04, 0.4) == 9.0


def _flags(n, correct):
    return {f"q{i}": i in correct for i in range(n)}


def test_compare_arms_and_family_correction():
    a = {"baseline": _flags(200, set(range(20)))}
    b = {str(s): _flags(200, set(range(20, 120))) for s in (42, 123, 456)}
    comparison = S.compare_arms(a, b, "A0", "A1", "correct_strict", n_boot=500, trained_a=False)
    assert comparison["n_questions"] == 200 and len(comparison["per_seed"]) == 3
    assert comparison["seed_averaged_difference_b_minus_a"]["mean_diff"] == 0.4
    out = S.apply_family_correction([comparison])
    assert out[0]["evidence"]["label"].startswith("supported")
    assert all("p_holm_family" in r for r in out[0]["per_seed"])


def test_family_correction_with_small_n_is_descriptive():
    a, b = {"baseline": _flags(24, {0})}, {"42": _flags(24, set(range(9)))}
    out = S.apply_family_correction([S.compare_arms(a, b, "A0", "A1", "m", n_boot=200, trained_a=False)])
    assert out[0]["evidence"]["label"] == "not supported (descriptive only)"


def test_untrained_arm_does_not_trigger_the_seed_criterion_but_trained_arms_do():
    boot = {"ci_low": 0.2, "ci_high": 0.6, "mean_diff": 0.4}
    assert S.support_label(200, 1, 3, [0.001] * 3, boot, trained_a=False)[0].startswith("supported")
    label, reasons = S.support_label(200, 3, 2, [0.001] * 3, boot, trained_a=True, trained_b=True)
    assert label == "not supported" and any("fewer than 3" in r for r in reasons)
    label, _ = S.support_label(200, 1, 1, [0.001], boot, trained_a=False, trained_b=True)
    assert label == "not supported"      # the trained arm has a single seed
