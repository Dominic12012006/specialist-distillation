"""Statistics for the A1 experiment matrix (pure Python; no numpy).

Design principles
-----------------
* Per-question outcomes are binary (correct / not). Questions are the unit of analysis; the evaluation
  question set is IDENTICAL for every arm and seed, so comparisons are paired.
* Training randomness is captured by running multiple training seeds. With few seeds (3) the seed-level
  spread is reported descriptively; no significance claim is made from three seeds alone.
* Two complementary comparisons are reported for every pair of arms:
    1. per-seed exact paired sign tests (McNemar-exact) with Holm correction across the pre-specified
       comparison family, and
    2. a paired bootstrap over QUESTIONS of the seed-averaged outcome difference (conditional on the seeds
       that were run: it does not model seed-to-seed variance).
* ``supported`` is a deliberately conservative label (see ``support_label``); small samples are flagged.
"""

import math
import random
from math import comb


def mean_std(values):
    values = [v for v in values if v is not None]
    n = len(values)
    if n == 0:
        return None, None
    mean = sum(values) / n
    if n < 2:
        return round(mean, 4), None
    var = sum((v - mean) ** 2 for v in values) / (n - 1)  # sample std (ddof=1)
    return round(mean, 4), round(math.sqrt(var), 4)


def wilson(successes, n, z=1.96):
    if n == 0:
        return None, None
    p = successes / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(centre - half, 4), round(centre + half, 4)


def exact_sign_test(only_a, only_b):
    """Two-sided exact binomial test on discordant pairs."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_counts(flags_a, flags_b):
    """flags_*: {question_id: bool}. Returns the 2x2 paired table over the common ids."""
    ids = sorted(set(flags_a) & set(flags_b))
    both = sum(flags_a[i] and flags_b[i] for i in ids)
    only_a = sum(flags_a[i] and not flags_b[i] for i in ids)
    only_b = sum(flags_b[i] and not flags_a[i] for i in ids)
    neither = len(ids) - both - only_a - only_b
    return {"n": len(ids), "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "p_sign": round(exact_sign_test(only_a, only_b), 6)}


def holm_adjust(pvalues):
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = round(running, 6)
    return adjusted


def bootstrap_mean_diff(values_a, values_b, n_boot=10000, seed=0, alpha=0.05):
    """Paired bootstrap over questions. values_*: {question_id: float in [0,1]} (seed-averaged)."""
    ids = sorted(set(values_a) & set(values_b))
    if not ids:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None}
    diffs = [values_b[i] - values_a[i] for i in ids]
    rng = random.Random(seed)
    n = len(diffs)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    low, high = boots[int(alpha / 2 * n_boot)], boots[int((1 - alpha / 2) * n_boot) - 1]
    return {"n": n, "mean_diff": round(sum(diffs) / n, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def seed_average(per_seed_flags):
    """[{qid: bool}, ...] (one per seed) -> {qid: mean over seeds}."""
    ids = set.intersection(*[set(f) for f in per_seed_flags]) if per_seed_flags else set()
    return {i: sum(float(f[i]) for f in per_seed_flags) / len(per_seed_flags) for i in ids}


def support_label(n_questions, n_seeds_a, n_seeds_b, holm_p_by_seed, bootstrap, trained_a=True, trained_b=True):
    """Conservative evidence label. Returns (label, reasons).

    The seed-count criterion applies only to TRAINED arms: an untrained arm (A0) is a deterministic single run
    and has no training-seed variance to characterise.
    """
    reasons = []
    if n_questions < 100:
        reasons.append(f"only {n_questions} questions (<100): descriptive only")
    trained_counts = [n for n, t in ((n_seeds_a, trained_a), (n_seeds_b, trained_b)) if t]
    if trained_counts and min(trained_counts) < 3:
        reasons.append("fewer than 3 training seeds for at least one trained arm")
    if not holm_p_by_seed:
        reasons.append("no per-seed tests available")
    elif not all(p < 0.05 for p in holm_p_by_seed):
        reasons.append("not every seed's Holm-adjusted sign test is significant at 0.05")
    if bootstrap["ci_low"] is None or not (bootstrap["ci_low"] > 0 or bootstrap["ci_high"] < 0):
        reasons.append("bootstrap CI of the seed-averaged difference includes 0")
    if reasons:
        return "not supported (descriptive only)" if n_questions < 100 else "not supported", reasons
    direction = "second arm better" if bootstrap["mean_diff"] > 0 else "first arm better"
    return f"supported ({direction})", ["all conservative criteria met (>=100 questions, >=3 seeds, all per-seed Holm p<0.05, bootstrap CI excludes 0)"]


def compare_arms(flags_a, flags_b, name_a, name_b, metric, n_boot=10000, seed=0, trained_a=True, trained_b=True):
    """flags_*: {seed_label: {qid: bool}} for one metric. Arms with one run use a single key.

    Seeds are matched by position in sorted order only for the per-seed table; the seed-averaged bootstrap
    does not depend on any pairing of seeds.
    """
    seeds_a, seeds_b = sorted(flags_a, key=str), sorted(flags_b, key=str)
    per_seed = []
    for i in range(max(len(seeds_a), len(seeds_b))):
        sa, sb = seeds_a[min(i, len(seeds_a) - 1)], seeds_b[min(i, len(seeds_b) - 1)]
        row = paired_counts(flags_a[sa], flags_b[sb])
        row.update(seed_a=sa, seed_b=sb)
        per_seed.append(row)
    adj = holm_adjust({f"{r['seed_a']}|{r['seed_b']}": r["p_sign"] for r in per_seed})
    for r in per_seed:
        r["p_holm_within_comparison"] = adj[f"{r['seed_a']}|{r['seed_b']}"]
    avg_a = seed_average([flags_a[s] for s in seeds_a])
    avg_b = seed_average([flags_b[s] for s in seeds_b])
    boot = bootstrap_mean_diff(avg_a, avg_b, n_boot, seed)
    acc_a = [sum(f.values()) / len(f) for f in flags_a.values()]
    acc_b = [sum(f.values()) / len(f) for f in flags_b.values()]
    return {"metric": metric, "arm_a": name_a, "arm_b": name_b, "n_questions": boot["n"],
            "accuracy_a_mean_std": mean_std(acc_a), "accuracy_b_mean_std": mean_std(acc_b),
            "seed_averaged_difference_b_minus_a": boot, "per_seed": per_seed,
            "n_seeds": {"a": len(seeds_a), "b": len(seeds_b)}, "trained": {"a": trained_a, "b": trained_b}}


def apply_family_correction(comparisons):
    """Holm-adjust the per-seed p-values across the WHOLE pre-specified comparison family and attach labels."""
    family = {}
    for ci, c in enumerate(comparisons):
        for ri, r in enumerate(c["per_seed"]):
            family[f"{ci}:{ri}"] = r["p_sign"]
    adjusted = holm_adjust(family)
    for ci, c in enumerate(comparisons):
        for ri, r in enumerate(c["per_seed"]):
            r["p_holm_family"] = adjusted[f"{ci}:{ri}"]
        label, reasons = support_label(c["n_questions"], c["n_seeds"]["a"], c["n_seeds"]["b"],
                                       [r["p_holm_family"] for r in c["per_seed"]],
                                       c["seed_averaged_difference_b_minus_a"],
                                       c.get("trained", {}).get("a", True), c.get("trained", {}).get("b", True))
        c["evidence"] = {"label": label, "reasons": reasons}
    return comparisons


def relative_change(base, new):
    """Relative change, or None when the base is 0 (undefined, never reported as infinity)."""
    if base in (None, 0) or new is None:
        return None
    return round((new - base) / base, 4)
