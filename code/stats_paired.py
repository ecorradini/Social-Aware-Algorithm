"""Paired uncertainty quantification for the cascade experiments.

All headline comparisons reuse the *same* disruption realizations across methods, so the
per-realization outcomes are paired. This module provides paired-difference bootstrap
confidence intervals, paired sign-flip permutation tests, and a paired TOST equivalence
test (for the "method A matches method B" claims), plus an interpolated critical-threshold
estimator with a bootstrap interval. Everything is deterministic under a fixed seed.
"""
import numpy as np
from scipy import stats

SEED = 20240614


def mean_ci(x, n_boot=10000, alpha=0.05, seed=SEED):
    """Bootstrap 95% CI for the mean of a single sample (percentile method)."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    n = len(x)
    if n == 0:
        return 0.0, (0.0, 0.0)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = x[idx].mean(axis=1)
    return float(x.mean()), (float(np.percentile(bs, 100 * alpha / 2)),
                             float(np.percentile(bs, 100 * (1 - alpha / 2))))


def paired_bootstrap_ci(a, b, n_boot=10000, alpha=0.05, seed=SEED):
    """Bootstrap CI for the paired mean difference (a - b), resampling realizations.

    Returns (mean_diff, (lo, hi)). CI excluding 0 => significant paired difference.
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    n = len(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bs = d[idx].mean(axis=1)
    return float(d.mean()), (float(np.percentile(bs, 100 * alpha / 2)),
                             float(np.percentile(bs, 100 * (1 - alpha / 2))))


def paired_permutation_p(a, b, n_perm=20000, seed=SEED):
    """Two-sided paired sign-flip permutation test on the mean difference (a - b)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    n = len(d)
    obs = abs(d.mean())
    if obs == 0 or np.allclose(d, 0):
        return 1.0
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, n))
    null = np.abs((signs * d).mean(axis=1))
    return float((np.sum(null >= obs - 1e-15) + 1) / (n_perm + 1))


def tost_equivalence(a, b, margin, alpha=0.05):
    """Paired TOST equivalence test: is |mean(a-b)| < margin?

    Returns dict with the paired mean difference, the (1-2*alpha) CI used for the TOST
    decision, the TOST p-value (max of the two one-sided t-tests), and the equivalence
    verdict. Equivalent iff the (1-2*alpha) CI lies entirely within (-margin, margin).
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    n = len(d)
    md = float(d.mean())
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 0 else 0.0
    df = n - 1
    if se == 0:
        equiv = abs(md) < margin
        return dict(diff=md, ci=(md, md), p_tost=0.0 if equiv else 1.0, equivalent=bool(equiv))
    t_lo = (md + margin) / se        # H0: md <= -margin
    t_hi = (md - margin) / se        # H0: md >=  margin
    p_lo = 1.0 - stats.t.cdf(t_lo, df)
    p_hi = stats.t.cdf(t_hi, df)
    p_tost = float(max(p_lo, p_hi))
    tcrit = stats.t.ppf(1 - alpha, df)   # (1-2alpha) two-sided CI = 90% for alpha=.05
    lo, hi = md - tcrit * se, md + tcrit * se
    equiv = (lo > -margin) and (hi < margin)
    return dict(diff=md, ci=(float(lo), float(hi)), p_tost=p_tost, equivalent=bool(equiv))


def compare(a, b, margin=0.03, seed=SEED):
    """One-call paired summary of A vs B on paired per-realization metrics.

    Returns means, paired difference + bootstrap CI, paired permutation p, and TOST verdict.
    """
    a = np.asarray(a, float); b = np.asarray(b, float)
    diff, ci = paired_bootstrap_ci(a, b, seed=seed)
    p = paired_permutation_p(a, b, seed=seed)
    tost = tost_equivalence(a, b, margin)
    return dict(mean_a=float(a.mean()), mean_b=float(b.mean()),
                diff=diff, diff_ci=ci, perm_p=p,
                tost_equivalent=tost["equivalent"], tost_p=tost["p_tost"], tost_ci=tost["ci"],
                significant=(ci[0] > 0 or ci[1] < 0))


def interp_threshold(ps, curves, threshold, n_boot=5000, alpha=0.05, seed=SEED,
                     rising=True):
    """Estimate the critical attack size p_c where the mean cascade curve crosses
    `threshold`, by linear interpolation between grid points, with a bootstrap CI over
    trials.

    ps      : 1-D grid of attack fractions (len P).
    curves  : array (n_trials, P) of the metric at each grid point (paired across p).
    rising  : True if the metric increases with p (e.g. cascade size crossing up).
    Returns (pc, (lo, hi)); pc is np.nan if the mean curve never crosses.
    """
    ps = np.asarray(ps, float)
    curves = np.asarray(curves, float)
    if curves.ndim == 1:
        curves = curves[None, :]

    def _cross(mean_curve):
        y = mean_curve if rising else mean_curve[::-1]
        xg = ps if rising else ps[::-1]
        for i in range(len(y) - 1):
            y0, y1 = y[i], y[i + 1]
            if (y0 < threshold <= y1) or (y0 >= threshold > y1):
                if y1 == y0:
                    return float(xg[i])
                return float(xg[i] + (threshold - y0) * (xg[i + 1] - xg[i]) / (y1 - y0))
        return np.nan

    pc = _cross(curves.mean(axis=0))
    n = curves.shape[0]
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = _cross(curves[idx].mean(axis=0))
        if not np.isnan(val):
            boot.append(val)
    if boot:
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    else:
        lo = hi = np.nan
    return (float(pc) if not np.isnan(pc) else np.nan), (float(lo), float(hi))


def gini(x, eps=1e-12):
    """Gini coefficient of a non-negative score vector (concentration diagnostic)."""
    x = np.sort(np.asarray(x, float))
    x = np.clip(x, 0, None)
    n = len(x)
    if n == 0 or x.sum() < eps:
        return 0.0
    cum = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cum) / cum[-1]) / n)


def entropy(x, eps=1e-12):
    """Shannon entropy (nats) of a score vector normalized to a distribution."""
    x = np.clip(np.asarray(x, float), 0, None)
    s = x.sum()
    if s < eps:
        return 0.0
    p = x / s
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    base = rng.normal(0.5, 0.1, 50)
    a = base + rng.normal(0, 0.01, 50)          # nearly identical (paired)
    b = base + rng.normal(0, 0.01, 50)
    c = base + 0.1 + rng.normal(0, 0.01, 50)     # clearly different
    print("A vs B (should be equivalent):", compare(a, b))
    print("A vs C (should be significant):", compare(a, c))
