"""Participant-level inference on paired differences."""
import numpy as np


def sign_flip(d, exact_up_to=24, draws=100000, rng=None):
    """Two-sided sign-flip test of mean(d) = 0. Exact for up to ``exact_up_to`` values."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return np.nan
    obs = abs(d.sum())
    tol = 1e-12 * max(1.0, np.abs(d).sum())
    if obs <= tol:
        return 1.0
    if n <= exact_up_to:
        def sums(v):
            s = np.zeros(1)
            for a in v:
                s = np.concatenate([s + a, s - a])
            return s
        a, b = sums(d[: n // 2]), np.sort(sums(d[n // 2:]))
        hits = 0
        for v in a:                       # count |v + b| >= obs
            hits += len(b) - np.searchsorted(b, obs - v - tol, "left") + np.searchsorted(b, -obs - v + tol, "right")
        return float(hits / (len(a) * len(b)))
    rng = np.random.default_rng(rng)
    s = np.abs((rng.choice([-1.0, 1.0], size=(draws, n)) * d).sum(1))
    return float((1 + (s >= obs - tol).sum()) / (1 + draws))


def bootstrap_ci(d, stat=np.mean, draws=10000, level=0.95, rng=None):
    """Percentile interval for ``stat`` over participants."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(rng)
    idx = rng.integers(0, len(d), size=(draws, len(d)))
    values = stat(d[idx], axis=1)
    lo, hi = np.quantile(values, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def holm(p):
    """Holm-adjusted p values, in the order given."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


def summarise(d, rng=None):
    d = np.asarray(d, float)
    lo, hi = bootstrap_ci(d, rng=rng)
    return {"n": int(np.isfinite(d).sum()), "mean": float(np.nanmean(d)), "median": float(np.nanmedian(d)),
            "ci_low": lo, "ci_high": hi, "p_sign_flip": sign_flip(d, rng=rng),
            "n_positive": int((d > 0).sum())}
