"""Per-night Kramers-Moyal fits on a 1-D readout, following Liu et al.'s stated settings.

Drift: 28 bins over the 1st-99th percentile, >= 18 samples per bin, weighted least
squares of D1 = rho(-psi^3 + mu psi + h), with OU (linear drift) as the nested baseline.
Diffusion: residuals delta = dpsi - D1 dt, 16 bins, >= 40 per bin, >= 5 valid bins,
D2 = max(eps, d0 + d1 psi + d2 psi^2), nested F-test of the quadratic term.
Jumps: z = delta / sqrt(2 D2 dt); |z| > 3 count per hour, Gaussian + asymmetric-Laplace
mixture weight pi, and an unwhitened |dpsi| > 3 SD rate. Potentials: drift potential U
and the Ito effective potential V_eff = ln D2 - int D1/D2. Density closure: R^2 between
V_eff and the empirical -ln p over the drift bins. dt is in seconds.
"""
import numpy as np
from scipy import optimize, stats

EPS = 1e-12


def _binned(x, y, nb, nmin, lo, hi):
    e = np.linspace(lo, hi, nb + 1)
    k = np.clip(np.digitize(x, e) - 1, 0, nb - 1)
    inr = (x >= lo) & (x <= hi)
    c, m, v, n = [], [], [], []
    for b in range(nb):
        s = inr & (k == b)
        if s.sum() >= nmin:
            c.append(0.5 * (e[b] + e[b + 1]))
            m.append(y[s].mean())
            v.append(y[s].var(ddof=1) / s.sum())
            n.append(s.sum())
    return np.array(c), np.array(m), np.array(v), np.array(n)


def _wls(X, y, w):
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    rss = float(((y - X @ beta) ** 2 * w).sum())
    return beta, rss


def _ftest(rss0, rss1, p0, p1, n):
    if n <= p1 or rss1 <= 0:
        return np.nan
    F = ((rss0 - rss1) / (p1 - p0)) / (rss1 / (n - p1))
    return float(stats.f.sf(F, p1 - p0, n - p1))


def _mixture_pi(z):
    """MLE of (1-pi) N(0, s^2) + pi AsymLaplace(b+, b-) on whitened residuals."""
    z = z[np.isfinite(z)]

    def nll(p):
        pi = 0.5 / (1 + np.exp(-p[0]))  # jump weight capped at 0.5
        s = np.exp(p[1])
        bp, bm = s * (1 + np.exp(p[2])), s * (1 + np.exp(p[3]))  # tails at least as wide as the core
        g = stats.norm.pdf(z, 0, s)
        lap = np.where(z >= 0, np.exp(-np.clip(z, 0, None) / bp), np.exp(np.clip(z, None, 0) / bm)) / (bp + bm)
        return -np.log((1 - pi) * g + pi * lap + 1e-300).sum()

    r = optimize.minimize(nll, [-4.0, 0.0, 0.0, 0.0], method="Nelder-Mead",
                          options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4})
    return float(0.5 / (1 + np.exp(-r.x[0])))


def fit_night(psi, dt=5.0, lag=1):
    """psi: 1-D readout sampled every dt seconds (NaN allowed). Returns a flat dict."""
    psi = np.asarray(psi, float)
    x, x1 = psi[:-lag], psi[lag:]
    ok = np.isfinite(x) & np.isfinite(x1)
    x, dx = x[ok], (x1 - x)[ok]
    tau = dt * lag
    out = {"lag": lag, "n_pairs": int(ok.sum())}
    if len(x) < 500:
        return out
    lo, hi = np.percentile(x, [1, 99])
    # drift
    c, m, v, n = _binned(x, dx / tau, 28, 18, lo, hi)
    if len(c) < 6:
        return out
    w = 1 / np.maximum(v, EPS)
    X3 = np.c_[np.ones_like(c), c, c ** 3]
    b3, rss3 = _wls(X3, m, w)
    b1, rss1 = _wls(X3[:, :2], m, w)
    rho = -b3[2]
    out.update(drift_c0=b3[0], drift_c1=b3[1], drift_c3=b3[2], rho=rho,
               mu=b3[1] / rho if rho != 0 else np.nan, h=b3[0] / rho if rho != 0 else np.nan,
               drift_p_cubic=_ftest(rss1, rss3, 2, 3, len(c)), ou_slope=b1[1],
               relax_time_s=-1 / b1[1] if b1[1] < 0 else np.nan)
    D1 = lambda s: b3[0] + b3[1] * s + b3[2] * s ** 3  # noqa: E731
    # diffusion on drift-corrected residuals
    delta = dx - D1(x) * tau
    c2, m2, v2, n2 = _binned(x, delta ** 2 / (2 * tau), 16, 40, lo, hi)
    out["n_diff_bins"] = len(c2)
    if len(c2) < 5:
        return out
    w2 = 1 / np.maximum(v2, EPS)
    Xq = np.c_[np.ones_like(c2), c2, c2 ** 2]
    bq, rssq = _wls(Xq, m2, w2)
    bc, rssc = _wls(Xq[:, :1], m2, w2)
    out.update(d0=bq[0], d1=bq[1], d2=bq[2], diff_p_quadratic=_ftest(rssc, rssq, 1, 3, len(c2)),
               D2_const=bc[0])
    D2 = lambda s: np.maximum(EPS, bq[0] + bq[1] * s + bq[2] * s ** 2)  # noqa: E731
    # higher moments for the jump check (Pawula ratio M4 / 3 M2^2 on residuals)
    m2r, m4r = (delta ** 2).mean(), (delta ** 4).mean()
    out["kurtosis_ratio"] = m4r / (3 * m2r ** 2)
    # jumps
    z = delta / np.sqrt(2 * D2(x) * tau)
    hours = len(x) * dt / 3600  # wall-clock hours covered by the (overlapping) pairs
    out["jump_rate_thr_per_h"] = float((np.abs(z) > 3).sum() / hours)
    out["pi_mix"] = _mixture_pi(z)
    out["jump_rate_mix_per_h"] = out["pi_mix"] * 3600 / tau
    out["jump_rate_abs_per_h"] = float((np.abs(dx - dx.mean()) > 3 * dx.std()).sum() / hours)
    # potentials on a fine grid over the 1-99 % range
    g = np.linspace(lo, hi, 400)
    U = -np.cumsum(D1(g)) * (g[1] - g[0])
    V = np.log(D2(g)) - np.cumsum(D1(g) / D2(g)) * (g[1] - g[0])
    for name, P in (("U", U), ("Veff", V)):
        P = P - P.min()
        out[f"well_depth_{name}"] = float(min(P[0], P[-1]))
        # barrier between two interior minima, if present
        mins = [i for i in range(1, len(g) - 1) if P[i] < P[i - 1] and P[i] <= P[i + 1]]
        if len(mins) >= 2:
            a, b = mins[0], mins[-1]
            out[f"barrier_{name}"] = float(P[a:b + 1].max() - max(P[a], P[b]))
            out[f"n_wells_{name}"] = len(mins)
        else:
            out[f"barrier_{name}"] = 0.0
            out[f"n_wells_{name}"] = len(mins)
    # density closure: empirical -ln p vs V_eff on the drift bins
    hist, e = np.histogram(x, bins=28, range=(lo, hi), density=True)
    cc = 0.5 * (e[1:] + e[:-1])
    good = hist > 0
    if good.sum() > 5:
        emp = -np.log(hist[good])
        pred = np.interp(cc[good], g, V)
        A = np.c_[np.ones(good.sum()), pred]
        coef, *_ = np.linalg.lstsq(A, emp, rcond=None)
        res = emp - A @ coef
        out["closure_R2"] = float(1 - (res ** 2).sum() / ((emp - emp.mean()) ** 2).sum())
    return out


def naw(stage, epoch_tokens=6, min_epochs=2):
    """Number of wake bouts of >= min_epochs 30-s epochs between sleep onset and final awakening."""
    st = np.asarray(stage)[::epoch_tokens]
    sleep = np.isin(st, [1, 2, 3, 4])
    if not sleep.any():
        return 0
    a, b = np.argmax(sleep), len(st) - np.argmax(sleep[::-1])
    w = (st[a:b] == 0).astype(int)
    runs, cur = [], 0
    for v in w:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    return int(sum(r >= min_epochs for r in runs))
