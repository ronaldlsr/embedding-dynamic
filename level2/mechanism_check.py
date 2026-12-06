"""Mechanism check for the lag growth of the relaxation time and for d2 < 0 (real-data estimator).

For each evaluation record of N0, S1, S2, S3, IID (00-07) and CONST (00-03), and for three encoder
readouts (oracle, psi_syn_rc, psi_real_nc), it measures:
  r       within-record correlation of the readout with x
  ac1_res lag-1 autocorrelation of the readout's residual noise e = z(readout) - r z(x)
          (for CONST, x = 0 and the residual is the readout itself)
It then builds surrogates from the truth with the same r:
  white   z(x) + white Gaussian noise, noise variance (1 - r^2) / r^2
  ma      the same noise smoothed by a k-token moving mean, k = round(1 / (1 - ac1_res)), rescaled to the same variance
  mix     white noise plus k-token moving-mean noise (share w), with k and w fitted to the residual's lag-1 and
          lag-6 autocorrelation (a short-memory plus context-scale noise model)
  ma_tanh, mix_tanh  tanh of the z-scored surrogate, a bounded readout
(for CONST the surrogates are noise alone). Every series (real readouts, truth and surrogates) is z-scored
per record and passed through real-data/km_real.py:fit_night at lags 1 and 6 (dt = 5 s).
Output: results/mechanism_check.csv (one row per record x matched readout x variant) and a printed summary.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "real-data"))
import km_real  # noqa: E402

RD = "/tmp/l2/readouts"
GROUPS = ["N0", "S1", "S2", "S3", "IID", "CONST"]
READOUTS = ["oracle", "psi_syn_rc", "psi_real_nc"]


def z(v):
    v = np.asarray(v, float)
    return (v - np.nanmean(v)) / np.nanstd(v)


def ac1(v, k=1):
    g = np.isfinite(v[:-k]) & np.isfinite(v[k:])
    return np.corrcoef(v[:-k][g], v[k:][g])[0, 1]


def kurt(v):
    v = v[np.isfinite(v)]
    v = (v - v.mean()) / v.std()
    return float((v ** 4).mean() - 3)


def mix_params(a1, a6):
    """white + k-token moving-mean noise with smooth-variance share w: rho(1) = w(1-1/k), rho(6) = w(1-6/k)."""
    best = (np.inf, 7, 0.0)
    for k in range(7, 241):
        w = min(1.0, max(0.0, a1 / (1 - 1 / k)))
        err = (w * (1 - 1 / k) - a1) ** 2 + (w * (1 - 6 / k) - a6) ** 2
        if err < best[0]:
            best = (err, k, w)
    return best[1], best[2]


def fit(v):
    out = {}
    for lag in (1, 6):
        f = km_real.fit_night(z(v), dt=5.0, lag=lag)
        out[f"relax_l{lag}"] = f.get("relax_time_s", np.nan)
        out[f"d2_l{lag}"] = f.get("d2", np.nan)
    out["lag_ratio"] = out["relax_l6"] / out["relax_l1"]
    out["kurt"] = kurt(z(v))
    return out


rows = []
for g in GROUPS:
    n = 4 if g == "CONST" else 8
    for i in range(n):
        rec = f"{g}_{i:02d}"
        R = np.load(os.path.join(RD, rec + ".npz"))
        x = R["x"].astype(float)
        fin = np.isfinite(x)
        const = g == "CONST"
        zx = np.where(fin, 0.0, np.nan) if const else z(x)
        rows.append(dict(record=rec, group=g, matched="none", variant="truth", r=1.0, ac1_res=np.nan, k=0,
                         **(fit(zx) if not const else {})))
        for ro in READOUTS:
            y = z(R[ro])
            r = 0.0 if const else np.corrcoef(y[fin], zx[fin])[0, 1]
            res = y - r * zx
            a = ac1(res)
            a6 = ac1(res, 6)
            k = int(np.clip(round(1 / max(1 - a, 1e-3)), 1, 60))
            km, wm = mix_params(a, a6)
            rows.append(dict(record=rec, group=g, matched=ro, variant="readout", r=r, ac1_res=a, ac6_res=a6, k=k,
                             k_mix=km, w_mix=wm, **fit(y)))
            rng = np.random.default_rng(1000 * GROUPS.index(g) + 10 * i + READOUTS.index(ro))
            sig = 1.0 if const else np.sqrt((1 - r ** 2) / r ** 2)
            base = np.zeros_like(zx) if const else zx
            e = rng.standard_normal(len(x))
            em = pd.Series(e).rolling(k, center=True, min_periods=k).mean().values
            em = em / np.nanstd(em)
            e2 = rng.standard_normal(len(x))
            es = pd.Series(e2).rolling(km, center=True, min_periods=1).mean().values
            es = es / np.std(es)
            emix = np.sqrt(1 - wm) * e + np.sqrt(wm) * es
            sur = {"white": base + sig * e, "ma": base + sig * em, "mix": base + sig * emix}
            sur["ma_tanh"] = np.tanh(z(sur["ma"]))
            sur["mix_tanh"] = np.tanh(z(sur["mix"]))
            for name, s in sur.items():
                s = np.where(fin, s, np.nan)
                rows.append(dict(record=rec, group=g, matched=ro, variant=name, r=r, ac1_res=a, ac6_res=a6, k=k,
                                 k_mix=km, w_mix=wm, **fit(s)))

d = pd.DataFrame(rows)
d.to_csv(os.path.join(HERE, "results", "mechanism_check.csv"), index=False)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 200)
summ = d.groupby(["matched", "variant", "group"]).agg(
    r=("r", "median"), ac1_res=("ac1_res", "median"), ac6_res=("ac6_res", "median"), k_mix=("k_mix", "median"),
    w_mix=("w_mix", "median"), kurt=("kurt", "median"),
    relax_l1=("relax_l1", "median"), relax_l6=("relax_l6", "median"), lag_ratio=("lag_ratio", "median"),
    d2_neg=("d2_l1", lambda s: f"{(s < 0).sum()}/{s.notna().sum()}"), d2_med=("d2_l1", "median")).round(4)
print(summ.to_string())
