"""Level 2, step 4: evaluate every readout of the synthetic corpus against the known hidden state.

Inputs
  manifest.csv                      record list and SDE parameters (make_corpus.py)
  /tmp/l2/readouts/<record>.npz     one (6000,) float64 array per readout (NaN at the edges), plus x and jumps
                                    (jumps[t] = true jumps between tokens t and t+1). If the file is missing, only the
                                    truth readout is evaluated, regenerated with make_corpus.latent(row).
Evaluation records: index 00-07 of every group (08-11 of S1, N0, S2, S3 trained the rulers and are excluded).

Estimators (estimator column)
  km_real  real-data/km_real.py fit_night(y, dt=5.0, lag), on the readout z-scored per record; per-second units,
           exactly as on the real nights. Jump hits and false flags are recomputed from the returned coefficients
           (z = (dy - D1 tau) / sqrt(2 D2 tau), |z| > 3) against the true jump counts inside each lag window.
  level1   diffusion-suite/run_suite.py analyse (as wrapped by observation-maps/run_maps.py analyse_obs: bistable if
           c1 > 0 and c3 < 0, barrier 0 otherwise), model time units (0.02 per token; 0.1 for S1fast). Input is the
           per-record z-score multiplied by the group's latent SD (pooled SD of x over the evaluation records), the
           Level 1 convention for linear readouts, with the Level 1 bin edges (+-2 for double-well groups, +-3 SD otherwise).
  msm      run_maps.msm_t2 on the z-scored readout (20 quantile states), step = 5 s, so t2 is in seconds; exact value
           run_maps.exact_t2(p) x 250 s (x 50 s for S1fast), continuous part only (S3: jumps ignored).
Pooled fits per group x readout: records concatenated with NaN gaps (no pair crosses a record boundary), with one
  pooled mean/SD (scaling = pooled_z) and with each record centred first (scaling = record_centred). The pooled
  level1 fit uses a NaN-aware copy of run_suite.km_bins; the pooled msm count matrix is summed over records.

    python evaluate.py [--jobs N] [--truth-only] [--groups S1,N0,...]
Writes results/km_records.csv, km_pooled.csv, classification.csv, trend.csv, calibration.csv.
"""
import argparse
import csv
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("real-data", "diffusion-suite", "observation-maps"):
    sys.path.insert(0, os.path.join(HERE, "..", sub))
    sys.path.insert(0, os.path.join(HERE, "..", "simulations", sub))   # layout of the GitHub repository
import km_real  # noqa: E402
import run_suite as rs  # noqa: E402
import run_maps as rm  # noqa: E402
import make_corpus as mc  # noqa: E402

warnings.filterwarnings("ignore")
RES = os.path.join(HERE, "results")
READ = os.path.join(mc.OUT, "readouts")
CACHE = os.path.join(mc.OUT, "eval_cache")
READOUTS = ["truth", "oracle", "oracle_bas", "oracle_emg", "pc1_syn", "pc1_syn_rc", "psi_syn", "psi_syn_rc",
            "psi_real", "pc1_real", "psi_real_nc", "pc1_real_nc"]
DIAG = ["diag_pcbest_real", "diag_pcbest_real_nc"]      # diagnostic readouts (best real-ruler PC, chosen with x)
LAGS = [1, 2, 4, 6]
MSM_LAGS = [1, 2, 4, 6, 30, 120]
TOK_S = 5.0
GAUSS3 = 2 * stats.norm.sf(3)          # P(|z| > 3) for a Gaussian residual, 0.0027
JUMP_CALL = 2 * GAUSS3                 # "jumps detected": |z| > 3 fraction above twice the Gaussian expectation
P = ("a", "b", "d0", "d1", "d2", "lam", "s")


def _read(fn):
    with open(fn, newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def rows_manifest(evaluation=True):
    """manifest.csv plus manifest_composed.csv (cross-modality ablations: ONEBAS, ONEEMG, NOSHARED), if present."""
    rows = _read(os.path.join(HERE, "manifest.csv"))
    comp = os.path.join(HERE, "manifest_composed.csv")
    if os.path.exists(comp):
        rows += _read(comp)
    return [r for r in rows if int(r["record"].split("_")[1]) < 8] if evaluation else rows


ALL = {r["record"]: r for r in rows_manifest(False)}


def params(row):
    return {k: float(row[k]) for k in P}


def unit_s(row):                        # seconds per model time unit
    return TOK_S / float(row["dt"])


def load(row, truth_only=False):
    fn = os.path.join(READ, row["record"] + ".npz")
    if os.path.exists(fn) and not truth_only:
        z = np.load(fn)
        rd = {"truth": np.asarray(z["x"], float)}           # truth = x with the readouts' NaN edges
        rd.update({k: np.asarray(z[k], float) for k in READOUTS + DIAG if k in z.files})
        return rd, np.asarray(z["x_full"] if "x_full" in z.files else z["x"], float), np.asarray(z["jumps"], int)
    x, j = latent(row)
    return {"truth": np.asarray(x, float)}, np.asarray(x, float), np.asarray(j, int)


def latent(row):
    """make_corpus.latent, cached as float64 under /tmp/l2/eval_cache (regenerated if missing)."""
    fn = os.path.join(CACHE, row["record"] + ".npz")
    if os.path.exists(fn):
        z = np.load(fn)
        return z["x"], z["jumps"]
    x, j = mc.latent(row)
    os.makedirs(CACHE, exist_ok=True)
    np.savez(fn, x=x, jumps=j)
    return x, j


_EX = {}


def exact(row):
    key = (row["kind"], row["group"][:2], float(row["dt"])) + tuple(float(row[k]) for k in P)
    if key not in _EX:
        _EX[key] = _exact(row)
    return _EX[key]


def _exact(row):
    p = params(row)
    if row["kind"] in ("iid", "const"):
        return dict(t2_exact_s=np.nan, bod=0.0 if row["kind"] == "const" else np.nan, d0=np.nan, d2=np.nan, lam=0.0)
    # S2 with d2 > 0: +-6 (D > 0 everywhere); S2lo (d2 = 0, d1 = -0.1) needs D = 0.5 - 0.1 x > 0, so +-4; OU +-5
    rng = (-6, 6) if p["d2"] > 0 else ((-4, 4) if p["d1"] != 0 else ((-5, 5) if p["b"] == 0 else (-3.5, 3.5)))
    t2 = rm.exact_t2(p, *rng) * unit_s(row)
    bod = (p["a"] ** 2 / (4 * p["b"])) / p["d0"] if p["b"] > 0 and p["a"] > 0 else 0.0
    return dict(t2_exact_s=t2, bod=bod, d0=p["d0"], d2=p["d2"], lam=p["lam"])


# ---------------------------------------------------------------- estimators
def zs(y):
    m, s = np.nanmean(y), np.nanstd(y)
    return (y - m) / s if s > 0 else None


def km_real_fit(y, lag, jumps=None):
    r = km_real.fit_night(y, dt=TOK_S, lag=lag)
    out = dict(n_pairs=r.get("n_pairs"), c0=r.get("drift_c0", np.nan), c1=r.get("drift_c1", np.nan),
               c3=r.get("drift_c3", np.nan), d0=r.get("d0", np.nan), d1=r.get("d1", np.nan), d2=r.get("d2", np.nan),
               D_const=r.get("D2_const", np.nan), p_quadratic=r.get("diff_p_quadratic", np.nan),
               relax_time_s=r.get("relax_time_s", np.nan), flag_rate_per_h=r.get("jump_rate_thr_per_h", np.nan),
               pi_mix=r.get("pi_mix", np.nan), kurtosis_ratio=r.get("kurtosis_ratio", np.nan),
               n_wells_U=r.get("n_wells_U", np.nan), n_wells_Veff=r.get("n_wells_Veff", np.nan),
               barrier_U=r.get("barrier_U", np.nan), closure_R2=r.get("closure_R2", np.nan))
    bi = bool(out["c1"] > 0 and out["c3"] < 0)
    out["bistable"] = int(bi)
    out["barrier"] = out["c1"] ** 2 / (4 * -out["c3"]) if bi else 0.0
    out["barrier_over_D"] = out["barrier"] / out["d0"] if out["d0"] > 0 else np.nan
    if not np.isfinite(out["d0"]):
        return out
    x, x1 = y[:-lag], y[lag:]
    ok = np.isfinite(x) & np.isfinite(x1)
    tau = TOK_S * lag
    x, dx = x[ok], x1[ok] - x[ok]
    D1 = out["c0"] + out["c1"] * x + out["c3"] * x ** 3
    D2 = np.maximum(km_real.EPS, out["d0"] + out["d1"] * x + out["d2"] * x ** 2)
    flag = np.abs((dx - D1 * tau) / np.sqrt(2 * D2 * tau)) > 3
    hours = len(x) * TOK_S / 3600
    out["flag_frac"] = float(flag.mean())
    out["flag_check"] = float(flag.sum() / hours - out["flag_rate_per_h"])   # should be 0
    if jumps is not None:
        J = np.r_[0, np.cumsum(jumps)]
        t = np.flatnonzero(ok)
        tj = (J[t + lag] - J[t]) > 0
        out["hit_rate"] = float(flag[tj].mean()) if tj.any() else np.nan
        out["false_flags_per_h"] = float((flag & ~tj).sum() / hours)
        out["true_jumps_per_h"] = float(jumps.sum() / (len(jumps) * TOK_S / 3600))
    return out


def km_bins_nan(x, k, edges, stride=1):
    """run_suite.km_bins with non-finite pairs removed (for pooled records separated by NaN gaps)."""
    lag = k * rs.DT
    u, dx = x[:-k][::stride], (x[k:] - x[:-k])[::stride]
    keep = np.isfinite(u) & np.isfinite(dx)
    u, dx = u[keep], dx[keep]
    i = np.searchsorted(edges, u, side="right") - 1
    ok = (i >= 0) & (i < len(edges) - 1)
    bc = lambda v=None: np.bincount(i[ok], None if v is None else v[ok], minlength=len(edges) - 1)  # noqa: E731
    c = bc(); den = np.where(c, c, np.nan)
    m1 = bc(dx) / den; m2 = bc(dx ** 2) / den
    return dict(i=i, ok=ok, u=u, dx=dx, count=c, xmean=bc(u) / den, drift=m1 / lag, second_raw=m2 / (2 * lag),
                second_res=(m2 - m1 ** 2) / (2 * lag), m4=bc(dx ** 4) / den / lag, m6=bc(dx ** 6) / den / lag, lag=lag)


def level1_fit(y, lag, p, edges, dt, jumps=None, pooled=False):
    old_dt, old_bins = rs.DT, rs.km_bins
    rs.DT = dt
    if pooled:
        rs.km_bins = km_bins_nan
    try:
        _, r = rs.analyse(y, lag, p, edges, jumps if lag == 1 else None)
    except Exception:
        return {}
    finally:
        rs.DT, rs.km_bins = old_dt, old_bins
    bi = bool(r["c1"] > 0 and r["c3"] < 0)
    hpu = 3600 / (TOK_S / dt)                     # model time units per hour (14.4; 72 for S1fast)
    out = dict(c0=r["c0"], c1=r["c1"], c3=r["c3"], d0=r["d0"], d1=r["d1"], d2=r["d2"], p_quadratic=r["pF"],
               p_quadratic_nonoverlap=r["pF_nonoverlap"], bistable=int(bi), barrier=r["barrier"] if bi else 0.0,
               lam_km=r["lam_km"], s_km=r["s_km"], flag_rate_per_h=r["flag_rate"] * hpu,
               flag_frac=r["flag_rate"] * lag * dt)
    out["barrier_over_D"] = out["barrier"] / out["d0"] if out["d0"] > 0 else np.nan
    if "hit_rate" in r:
        out["hit_rate"] = r["hit_rate"]; out["false_flags_per_h"] = r["false_flags_per_time"] * hpu
    return out


def edges_for(row, sig):
    p = params(row)
    return np.linspace(-2, 2, rs.NB + 1) if p["b"] > 0 else np.linspace(-3 * sig, 3 * sig, rs.NB + 1)


def trim(y):
    f = np.flatnonzero(np.isfinite(y))
    return (f[0], f[-1] + 1) if len(f) else (0, 0)


def eval_record(args):
    row, sig, truth_only = args
    rd, x, jumps = load(row, truth_only)
    p, ex = params(row), exact(row)
    dt = float(row["dt"])
    jj = jumps if p["lam"] > 0 else None
    xl = latent(row)[0]
    xcheck = float(np.nanmax(np.abs(x - xl))) if len(x) == len(xl) else np.nan   # readout file x vs regenerated x
    meta = dict(x_check=xcheck, record=row["record"], group=row["group"], level_name=row["level_name"], level=float(row["level"]) if row["level"] not in ("", "nan") else np.nan,
                source=row["source"])
    out = []
    xe = None                      # composed records: hidden state driving the EMG block
    if row.get("emg_record") and row["emg_record"] != row.get("bas_record") and row["emg_record"] in ALL:
        xe = latent(ALL[row["emg_record"]])[0]
    if "truth" in rd and np.nanstd(rd["truth"]) > 0:
        rd["truth_raw"] = rd["truth"]
    for name, y in rd.items():
        # truth_raw: the hidden state without centring, divided by the group latent SD (level1 input = x itself),
        # i.e. Level 1 direct observation; every other readout (and truth) is z-scored per record
        z = y / sig if name == "truth_raw" else zs(y)
        if z is None:                      # constant readout (truth of CONST)
            continue
        a, b = trim(z)
        zt = z[a:b]
        interior_nan = bool(np.isnan(zt).any())
        fin = np.isfinite(y) & np.isfinite(x)
        cx = float(np.corrcoef(y[fin], x[fin])[0, 1]) if x[fin].std() > 0 else np.nan
        if xe is not None:
            fe = np.isfinite(y)
            meta["corr_x_emg"] = float(np.corrcoef(y[fe], xe[fe])[0, 1]) if xe[fe].std() > 0 else np.nan
        common = dict(meta, readout=name, corr_x=cx, density_barrier=rm.density_barrier(zt[np.isfinite(zt)]),
                      t2_exact_s=ex["t2_exact_s"], interior_nan=int(interior_nan))
        common["density_two_wells"] = int(common["density_barrier"] > 0.2)
        rel = {}
        for lag in LAGS:
            r = km_real_fit(z, lag, jj)
            rel[lag] = r.get("relax_time_s", np.nan)
            out.append(dict(common, estimator="km_real", lag_tokens=lag, lag_s=lag * TOK_S, **r))
        for o in out[-len(LAGS):]:
            o["relax_ratio_6_1"] = rel[6] / rel[1] if np.isfinite(rel[1]) and rel[1] > 0 else np.nan
        if not interior_nan:
            for lag in LAGS:
                r = level1_fit(zt * sig, lag, p, edges_for(row, sig), dt, None if jj is None else jj[a:b - 1])
                out.append(dict(common, estimator="level1", lag_tokens=lag, lag_s=lag * TOK_S, n_pairs=len(zt) - lag, **r))
            for lag in MSM_LAGS:
                t2 = rm.msm_t2(zt, lag, TOK_S)
                out.append(dict(common, estimator="msm", lag_tokens=lag, lag_s=lag * TOK_S, t2_s=t2,
                                t2_ratio_exact=t2 / ex["t2_exact_s"]))
    return out


def msm_pooled(segs, k, step=TOK_S, nq=rm.NQ):
    allv = np.concatenate(segs)
    q = np.quantile(allv, np.linspace(0, 1, nq + 1)[1:-1])
    C = np.zeros((nq, nq))
    for y in segs:
        s = np.searchsorted(q, y)
        np.add.at(C, (s[:-k], s[k:]), 1.)
    C = C + C.T
    ev = np.sort(np.linalg.eigvals(C / C.sum(1, keepdims=True)).real)[::-1]
    return float(-k * step / np.log(ev[1])) if 0 < ev[1] < 1 else np.nan


def eval_pooled(args):
    grows, sig, truth_only = args
    row0 = grows[0]
    p, ex, dt = params(row0), exact(row0), float(row0["dt"])
    data = [load(r, truth_only) for r in grows]
    for d in data:
        if "truth" in d[0] and np.nanstd(d[0]["truth"]) > 0:
            d[0]["truth_raw"] = d[0]["truth"]
    names = [n for n in READOUTS + DIAG + ["truth_raw"] if any(n in d[0] for d in data)]
    out = []
    gap = np.full(max(LAGS + MSM_LAGS) + 1, np.nan)
    for name in names:
        segs = []
        for rd, x, j in data:
            if name in rd:
                a, b = trim(rd[name]); segs.append(rd[name][a:b])
        if not segs:
            continue
        for scaling in (("raw",) if name == "truth_raw" else ("pooled_z", "record_centred")):
            ss = segs if scaling != "record_centred" else [s - np.nanmean(s) for s in segs]
            v = np.concatenate(ss)
            m, sd = (0.0, sig) if scaling == "raw" else (np.nanmean(v), np.nanstd(v))
            if not sd > 0:
                continue
            zz = [(s - m) / sd for s in ss]
            cat = np.concatenate([np.r_[s, gap] for s in zz])
            common = dict(group=row0["group"], level_name=row0["level_name"], level=row0["level"], readout=name,
                          scaling=scaling, n_records=len(zz), between_record_sd=float(np.std([np.nanmean(s) for s in segs]) / np.nanstd(np.concatenate(segs))),
                          density_barrier=rm.density_barrier(cat[np.isfinite(cat)]), t2_exact_s=ex["t2_exact_s"])
            common["density_two_wells"] = int(common["density_barrier"] > 0.2)
            for lag in LAGS:
                r = km_real_fit(cat, lag, None)
                out.append(dict(common, estimator="km_real", lag_tokens=lag, lag_s=lag * TOK_S, **r))
                r = level1_fit(cat * sig, lag, p, edges_for(row0, sig), dt, None, pooled=True)
                out.append(dict(common, estimator="level1", lag_tokens=lag, lag_s=lag * TOK_S, **r))
            if not any(np.isnan(s).any() for s in zz):
                for lag in MSM_LAGS:
                    t2 = msm_pooled(zz, lag)
                    out.append(dict(common, estimator="msm", lag_tokens=lag, lag_s=lag * TOK_S, t2_s=t2,
                                    t2_ratio_exact=t2 / ex["t2_exact_s"]))
    return out


# ---------------------------------------------------------------- summaries
def exact_in_units(row, est, sig):
    """Exact values of the classified quantities in each estimator's units."""
    ex = exact(row)
    if est == "level1":
        return dict(barrier_over_D=ex["bod"], d0=ex["d0"], d2=ex["d2"], t2_s=ex["t2_exact_s"],
                    flag_rate_per_h=ex["lam"] * 3600 / unit_s(row), hit_rate=1.0 if ex["lam"] > 0 else np.nan,
                    lam_km=ex["lam"], relax_time_s=np.nan)      # lam_km (run_suite) is per model time unit
    u = unit_s(row)        # km_real: z units per second; D/var and d2 per time unit -> per second
    return dict(barrier_over_D=ex["bod"], d0=ex["d0"] / sig ** 2 / u if np.isfinite(ex["d0"]) else np.nan,
                d2=ex["d2"] / u if np.isfinite(ex["d2"]) else np.nan, t2_s=ex["t2_exact_s"],
                relax_time_s=ex["t2_exact_s"], flag_rate_per_h=ex["lam"] * 3600 / u,
                hit_rate=1.0 if ex["lam"] > 0 else np.nan, lam_km=np.nan)


QS = ["barrier_over_D", "d0", "d2", "relax_time_s", "t2_s", "flag_rate_per_h", "hit_rate", "lam_km"]


def classify(K, rows_by_group, SIG):
    out = []
    truth = K[K.readout == "truth"].set_index(["record", "estimator", "lag_tokens"])
    for (g, rd, est, lag), h in K.groupby(["group", "readout", "estimator", "lag_tokens"]):
        ex = exact_in_units(rows_by_group[g], est, SIG[g])
        o = dict(group=g, readout=rd, estimator=est, lag_tokens=lag, n_records=h.record.nunique())
        if est != "msm":
            o.update(frac_bistable=h.bistable.mean(), frac_two_wells_density=h.density_two_wells.mean(),
                     frac_d2_pos=(h.d2 > 0).mean(), frac_quad_sig=(h.p_quadratic < .05).mean(),
                     frac_jumps_detected=(h.flag_frac > JUMP_CALL).mean(), med_flag_frac=h.flag_frac.median(),
                     med_corr_x=h.corr_x.median())
        for q in QS:
            if q not in h or h[q].notna().sum() == 0:
                continue
            o[f"med_{q}"] = h[q].median()
            try:
                t = truth.loc[list(zip(h.record, [est] * len(h), [lag] * len(h))), q].values
                o[f"ratio_truth_{q}"] = np.nanmedian(h[q].values / t) if rd != "truth" else 1.0
            except KeyError:
                o[f"ratio_truth_{q}"] = np.nan
            e = ex.get(q, np.nan)
            o[f"exact_{q}"] = e
            o[f"ratio_exact_{q}"] = np.nanmedian(h[q].values / e) if np.isfinite(e) and e != 0 else np.nan
        out.append(o)
    return pd.DataFrame(out)


FAM = {"S1": ["S1lo", "S1", "S1hi"], "S2": ["S2lo", "S2", "S2hi"], "S3": ["S3lo", "S3", "S3hi"]}
TREND_Q = {"S1": {"barrier_over_D": -1, "d0": 1, "t2_s": -1, "relax_time_s": -1},
           "S2": {"d2": 1}, "S3": {"flag_rate_per_h": 1, "lam_km": 1, "flag_frac": 1}}


def trend(K, rows_by_group, SIG):
    out = []
    for fam, gs in FAM.items():
        F = K[K.group.isin(gs)]
        for (rd, est, lag), h in F.groupby(["readout", "estimator", "lag_tokens"]):
            for q, sgn in TREND_Q[fam].items():
                if q not in h or h[q].notna().sum() < 6:
                    continue
                lv = h.level.astype(float).values
                meds = [h[h.group == g][q].median() for g in gs]
                tr = [exact_in_units(rows_by_group[g], est, SIG[g]).get(q, np.nan) if q != "flag_frac" else np.nan for g in gs]
                ok = np.isfinite(h[q].values)
                rho, pv = stats.spearmanr(lv[ok], h[q].values[ok]) if ok.sum() > 3 else (np.nan, np.nan)
                d = np.diff(meds)
                out.append(dict(family=fam, readout=rd, estimator=est, lag_tokens=lag, quantity=q,
                                level_lo=float(rows_by_group[gs[0]]["level"]), level_mid=float(rows_by_group[gs[1]]["level"]),
                                level_hi=float(rows_by_group[gs[2]]["level"]), med_lo=meds[0], med_mid=meds[1], med_hi=meds[2],
                                truth_lo=tr[0], truth_mid=tr[1], truth_hi=tr[2], spearman_rho=rho, spearman_p=pv,
                                expected_sign=sgn, ordered=int(bool(np.all(np.sign(d) == sgn)))))
    return pd.DataFrame(out)


def calibration(K, SIG):
    """observation-maps/calibration.py, with group N0m (OU, D = S1 variance) through the same readout as reference.
    level1 lag 1; values brought back to z units (divide by the group latent SD squared) before calibration, so no
    truth scale enters cal_ou or cal_anchor. raw is the latent-scaled value (Level 1 convention, oracle scale)."""
    L = K[(K.estimator == "level1") & (K.lag_tokens == 1)].copy()
    M = K[(K.estimator == "msm") & (K.lag_tokens == 30)][["record", "readout", "t2_s"]]
    L = L.drop(columns=["t2_s"], errors="ignore").merge(M, on=["record", "readout"], how="left")
    L["sig2"] = L.group.map(SIG) ** 2
    L["d0_z"] = L.d0 / L.sig2
    L["bod"] = L.barrier_over_D
    med = L.groupby(["group", "readout"]).median(numeric_only=True)
    LN = L.groupby("group").level_name.first().to_dict()
    anchor = {"S1": "S1", "S2": "S2", "S3": "S3"}
    out = []
    for fam, gs in FAM.items():
        for g in gs:
            for rd in L.readout.unique():
                if (g, rd) not in med.index or ("N0m", rd) not in med.index:
                    continue
                row, ref, anc = med.loc[(g, rd)], med.loc[("N0m", rd)], med.loc[(anchor[fam], rd)]
                fD = 1.0 / ref.d0_z                         # reference D in z units is 1 (drift -x, variance = D)
                lev = row.level
                qs = {"S1": ["bod", "d0", "t2_s"], "S2": ["d0", "d2"], "S3": ["flag_excess", "lam_km"]}[fam]
                for q in qs:
                    if fam == "S1":
                        tr = {"bod": .25 / lev, "d0": lev, "t2_s": exact({"kind": "sde", "group": g, "dt": 0.02, **{k: (lev if k == "d0" else v) for k, v in rs.SYSTEMS["S1_double_well"].items()}})["t2_exact_s"]}[q]
                        ta = {"bod": 2.0, "d0": .125, "t2_s": exact({"kind": "sde", "group": "S1", "dt": 0.02, **rs.SYSTEMS["S1_double_well"]})["t2_exact_s"]}[q]
                    elif fam == "S2":
                        tr, ta = ({"d0": .5, "d2": lev}[q], {"d0": .5, "d2": .1}[q])
                    else:
                        tr, ta = lev, .05
                    if q == "flag_excess":
                        fr, frr, fra = row.flag_rate_per_h / 14.4, ref.flag_rate_per_h / 14.4, anc.flag_rate_per_h / 14.4
                        raw, A, B = fr, fr - frr, fr * ta / fra
                    elif q == "lam_km":
                        raw, A, B = row.lam_km, np.nan, row.lam_km * ta / anc.lam_km
                    elif q == "d2":
                        raw, A, B = row.d2, (row.d2 - ref.d2) * fD, row.d2 - (anc.d2 - ta)
                    elif q == "d0":
                        raw, A, B = row.d0, row.d0_z * fD * mc.S1_VAR, row.d0_z * ta / anc.d0_z
                    elif q == "bod":
                        bz = row.barrier / row.sig2
                        raw = row.bod; A = bz / (row.d0_z * fD) if row.d0_z > 0 else np.nan; B = row.bod * ta / anc.bod
                    else:
                        raw, A, B = row.t2_s, np.nan, row.t2_s * ta / anc.t2_s
                    if g == anchor[fam]:
                        B = np.nan
                    err = (lambda v: abs(v - tr)) if q == "d2" else (lambda v: abs(np.log(v / tr)) if v > 0 else np.inf)
                    out.append(dict(family=fam, level_name=LN.get(g, ""), group=g, level=lev, readout=rd,
                                    quantity=q, truth=tr, raw=raw, cal_ou=A, cal_anchor=B,
                                    err_raw=err(raw) if np.isfinite(raw) else np.nan,
                                    err_ou=err(A) if np.isfinite(A) else np.nan,
                                    err_anchor=err(B) if np.isfinite(B) else np.nan))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--truth-only", action="store_true")
    ap.add_argument("--groups", default="")
    ap.add_argument("--out", default=RES)
    ap.add_argument("--summaries-only", action="store_true", help="recompute the summary tables from km_records.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = rows_manifest()
    if a.groups:
        keep = set(a.groups.split(","))
        rows = [r for r in rows if r["group"] in keep]
    by_group = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    # group latent SD: pooled SD of x over the evaluation records (CONST: 1)
    SIG = {}
    for g, rr in by_group.items():
        xs = np.concatenate([latent(r)[0] for r in rr])
        SIG[g] = float(xs.std()) if xs.std() > 0 else 1.0
    if a.summaries_only:
        K = pd.read_csv(os.path.join(a.out, "km_records.csv"))
    else:
        with Pool(a.jobs) as pool:
            recs = pool.map(eval_record, [(r, SIG[r["group"]], a.truth_only) for r in rows], chunksize=1)
            pooled = pool.map(eval_pooled, [(rr, SIG[g], a.truth_only) for g, rr in by_group.items()], chunksize=1)
        K = pd.DataFrame([o for rr in recs for o in rr])
        K["latent_sd"] = K.group.map(SIG)
        K.to_csv(os.path.join(a.out, "km_records.csv"), index=False)
        pd.DataFrame([o for rr in pooled for o in rr]).to_csv(os.path.join(a.out, "km_pooled.csv"), index=False)
    first = {g: rr[0] for g, rr in by_group.items()}
    classify(K, first, SIG).to_csv(os.path.join(a.out, "classification.csv"), index=False)
    if all(g in by_group for gs in FAM.values() for g in gs):
        trend(K, first, SIG).to_csv(os.path.join(a.out, "trend.csv"), index=False)
        if "N0m" in by_group:
            calibration(K, SIG).to_csv(os.path.join(a.out, "calibration.csv"), index=False)
    pd.Series(SIG, name="latent_sd").to_csv(os.path.join(a.out, "latent_sd.csv"))
    print(len(K), "record rows;", len(rows), "records")


if __name__ == "__main__":
    main()
