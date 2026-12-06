"""Stage 2: PCA16 -> NIS+ q-scan -> 1-D psi -> per-night Kramers-Moyal -> temazepam vs placebo.

    TRAIN=st python run_stage2.py      # pilot: ruler fitted on the 44 telemetry nights
    TRAIN=cap python run_stage2.py     # ruler fitted on CAP, frozen, telemetry projected (Liu-style)

Liu et al. fit PCA and NIS+ on one cohort (CPS), freeze them, and project other
cohorts onto that ruler. TRAIN selects the cohort; all records found in $RD_OUT/emb
are projected and fitted. Outputs go to stage2_<TRAIN>_<NORM>/ next to this file.
NORM=global (default) divides all PCs by the PC1 SD; NORM=pc z-scores each PC, which
makes the 1-D NIS+ coordinate unstable across seeds (see nis_identifiability.py).
CENTER=night subtracts each record's mean embedding first, removing the per-recording
offset that otherwise dominates PC1 and psi.
"""
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

import km_real
import nis

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
OUT = os.environ.get("RD_OUT", "/tmp/rd")
TRAIN = os.environ.get("TRAIN", "st")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, f"stage2_{TRAIN}_{os.environ.get('NORM', 'global')}_v3" + ("_nightcentred" if os.environ.get("CENTER") == "night" else ""))
os.makedirs(os.path.join(RES, "psi"), exist_ok=True)
N_PAIRS = int(os.environ.get("N_PAIRS", "50000"))
SEEDS = int(os.environ.get("SEEDS", "3"))
NORM = os.environ.get("NORM", "global")  # global: one common scale (keeps PCA ratios); pc: z-score each PC
LAGS = [1, 2, 4, 6]
T0 = time.time()


def log(s):
    print(f"[{time.time() - T0:7.0f}s] {s}", flush=True)


meta = pd.read_csv(os.path.join(HERE, "subjects.csv")).set_index("record")
recs = sorted(r for r in meta.index if os.path.exists(f"{OUT}/emb/{r}.npz"))
CENTER = os.environ.get("CENTER", "none")  # night: subtract each record's mean embedding


def _load(r):
    d = dict(np.load(f"{OUT}/emb/{r}.npz"))
    if CENTER == "night":
        for k in ("centre", "chunk"):
            x = d[k].astype(np.float32)
            x -= np.nanmean(x[np.isfinite(x).all(1)], 0)
            d[k] = x
    return d


D = {r: _load(r) for r in recs}
prefix = {"st": "edfx_st", "cap": "cap", "sc": "edfx_sc"}
train_recs = recs if TRAIN == "all" else [r for r in recs if meta.loc[r, "dataset"] == prefix[TRAIN]]
log(f"{len(recs)} records, {len(train_recs)} in training cohort '{TRAIN}'")

# 1. PCA on centre embeddings of the training cohort
X = np.concatenate([D[r]["centre"][np.isfinite(D[r]["centre"]).all(1)].astype(np.float64) for r in train_recs])
mu = X.mean(0)
w, v = np.linalg.eigh(np.cov(X.T))
w, v = w[::-1], v[:, ::-1]
C = v[:, :16].T
Z = (X - mu) @ C.T
zm, zs = Z.mean(0), Z.std(0)
if NORM == "global":
    zs = np.full(16, zs[0])
var16 = float(w[:16].sum() / w.sum())
del X, Z
log(f"PCA16 variance explained {var16:.3f}")


def pcs(r, key="centre"):
    return (((D[r][key].astype(np.float64) - mu) @ C.T - zm) / zs).astype(np.float32)


P = {r: pcs(r) for r in recs}
PK = {r: pcs(r, "chunk") for r in recs}

# 2. consecutive pairs; nights split 80/20 for training and EI evaluation
rng = np.random.default_rng(0)
order = rng.permutation(train_recs)
n_val = max(2, len(order) // 5)
val_recs, fit_recs = list(order[:n_val]), list(order[n_val:])


def pairs(rs, lag=1):
    a, b = [], []
    for r in rs:
        z = P[r]
        ok = np.isfinite(z[:-lag]).all(1) & np.isfinite(z[lag:]).all(1)
        a.append(z[:-lag][ok])
        b.append(z[lag:][ok])
    return np.concatenate(a), np.concatenate(b)


x0, x1 = pairs(fit_recs)
if len(x0) > N_PAIRS:
    i = rng.choice(len(x0), N_PAIRS, replace=False)
    x0, x1 = x0[i], x1[i]
v0, v1 = pairs(val_recs)
log(f"{len(x0)} training pairs, {len(v0)} evaluation pairs")

# 3. q-scan
scan = []
models = {}
for q in nis.QS:
    for s in range(SEEDS):
        m, _ = nis.train(x0, x1, q, seed=s)
        e, info = nis.dei(m, v0, v1, None, seed=s)
        en, ni = nis.dei_normalized(m, v0, v1, seed=s)
        scan.append({"q": q, "seed": s, "eff_raw": e, "term1_raw": info["term1"], "term2_raw": info["term2"],
                     "eff": en, "term1": ni["term1"], "term2": ni["term2"], "eff_sd": ni["eff_sd"],
                     "range_frac": ni["range_frac"], "range_frac_min": ni["range_frac_min"]})
        log(f"q={q} seed={s} eff_norm={en:.4f} (noise {ni['term1']:.3f}, jac {ni['term2']:.3f}) "
            f"eff_sd={ni['eff_sd']:.4f} raw={e:.4f} range_frac={ni['range_frac']:.3f}")
        if q == 1:
            models[s] = m
scan = pd.DataFrame(scan)
for col in ["eff", "eff_sd", "eff_raw"]:
    scan["delta_" + col] = scan[col] - scan[scan.q == 16][col].mean()
scan.to_csv(os.path.join(RES, "nis_qscan.csv"), index=False)
qmean = scan.groupby("q").delta_eff.mean()
qsd = scan.groupby("q").delta_eff.std()
qmean_sd = scan.groupby("q").delta_eff_sd.mean()
qmean_raw = scan.groupby("q").delta_eff_raw.mean()
q_star = int(qmean.idxmax())
log(f"q* = {q_star}; mean delta_eff by q: {qmean.round(4).to_dict()}")

# 4. psi from the q=1 encoders; extra seeds, orient so wake is positive, take the medoid seed
Q1_SEEDS = int(os.environ.get("Q1_SEEDS", "5"))
for s in range(SEEDS, Q1_SEEDS):
    models[s], _ = nis.train(x0, x1, 1, seed=s)
    log(f"extra q=1 seed {s} trained")
wake = np.concatenate([P[r][D[r]["stage"] == 0] for r in train_recs])
wake = wake[np.isfinite(wake).all(1)]
sign = {}
for s, m in models.items():
    sign[s] = 1.0 if nis.encode(m, wake).mean() > 0 else -1.0
allz = np.concatenate([P[r][np.isfinite(P[r]).all(1)] for r in val_recs])
psis = [sign[s] * nis.encode(m, allz)[:, 0] for s, m in models.items()]
Rs = np.corrcoef(psis)
seed_rs = Rs[np.triu_indices(len(psis), 1)].round(3).tolist()
seed_r = float(np.mean(seed_rs)) if seed_rs else np.nan
# medoid: the seed whose psi agrees best (mean |r|) with the other seeds
A = np.abs(Rs) - np.eye(len(psis))
keys = list(models)
BEST = keys[int(np.argmax(A.sum(1)))]
n_agree = int((A[keys.index(BEST)] > 0.8).sum()) + 1
pc1_r = float(np.corrcoef(psis[keys.index(BEST)], allz[:, 0])[0, 1])
log(f"medoid seed {BEST}; {n_agree}/{len(keys)} seeds with |r| > 0.8 to it")
log(f"psi cross-seed r = {seed_rs}; corr(psi, PC1) = {pc1_r:.3f}")
torch.save(models[BEST].state_dict(), os.path.join(RES, f"nis_q1_seed{BEST}.pt"))
np.savez(os.path.join(RES, "ruler.npz"), mu=mu, C=C, zm=zm, zs=zs, var16=var16)


def readout(r, kind):
    z = P[r] if kind != "psi_chunk" else PK[r]
    out = np.full(len(z), np.nan)
    ok = np.isfinite(z).all(1)
    if kind == "pc1":
        sgn = 1.0 if np.nanmean(np.concatenate([P[x][D[x]["stage"] == 0, 0] for x in train_recs])) > 0 else -1.0
        out[ok] = sgn * z[ok, 0]
    else:
        out[ok] = sign[BEST] * nis.encode(models[BEST], z[ok])[:, 0]
    return out


# pooled standardisation over the training cohort, so psi and PC1 share one fixed scale
_raw = {k: np.concatenate([readout(r, k) for r in train_recs]) for k in ("psi", "pc1", "psi_chunk")}
POOL = {k: (np.nanmean(v), np.nanstd(v)) for k, v in _raw.items()}
del _raw
log(f"pooled readout mean/SD: { {k: (round(a, 3), round(b, 3)) for k, (a, b) in POOL.items()} }")


def readout_std(r, kind):
    a, b = POOL[kind]
    return (readout(r, kind) - a) / b


# 5. per-night fits
rows = []
for r in recs:
    st = D[r]["stage"]
    base = {"record": r, "dataset": meta.loc[r, "dataset"], "subject": meta.loc[r, "subject"],
            "condition": meta.loc[r, "condition"], "group": meta.loc[r, "group"],
            "hours": len(st) * 5 / 3600, "NAW": km_real.naw(st)}
    sig = {k: readout_std(r, k) for k in ("psi", "pc1", "psi_chunk")}
    np.savez_compressed(os.path.join(RES, "psi", f"{r}.npz"), stage=st, aphase=D[r]["aphase"],
                        **{k: v.astype(np.float32) for k, v in sig.items()})
    for kind, lags in (("psi", LAGS), ("pc1", [1]), ("psi_chunk", [1])):
        for lag in lags:
            f = km_real.fit_night(sig[kind], dt=5.0, lag=lag)
            rows.append({**base, "readout": kind, **f})
    log(f"fitted {r}")
fits = pd.DataFrame(rows)
fits.to_csv(os.path.join(RES, "km_nights.csv"), index=False)

# 6. temazepam - placebo paired tests
MEAS = ["jump_rate_mix_per_h", "jump_rate_thr_per_h", "jump_rate_abs_per_h", "pi_mix", "well_depth_Veff",
        "well_depth_U", "barrier_U", "d0", "d2", "relax_time_s", "kurtosis_ratio", "closure_R2", "NAW"]
tests = []
st_fits = fits[fits.dataset == "edfx_st"]
for (kind, lag), g in st_fits.groupby(["readout", "lag"]):
    for mname in MEAS:
        p = g.pivot_table(index="subject", columns="condition", values=mname)
        if not {"temazepam", "placebo"} <= set(p.columns):
            continue
        p = p.dropna()
        d = p.temazepam - p.placebo
        if len(d) < 5 or (d == 0).all():
            continue
        tests.append({"readout": kind, "lag": lag, "measure": mname, "n": len(d),
                      "placebo_median": p.placebo.median(), "temazepam_median": p.temazepam.median(),
                      "median_diff": d.median(), "n_lower": int((d < 0).sum()),
                      "p_two_sided": stats.wilcoxon(d).pvalue,
                      "p_less": stats.wilcoxon(d, alternative="less").pvalue})
tests = pd.DataFrame(tests)
tests.to_csv(os.path.join(RES, "temazepam_tests.csv"), index=False)

# Liu's Spearman of delta pi vs delta NAW (psi, lag 1)
g = st_fits[(st_fits.readout == "psi") & (st_fits.lag == 1)]
pp = g.pivot_table(index="subject", columns="condition", values=["pi_mix", "NAW"]).dropna()
rho_pi_naw = stats.spearmanr(pp["pi_mix"].temazepam - pp["pi_mix"].placebo,
                             pp["NAW"].temazepam - pp["NAW"].placebo).statistic

summary = {"train": TRAIN, "n_records": len(recs), "n_train_records": len(train_recs),
           "pca16_var": round(var16, 3), "q_star": q_star,
           "delta_eff_norm_by_q": {int(k): round(float(v), 4) for k, v in qmean.items()},
           "delta_eff_norm_sd_by_q": {int(k): round(float(v), 4) for k, v in qsd.items()},
           "delta_eff_sdnorm_by_q": {int(k): round(float(v), 4) for k, v in qmean_sd.items()},
           "delta_eff_raw_by_q": {int(k): round(float(v), 4) for k, v in qmean_raw.items()},
           "range_frac_by_q": {int(k): round(float(v), 3) for k, v in scan.groupby("q").range_frac.mean().items()},
           "psi_seed_rs": seed_rs, "psi_medoid_seed": int(BEST), "psi_seeds_agree": f"{n_agree}/{len(keys)}", "pooled_readout_mean_sd": {k: [round(a, 4), round(b, 4)] for k, (a, b) in POOL.items()},
           "norm": NORM, "center": CENTER, "psi_seed_r": round(seed_r, 3), "psi_pc1_r": round(pc1_r, 3),
           "spearman_dpi_dNAW": round(float(rho_pi_naw), 3),
           "closure_R2_median": {k: round(float(gg.closure_R2.median()), 3)
                                 for k, gg in fits[fits.lag == 1].groupby("readout")}}
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
log(json.dumps(summary))
