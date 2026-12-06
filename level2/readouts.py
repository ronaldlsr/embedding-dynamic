"""Level 2 readouts: map each synthetic record's 512-d embedding to one scalar series per readout.

    python readouts.py            # all records in $L2/emb -> $L2/readouts/<record>.npz + results/*.csv

Readouts (each (6000,) float64, NaN where the embedding is NaN):
  x                         truth (copied)
  oracle, oracle_bas, oracle_emg   ridge of the embedding (all / BAS 0-127 / EMG 384-511) on x, fitted on training records
  pc1_syn, pc1_syn_rc       PC1 of a PCA16 fitted on the training records (uncentred / each record's mean embedding removed)
  psi_syn, psi_syn_rc       NIS+ q = 1 on that PCA16, trained as in real-data/run_stage2.py (q-scan, 5 seeds at q = 1, medoid)
  psi_real, pc1_real        frozen real-data/stage2_cap_global_v3 ruler and NIS+ encoder, applied as in run_stage2.py
  psi_real_nc, pc1_real_nc  frozen stage2_cap_global_v3_nightcentred ruler, record mean embedding removed (CENTER=night)
  diag_pcbest_real(_nc)     diagnostic: the real-ruler PC (of 16) with the largest |r| with x on the training records

Training records (all fitting on synthetic data): index 08-11 of S1, N0, S2, S3. Every readout is
standardised with its pooled mean and SD over the training records (as run_stage2.py does over its
training cohort; the real rulers keep their stored CAP pooling) and then multiplied by the sign that
makes its correlation with x positive on the training records. The applied sign is recorded.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "..", "real-data")
sys.path.insert(0, RD)
import nis  # noqa: E402
from nisplus import NISPlusNN  # noqa: E402

torch.set_num_threads(int(os.environ.get("THREADS", "1")))
L2 = os.environ.get("L2", "/tmp/l2")
TEST = os.environ.get("TEST_DIR")  # testing only: write everything under this directory
OUTR = os.path.join(TEST or L2, "readouts")
CACHE = os.path.join(TEST or L2, "nis_syn")
RES = os.path.join(TEST, "results") if TEST else os.path.join(HERE, "results")
for d in (OUTR, CACHE, RES):
    os.makedirs(d, exist_ok=True)
N_PAIRS = int(os.environ.get("N_PAIRS", "50000"))
SEEDS, Q1_SEEDS = 3, 5
QS = [int(q) for q in os.environ.get("QS", ",".join(map(str, nis.QS))).split(",")]
TRAIN_GROUPS, TRAIN_IDX = ("S1", "N0", "S2", "S3"), (8, 9, 10, 11)


def log(s):
    print(s, flush=True)


# ---------------------------------------------------------------- records
man = pd.read_csv(os.path.join(HERE, "manifest.csv")).set_index("record")
group = man["group"].to_dict()
comp_path = os.path.join(L2, "emb", "manifest_composed.csv")
if os.path.exists(comp_path):
    mc = pd.read_csv(comp_path)
    if "group" in mc and "record" in mc:
        group.update(mc.set_index("record")["group"].to_dict())
recs = sorted(f[:-4] for f in os.listdir(os.path.join(L2, "emb")) if f.endswith(".npz"))
for r in recs:
    group.setdefault(r, r.rsplit("_", 1)[0])


def is_train(r):
    g, _, i = r.rpartition("_")
    return group.get(r) in TRAIN_GROUPS and g in TRAIN_GROUPS and i.isdigit() and int(i) in TRAIN_IDX


train_recs = [r for r in recs if is_train(r)]
if os.environ.get("TRAIN_OVERRIDE"):  # testing only
    train_recs = os.environ["TRAIN_OVERRIDE"].split(",")
eval_recs = [r for r in recs if r not in train_recs]
log(f"{len(recs)} records, {len(train_recs)} training: {train_recs}")
assert len(train_recs) >= 2

E, X, J = {}, {}, {}
for r in recs:
    d = np.load(os.path.join(L2, "emb", f"{r}.npz"))
    E[r] = d["centre"].astype(np.float32)
    X[r] = d["x"].astype(np.float64)
    J[r] = d["jumps"] if "jumps" in d else np.zeros(len(X[r]) - 1, np.int32)


def ok(r):
    return np.isfinite(E[r]).all(1)


def rc(e):
    e = e.copy()
    e -= np.nanmean(e[np.isfinite(e).all(1)], 0)
    return e


def corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or np.std(a[m]) == 0 or np.std(b[m]) == 0:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


OUT = {r: {} for r in recs}   # raw readouts before pooling/orientation
INFO = {}                      # per-readout metadata
SIGN = {}

# ---------------------------------------------------------------- oracle (ridge)
BLOCKS = {"oracle": slice(0, 512), "oracle_bas": slice(0, 128), "oracle_emg": slice(384, 512)}
ALPHAS = [1e-2, 1e-1, 1, 10, 100, 1000, 1e4]


def ridge_fit(F, y, a):
    A = F.T @ F + a * np.eye(F.shape[1])
    return np.linalg.solve(A, F.T @ (y - y.mean())), y.mean()


ORACLE = {}
for name, sl in BLOCKS.items():
    Ft = {r: E[r][ok(r)][:, sl].astype(np.float64) for r in train_recs}
    yt = {r: X[r][ok(r)] for r in train_recs}
    allF = np.concatenate(list(Ft.values()))
    fm, fs = allF.mean(0), allF.std(0)
    fs[fs == 0] = 1.0
    keep = allF.std(0) > 0
    std = lambda F: ((F - fm) / fs)[:, keep]
    # leave-one-record-out choice of the ridge penalty
    cv = {}
    for a in ALPHAS:
        rs = []
        for h in train_recs:
            F = np.concatenate([std(Ft[r]) for r in train_recs if r != h])
            y = np.concatenate([yt[r] for r in train_recs if r != h])
            b, c = ridge_fit(F, y, a)
            rs.append(corr(std(Ft[h]) @ b + c, yt[h]))
        cv[a] = float(np.nanmean(rs))
    a = max(cv, key=cv.get)
    b, c = ridge_fit(np.concatenate([std(Ft[r]) for r in train_recs]), np.concatenate(list(yt.values())), a)
    ORACLE[name] = {"alpha": a, "loro_r": cv}
    for r in recs:
        o = np.full(len(X[r]), np.nan)
        o[ok(r)] = std(E[r][ok(r)][:, sl].astype(np.float64)) @ b + c
        OUT[r][name] = o
    log(f"{name}: alpha {a}, leave-one-record-out r {cv[a]:.3f}")

# ---------------------------------------------------------------- frozen real rulers
REAL = {"": ("stage2_cap_global_v3", 1, False), "_nc": ("stage2_cap_global_v3_nightcentred", 2, True)}
REAL_SIGN = {"": {"psi": -1.0, "pc1": -1.0}, "_nc": {"psi": -1.0, "pc1": 1.0}}  # verified, see check_real()


def real_ruler(tag):
    d, seed, cent = REAL[tag]
    R = np.load(os.path.join(RD, d, "ruler.npz"))
    m = NISPlusNN(x_dim=16, h_dim=1, hidden_dim=64)
    m.load_state_dict(torch.load(os.path.join(RD, d, f"nis_q1_seed{seed}.pt")))
    m.eval()
    pool = json.load(open(os.path.join(RD, d, "summary.json")))["pooled_readout_mean_sd"]
    return R, m, pool, cent


def apply_real(e, tag, R, m, pool, cent):
    """Exactly run_stage2.py: (optional record centring) -> PCA16 -> global scale -> NIS+ -> wake sign -> CAP pooling."""
    if cent:
        e = rc(e)
    z = (((e.astype(np.float64) - R["mu"]) @ R["C"].T - R["zm"]) / R["zs"]).astype(np.float32)
    good = np.isfinite(z).all(1)
    psi, pc1 = np.full(len(z), np.nan), np.full(len(z), np.nan)
    psi[good] = (REAL_SIGN[tag]["psi"] * nis.encode(m, z[good])[:, 0] - pool["psi"][0]) / pool["psi"][1]
    pc1[good] = (REAL_SIGN[tag]["pc1"] * z[good, 0] - pool["pc1"][0]) / pool["pc1"][1]
    return psi, pc1, z


def check_real():
    """Reproduce stored psi and PC1 for real nights from /tmp/rd/emb, if available."""
    out = {}
    for tag in REAL:
        args = real_ruler(tag)
        for rec in ("ST7011", "n1"):
            p = f"/tmp/rd/emb/{rec}.npz"
            if not os.path.exists(p):
                continue
            psi, pc1, _ = apply_real(np.load(p)["centre"].astype(np.float32), tag, *args)
            st = np.load(os.path.join(RD, REAL[tag][0], "psi", f"{rec}.npz"))
            g = np.isfinite(psi)
            out[f"{REAL[tag][0]}/{rec}"] = {"psi_maxabs_diff": float(np.abs(psi[g] - st["psi"][g]).max()),
                                            "pc1_maxabs_diff": float(np.abs(pc1[g] - st["pc1"][g]).max()),
                                            "n_tokens": int(g.sum())}
    return out


REAL_CHECK = check_real()
log(f"real-ruler reproduction: {REAL_CHECK}")
for tag in REAL:
    args = real_ruler(tag)
    Zr = {}
    for r in recs:
        psi, pc1, z = apply_real(E[r], tag, *args)
        OUT[r]["psi_real" + tag], OUT[r]["pc1_real" + tag] = psi, pc1
        Zr[r] = z
    # diagnostic: best-aligned PC on the training records
    rk = [abs(corr(np.concatenate([Zr[r][:, k] for r in train_recs]).astype(np.float64),
                   np.concatenate([X[r] for r in train_recs]))) for k in range(16)]
    kb = int(np.nanargmax(rk))
    INFO["diag_pcbest_real" + tag] = {"pc_index_1based": kb + 1, "train_abs_r": round(rk[kb], 3)}
    for r in recs:
        OUT[r]["diag_pcbest_real" + tag] = Zr[r][:, kb].astype(np.float64)
    log(f"real{tag}: best PC {kb + 1} (train |r| {rk[kb]:.3f}); |r| by PC {np.round(rk, 3).tolist()}")

# ---------------------------------------------------------------- synthetic PCA16 + NIS+
scan_rows = []
SCANS = []
NIS_INFO = {}
for tag, cent in (("", False), ("_rc", True)):
    Es = {r: (rc(E[r]) if cent else E[r]) for r in recs}
    Xt = np.concatenate([Es[r][ok(r)].astype(np.float64) for r in train_recs])
    mu = Xt.mean(0)
    w, v = np.linalg.eigh(np.cov(Xt.T))
    w, v = w[::-1], v[:, ::-1]
    C = v[:, :16].T
    Z = (Xt - mu) @ C.T
    zm, zs = Z.mean(0), np.full(16, Z.std(0)[0])
    var16 = float(w[:16].sum() / w.sum())
    del Xt, Z
    P = {r: (((Es[r].astype(np.float64) - mu) @ C.T - zm) / zs).astype(np.float32) for r in recs}
    for r in recs:
        OUT[r]["pc1_syn" + tag] = P[r][:, 0].astype(np.float64)
    # pairs exactly as run_stage2.py
    rng = np.random.default_rng(0)
    order = rng.permutation(train_recs)
    n_val = max(2, len(order) // 5)
    val_recs, fit_recs = list(order[:n_val]), list(order[n_val:])

    def pairs(rs, lag=1):
        a, b = [], []
        for r in rs:
            z = P[r]
            g = np.isfinite(z[:-lag]).all(1) & np.isfinite(z[lag:]).all(1)
            a.append(z[:-lag][g])
            b.append(z[lag:][g])
        return np.concatenate(a), np.concatenate(b)

    x0, x1 = pairs(fit_recs)
    if len(x0) > N_PAIRS:
        i = rng.choice(len(x0), N_PAIRS, replace=False)
        x0, x1 = x0[i], x1[i]
    v0, v1 = pairs(val_recs)
    log(f"syn{tag}: PCA16 var {var16:.3f}; {len(x0)} training pairs, {len(v0)} evaluation pairs; val {val_recs}")
    models = {}
    for q in QS:
        for s in range(SEEDS):
            f = os.path.join(CACHE, f"nis{tag}_q{q}_s{s}.pt")
            m = NISPlusNN(x_dim=16, h_dim=q, hidden_dim=64)
            if os.path.exists(f):
                m.load_state_dict(torch.load(f))
            else:
                m, _ = nis.train(x0, x1, q, seed=s)
                torch.save(m.state_dict(), f)
            e, info = nis.dei(m, v0, v1, None, seed=s)
            en, ni = nis.dei_normalized(m, v0, v1, seed=s)
            scan_rows.append({"centring": "record" if cent else "none", "q": q, "seed": s, "eff_raw": e,
                              "eff": en, "eff_sd": ni["eff_sd"], "range_frac": ni["range_frac"],
                              "range_frac_min": ni["range_frac_min"]})
            log(f"syn{tag} q={q} seed={s} eff_norm={en:.4f} eff_sd={ni['eff_sd']:.4f} raw={e:.4f} range={ni['range_frac']:.3f}")
            if q == 1:
                models[s] = m
    for s in range(SEEDS, Q1_SEEDS):
        f = os.path.join(CACHE, f"nis{tag}_q1_s{s}.pt")
        m = NISPlusNN(x_dim=16, h_dim=1, hidden_dim=64)
        if os.path.exists(f):
            m.load_state_dict(torch.load(f))
        else:
            m, _ = nis.train(x0, x1, 1, seed=s)
            torch.save(m.state_dict(), f)
        models[s] = m
    # orientation: corr with x positive on the training records (replaces run_stage2's wake-positive rule)
    zt = np.concatenate([P[r][ok(r)] for r in train_recs])
    xt = np.concatenate([X[r][ok(r)] for r in train_recs])
    sgn = {s: (1.0 if corr(nis.encode(m, zt)[:, 0].astype(np.float64), xt) >= 0 else -1.0) for s, m in models.items()}
    allz = np.concatenate([P[r][np.isfinite(P[r]).all(1)] for r in val_recs])
    psis = [sgn[s] * nis.encode(m, allz)[:, 0] for s, m in models.items()]
    Rs = np.corrcoef(psis)
    A = np.abs(Rs) - np.eye(len(psis))
    keys = list(models)
    best = keys[int(np.argmax(A.sum(1)))]
    n_agree = int((A[keys.index(best)] > 0.8).sum()) + 1
    rng_frac = {s: float(nis.dei_normalized(models[s], v0, v1, seed=s)[1]["range_frac"]) for s in keys}
    sc = pd.DataFrame([r for r in scan_rows if r["centring"] == ("record" if cent else "none")])
    for col in ("eff", "eff_sd", "eff_raw"):
        sc["delta_" + col] = sc[col] - sc[sc.q == max(QS)][col].mean()
    good = sc[sc.range_frac > 0.05]
    NIS_INFO["psi_syn" + tag] = {
        "pca16_var": round(var16, 3), "val_records": [str(v) for v in val_recs], "n_train_pairs": int(len(x0)),
        "q_star_range_norm": int(good.groupby("q").delta_eff.mean().idxmax()),
        "q_star_sd_norm": int(good.groupby("q").delta_eff_sd.mean().idxmax()),
        "q_star_raw": int(good.groupby("q").delta_eff_raw.mean().idxmax()),
        "delta_eff_by_q": {k: [round(a, 3), round(b, 3)] for k, (a, b) in good.groupby("q").delta_eff.agg(["mean", "std"]).iterrows()},
        "delta_eff_sd_by_q": {k: [round(a, 3), round(b, 3)] for k, (a, b) in good.groupby("q").delta_eff_sd.agg(["mean", "std"]).iterrows()},
        "excluded_collapsed": sc[sc.range_frac <= 0.05][["q", "seed", "range_frac"]].round(4).values.tolist(),
        "q1_seed_r": Rs[np.triu_indices(len(psis), 1)].round(3).tolist(), "q1_range_frac": rng_frac,
        "medoid_seed": int(best), "seeds_agree": f"{n_agree}/{len(keys)}",
        "psi_pc1_r_val": round(corr(psis[keys.index(best)].astype(np.float64), allz[:, 0].astype(np.float64)), 3)}
    log(f"psi_syn{tag}: {NIS_INFO['psi_syn' + tag]}")
    for r in recs:
        o = np.full(len(X[r]), np.nan)
        g = np.isfinite(P[r]).all(1)
        o[g] = nis.encode(models[best], P[r][g])[:, 0]
        OUT[r]["psi_syn" + tag] = o
    sc.to_csv(os.path.join(RES, f"nis_qscan_syn{tag}.csv"), index=False)
    SCANS.append(sc)
pd.concat(SCANS).to_csv(os.path.join(RES, "nis_qscan_syn.csv"), index=False)

# ---------------------------------------------------------------- pooling, orientation, write
NAMES = ["oracle", "oracle_bas", "oracle_emg", "pc1_syn", "pc1_syn_rc", "psi_syn", "psi_syn_rc",
         "psi_real", "pc1_real", "psi_real_nc", "pc1_real_nc", "diag_pcbest_real", "diag_pcbest_real_nc"]
POOL = {}
for n in NAMES:
    v = np.concatenate([OUT[r][n] for r in train_recs])
    if n.startswith(("psi_real", "pc1_real")):
        a, b = 0.0, 1.0   # keep the real pipeline's own CAP pooling
    else:
        a, b = float(np.nanmean(v)), float(np.nanstd(v))
    s = 1.0 if corr((v - a) / b, np.concatenate([X[r] for r in train_recs])) >= 0 else -1.0
    POOL[n], SIGN[n] = (a, b), s
for r in recs:
    o = {n: SIGN[n] * (OUT[r][n] - POOL[n][0]) / POOL[n][1] for n in NAMES}
    o["x"] = np.where(np.isfinite(OUT[r]["oracle"]), X[r], np.nan)
    np.savez_compressed(os.path.join(OUTR, f"{r}.npz"), jumps=J[r], x_full=X[r], **o)
    OUT[r] = o

rows = []
for r in recs:
    for n in ["x"] + NAMES:
        y = OUT[r][n]
        c = corr(y, X[r])
        rows.append({"record": r, "group": group[r], "split": "train" if r in train_recs else "eval", "readout": n,
                     "r": c, "abs_r": abs(c) if np.isfinite(c) else np.nan, "sd": float(np.nanstd(y)),
                     "mean": float(np.nanmean(y)), "sign": SIGN.get(n, 1.0)})
fid = pd.DataFrame(rows)
fid.to_csv(os.path.join(RES, "fidelity.csv"), index=False)


def between_share(rs, n):
    ys = [OUT[r][n][np.isfinite(OUT[r][n])] for r in rs]
    allv = np.concatenate(ys)
    tot = allv.var()
    bw = sum(len(y) * (y.mean() - allv.mean()) ** 2 for y in ys) / len(allv)
    return float(bw / tot) if tot > 0 else np.nan


summ = []
ev_dyn = [r for r in eval_recs if group[r] != "CONST"]
for n in ["x"] + NAMES:
    f = fid[(fid.readout == n) & (fid.split == "eval") & (fid.group != "CONST")]
    pooled = corr(np.concatenate([OUT[r][n] for r in ev_dyn]), np.concatenate([X[r] for r in ev_dyn]))
    summ.append({"readout": n, "median_abs_r_eval": f.abs_r.median(), "min_abs_r_eval": f.abs_r.min(),
                 "pooled_r_eval": pooled, "between_share_eval": between_share(ev_dyn, n),
                 "between_share_train": between_share(train_recs, n), "sign": SIGN.get(n, 1.0)})
pd.DataFrame(summ).to_csv(os.path.join(RES, "readout_summary.csv"), index=False)

DEF = {
    "x": ("hidden state (truth)", "none", True),
    "oracle": ("ridge of the full 512-d embedding on x (penalty by leave-one-record-out)", "synthetic train", True),
    "oracle_bas": ("ridge of the BAS block (dims 0-127) on x", "synthetic train", True),
    "oracle_emg": ("ridge of the EMG block (dims 384-511) on x", "synthetic train", True),
    "pc1_syn": ("PC1 of PCA16 on the training records' embeddings", "synthetic train", False),
    "pc1_syn_rc": ("PC1 of PCA16 after removing each record's mean embedding", "synthetic train", False),
    "psi_syn": ("NIS+ q=1 medoid of 5 seeds on synthetic PCA16 (run_stage2 settings)", "synthetic train", False),
    "psi_syn_rc": ("as psi_syn, record-centred embeddings", "synthetic train", False),
    "psi_real": ("frozen stage2_cap_global_v3 PCA16 + NIS+ seed 1, CAP pooling", "real CAP", False),
    "pc1_real": ("PC1 of the frozen stage2_cap_global_v3 PCA16, CAP pooling", "real CAP", False),
    "psi_real_nc": ("frozen stage2_cap_global_v3_nightcentred PCA16 + NIS+ seed 2, record mean removed", "real CAP", False),
    "pc1_real_nc": ("PC1 of the frozen night-centred PCA16, record mean removed", "real CAP", False),
    "diag_pcbest_real": ("diagnostic: real uncentred PC with largest training |r| with x", "real CAP", True),
    "diag_pcbest_real_nc": ("diagnostic: real night-centred PC with largest training |r| with x", "real CAP", True),
}
pd.DataFrame([{"name": n, "definition": d, "fitted_on": f,
               "uses_x": u, "sign_applied": SIGN.get(n, 1.0)} for n, (d, f, u) in DEF.items()]).to_csv(
    os.path.join(RES, "readouts.csv"), index=False)
json.dump({"train_records": train_recs, "n_records": len(recs), "oracle": ORACLE, "real_check": REAL_CHECK,
           "diag": INFO, "nis": NIS_INFO, "pool": POOL, "sign": SIGN}, open(os.path.join(RES, "readouts_info.json"), "w"),
          indent=1, default=str)
log(pd.DataFrame(summ).round(3).to_string())
