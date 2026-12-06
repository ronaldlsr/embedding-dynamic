"""Seed audit of the q = 1 NIS+ coordinate on a frozen ruler.

    RULER=stage2_cap_global_v3_nightcentred CENTER=night python seed_audit.py

Trains N_SEEDS q = 1 encoders on the ruler's PCA state (same pairs recipe as run_stage2)
and reports, per seed: within-night stage eta^2 and wake - N3 separation (night-level SD
units) on CAP and telemetry nights, the fraction of the tanh range used, and the
range-normalized EI. Agreement between seeds is |r| of psi on held-out tokens.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

import nis

torch.set_num_threads(int(os.environ.get("THREADS", "2")))
OUT = os.environ.get("RD_OUT", "/tmp/rd")
HERE = os.path.dirname(os.path.abspath(__file__))
RUL = os.path.join(HERE, os.environ.get("RULER", "stage2_cap_global_v3_nightcentred"))
CENTER = os.environ.get("CENTER", "night")
NS = int(os.environ.get("N_SEEDS", "8"))
meta = pd.read_csv(os.path.join(HERE, "subjects.csv")).set_index("record")
R = np.load(os.path.join(RUL, "ruler.npz"))
recs = [r for r in meta.index if meta.loc[r, "dataset"] in ("cap", "edfx_st") and os.path.exists(f"{OUT}/emb/{r}.npz")]


def pcs(r):
    d = np.load(f"{OUT}/emb/{r}.npz")
    x = d["centre"].astype(np.float64)
    if CENTER == "night":
        x = x - np.nanmean(x[np.isfinite(x).all(1)], 0)
    return (((x - R["mu"]) @ R["C"].T - R["zm"]) / R["zs"]).astype(np.float32), d["stage"]


P = {r: pcs(r) for r in recs}
cap = [r for r in recs if meta.loc[r, "dataset"] == "cap"]
rng = np.random.default_rng(0)
order = rng.permutation(cap)
fit = list(order[max(2, len(order) // 5):])
a, b = [], []
for r in fit:
    z = P[r][0]
    ok = np.isfinite(z[:-1]).all(1) & np.isfinite(z[1:]).all(1)
    a.append(z[:-1][ok]); b.append(z[1:][ok])
a, b = np.concatenate(a), np.concatenate(b)
i = rng.choice(len(a), min(100000, len(a)), replace=False)
x0, x1 = a[i], b[i]
ev = rng.choice(len(a), 20000, replace=False)


def stage_stats(psi_by_rec):
    out = {}
    for ds in ("cap", "edfx_st"):
        eta, wn3 = [], []
        for r, (p, st) in psi_by_rec.items():
            if meta.loc[r, "dataset"] != ds:
                continue
            ok = np.isfinite(p) & np.isin(st, [0, 1, 2, 3, 4])
            x, s = p[ok], st[ok]
            mu = x.mean()
            eta.append(sum((s == c).sum() * (x[s == c].mean() - mu) ** 2 for c in range(5) if (s == c).any()) / ((x - mu) ** 2).sum())
            if (s == 0).sum() > 30 and (s == 3).sum() > 30:
                wn3.append((x[s == 0].mean() - x[s == 3].mean()) / x.std())
        out[ds] = (float(np.median(eta)), float(np.median(np.abs(wn3))))
    return out


rows, held = [], []
for s in range(NS):
    m, _ = nis.train(x0, x1, 1, seed=s)
    e, info = nis.dei_normalized(m, a[ev], b[ev], seed=s)
    pr = {}
    for r, (z, st) in P.items():
        p = np.full(len(z), np.nan)
        ok = np.isfinite(z).all(1)
        p[ok] = nis.encode(m, z[ok])[:, 0]
        pr[r] = (p, st)
    ss = stage_stats(pr)
    held.append(nis.encode(m, a[ev])[:, 0])
    rows.append({"seed": s, "eff_norm": e, "range_frac": info["range_frac"],
                 "eta2_cap": ss["cap"][0], "abs_wake_N3_cap": ss["cap"][1],
                 "eta2_st": ss["edfx_st"][0], "abs_wake_N3_st": ss["edfx_st"][1]})
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
C = np.abs(np.corrcoef(held))
df.to_csv(os.path.join(RUL, "seed_audit.csv"), index=False)
np.savetxt(os.path.join(RUL, "seed_audit_abs_r.csv"), C, delimiter=",", fmt="%.3f")
good = df.range_frac > 0.05
summ = {"n_seeds": NS, "collapsed": int((~good).sum()),
        "corr_eff_vs_eta2_cap": float(np.corrcoef(df.eff_norm[good], df.eta2_cap[good])[0, 1]),
        "best_eff_seed": int(df[good].eff_norm.idxmax()), "best_eta2_seed": int(df[good].eta2_cap.idxmax())}
json.dump(summ, open(os.path.join(RUL, "seed_audit.json"), "w"), indent=1)
print(df.round(3).to_string()); print(np.round(C, 2)); print(summ)
