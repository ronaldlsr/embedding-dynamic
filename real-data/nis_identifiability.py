"""Is the 1-D NIS+ coordinate identifiable? q = 1 encoders across seeds and input scalings.

NORM=pc     each of the 16 PCs z-scored (equal weight to every direction)
NORM=global PCs divided by one common scale (keeps the PCA variance ratios)
Reports cross-seed |r| of psi, |r| with PC1 to PC3, and the stage separation of psi.
"""
import json, os, sys
import numpy as np, pandas as pd, torch
import nis
torch.set_num_threads(1)
OUT = os.environ.get("RD_OUT", "/tmp/rd"); HERE = os.path.dirname(os.path.abspath(__file__))
meta = pd.read_csv(os.path.join(HERE, "subjects.csv")).set_index("record")
recs = [r for r in meta.index if meta.loc[r, "dataset"] == "edfx_st" and os.path.exists(f"{OUT}/emb/{r}.npz")]
D = {r: np.load(f"{OUT}/emb/{r}.npz") for r in recs}
X = np.concatenate([D[r]["centre"][np.isfinite(D[r]["centre"]).all(1)].astype(np.float64) for r in recs])
mu = X.mean(0); w, v = np.linalg.eigh(np.cov(X.T)); C = v[:, ::-1][:, :16].T
Zall = (X - mu) @ C.T; zm, zs = Zall.mean(0), Zall.std(0); del X, Zall
rng = np.random.default_rng(0)
a, b, st = [], [], []
for r in recs:
    x = D[r]["centre"].astype(np.float64); z = (x - mu) @ C.T - zm
    ok = np.isfinite(z[:-1]).all(1) & np.isfinite(z[1:]).all(1)
    a.append(z[:-1][ok]); b.append(z[1:][ok]); st.append(D[r]["stage"][:-1][ok])
a, b, st = np.concatenate(a), np.concatenate(b), np.concatenate(st)
i = rng.choice(len(a), 50000, replace=False); e = rng.choice(len(a), 30000, replace=False)
res = {}
for norm in ["pc", "global"]:
    scale = zs if norm == "pc" else np.full(16, zs[0])
    A, B, E = (a / scale).astype(np.float32), (b / scale).astype(np.float32), (a[e] / scale).astype(np.float32)
    psis = []
    for s in range(int(os.environ.get("SEEDS", "4"))):
        m, _ = nis.train(A[i], B[i], 1, seed=s)
        psis.append(nis.encode(m, E)[:, 0]); print(norm, s, flush=True)
    R = np.abs(np.corrcoef(psis)); off = R[np.triu_indices(len(psis), 1)]
    pcr = [[abs(np.corrcoef(p, a[e][:, k])[0, 1]) for k in range(3)] for p in psis]
    sep = []
    for p in psis:  # eta^2 of psi by stage
        g = [p[st[e] == c] for c in range(5) if (st[e] == c).sum() > 50]
        sep.append(sum(len(x) * (x.mean() - p.mean()) ** 2 for x in g) / ((p - p.mean()) ** 2).sum())
    res[norm] = {"seed_abs_r_mean": float(off.mean()), "seed_abs_r_min": float(off.min()),
                 "abs_r_PC1_PC2_PC3": np.round(np.mean(pcr, 0), 3).tolist(),
                 "stage_eta2_mean": float(np.mean(sep))}
    print(norm, res[norm], flush=True)
json.dump(res, open(os.path.join(HERE, "nis_identifiability.json"), "w"), indent=1)
