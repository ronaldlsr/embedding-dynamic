"""Shared PCA baseline and checks on the SleepFM embeddings (Liu et al. step before NIS+).

    python reduce.py fit      # streaming covariance over all centre embeddings -> pca.npz
    python reduce.py project  # 16 PCs per record for centre and chunk -> $RD_OUT/pcs/<record>.npz
    python reduce.py check    # clock-artefact R^2, variance explained, PC1 variance by stage -> reduce_summary.csv

Liu et al. use the leading 16 PCs of the 512-d joint embedding as the
microscopic state X_t (60.4% of variance in their primary cohort), then a
1-D NIS+ bottleneck. Here PCA is shared across all records and datasets.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

OUT = os.environ.get("RD_OUT", "/tmp/rd")
HERE = os.path.dirname(os.path.abspath(__file__))
K = 16
WIN = 60
STAGES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R"}


def records():
    return sorted(glob.glob(f"{OUT}/emb/*.npz"))


def dataset_of(rec):
    return "cap" if rec[0].islower() else ("edfx_sc" if rec.startswith("SC") else "edfx_st")


def valid(x):
    return np.isfinite(x).all(1)


def fit():
    n, s, ss = 0, np.zeros(512), np.zeros((512, 512))
    for f in records():
        x = np.load(f)["centre"].astype(np.float64)
        x = x[valid(x)]
        n += len(x)
        s += x.sum(0)
        ss += x.T @ x
    mu = s / n
    cov = ss / n - np.outer(mu, mu)
    w, v = np.linalg.eigh(cov)
    w, v = w[::-1], v[:, ::-1]
    np.savez(os.path.join(HERE, "pca.npz"), mean=mu, components=v[:, :128].T, eigvals=w, n=n)
    cum = np.cumsum(w) / w.sum()
    print(f"n tokens {n}; variance explained by 16/32/128 PCs: {cum[15]:.3f} {cum[31]:.3f} {cum[127]:.3f}")


def project():
    p = np.load(os.path.join(HERE, "pca.npz"))
    mu, C = p["mean"], p["components"][:K]
    os.makedirs(f"{OUT}/pcs", exist_ok=True)
    for f in records():
        d = np.load(f)
        z = {k: ((d[k].astype(np.float64) - mu) @ C.T).astype(np.float32) for k in ("centre", "chunk")}
        np.savez(f"{OUT}/pcs/{os.path.basename(f)}", **z, stage=d["stage"], aphase=d["aphase"])


def phase_r2(z):
    """Share of variance of each PC explained by token position within the 60-token chunk."""
    ok = valid(z)
    ph = np.arange(len(z))[ok] % WIN
    z = z[ok] - z[ok].mean(0)
    means = np.stack([z[ph == k].mean(0) for k in range(WIN)])
    return (means[ph] ** 2).sum(0) / (z ** 2).sum(0)


def check():
    p = np.load(os.path.join(HERE, "pca.npz"))
    cum = np.cumsum(p["eigvals"]) / p["eigvals"].sum()
    rows = []
    for f in sorted(glob.glob(f"{OUT}/pcs/*.npz")):
        rec = os.path.basename(f)[:-4]
        d = np.load(f)
        r_c, r_k = phase_r2(d["centre"]), phase_r2(d["chunk"])
        z = d["centre"][:, 0]
        st = d["stage"]
        row = {"record": rec, "dataset": dataset_of(rec), "n_tok": len(z),
               "phaseR2_PC1_chunk": r_k[0], "phaseR2_PC1_centre": r_c[0],
               "phaseR2_mean16_chunk": r_k.mean(), "phaseR2_mean16_centre": r_c.mean()}
        for c, s in STAGES.items():
            m = (st == c) & np.isfinite(z)
            row[f"var_PC1_{s}"] = z[m].var() if m.sum() > 30 else np.nan
            row[f"mean_PC1_{s}"] = z[m].mean() if m.sum() > 30 else np.nan
        rows.append(row)
    with open(os.path.join(HERE, "reduce_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    df = pd.DataFrame(rows)
    summ = {"variance_explained_16_32_128": [cum[15], cum[31], cum[127]],
            "n_records": len(df)}
    for ds, g in df.groupby("dataset"):
        summ[ds] = {k: float(np.nanmedian(g[k])) for k in df.columns if k.startswith(("phaseR2", "var_PC1", "mean_PC1"))}
        summ[ds]["n"] = len(g)
    json.dump(summ, open(os.path.join(HERE, "reduce_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    {"fit": fit, "project": project, "check": check}[sys.argv[1]]()
