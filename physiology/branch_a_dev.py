"""Descriptive summary of the learned readouts on the ANPHY development participants.

For each front-end variant (embed_local.py) and each frozen CAP ruler: how psi and PC1 are
distributed over the scored stages, and how much psi changes between variants. Stage labels are the
only outside quantity used; no slow-wave target is involved. Development participants only.

    python branch_a_dev.py

Writes results/gate0/branch_a_dev.csv and results/gate0/branch_a_dev_variants.csv.
"""
import csv
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from src.learned.ruler import load_ruler  # noqa: E402

CACHE = os.environ.get("PHYSIO_CACHE", "/home/ronald/research/cache/physiology")
OUT = os.path.join(HERE, "results", "gate0")
STAGES = ["W", "N1", "N2", "N3", "R"]
RULERS = ("cap_nightcentred", "cap_uncentred")
WIN = 60


def eta2(x, g):
    """Share of the variance of x between the groups in g."""
    x = x - x.mean()
    between = sum((g == k).sum() * x[g == k].mean() ** 2 for k in np.unique(g))
    return float(between / (x ** 2).sum())


def phase_r2(x):
    """Share of the variance of x explained by token position within a 60-token chunk
    (real-data/reduce.py::phase_r2, for one series)."""
    ok = np.isfinite(x)
    ph = np.arange(len(x))[ok] % WIN
    x = x[ok] - x[ok].mean()
    means = np.array([x[ph == k].mean() for k in range(WIN)])
    return float((means[ph] ** 2).sum() / (x ** 2).sum())


def within_stage(x, g):
    out = x.copy()
    for k in np.unique(g):
        out[g == k] -= x[g == k].mean()
    return out


def main():
    with open(os.path.join(OUT, "split.json")) as f:
        development = json.load(f)["development"]
    root = os.path.join(CACHE, "anphy")
    variants = sorted(v for v in os.listdir(root) if os.path.isdir(os.path.join(root, v, "emb")))
    rulers = {n: load_ruler(os.path.join(HERE, "rulers", f"{n}.json"), REPO) for n in RULERS}
    rows, psi = [], {}
    for v, p in itertools.product(variants, development):
        path = os.path.join(root, v, "emb", f"{p}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path)
        with open(os.path.join(root, v, "log", f"{p}.json")) as f:
            log = json.load(f)
        stage = d["stage"].astype(int)
        for name, ruler in rulers.items():
            y, z = ruler.apply(d["centre"], "psi")
            pc1, _ = ruler.apply(d["centre"], "pc1")
            yk, _ = ruler.apply(d["chunk"], "psi_chunk")
            ok = np.isfinite(y) & (stage >= 0)
            psi[v, name, p] = (y, ok, stage)
            row = {"variant": v, "ruler": name, "participant": p, "n_tok": len(y),
                   "valid_fraction": round(float(np.isfinite(y).mean()), 4),
                   "psi_mean": round(float(y[ok].mean()), 3), "psi_sd": round(float(y[ok].std()), 3),
                   **{f"psi_median_{s}": round(float(np.median(y[ok & (stage == k)])), 3) if (ok & (stage == k)).any()
                      else "" for k, s in enumerate(STAGES)},
                   "eta2_stage_psi": round(eta2(y[ok], stage[ok]), 4),
                   "eta2_stage_pc1": round(eta2(pc1[ok], stage[ok]), 4),
                   "r_psi_pc1": round(float(np.corrcoef(y[ok], pc1[ok])[0, 1]), 3),
                   "phase_r2_psi_centre": round(phase_r2(y), 4),
                   "phase_r2_psi_chunk": round(phase_r2(yk), 4),
                   "max_line_share_at_128hz": max(log["line_share_at_128hz"].values()),
                   "seconds": log["seconds"]}
            rows.append(row)
    pairs = []
    for name, p in itertools.product(RULERS, development):
        for a, b in itertools.combinations(variants, 2):
            if (a, name, p) not in psi or (b, name, p) not in psi:
                continue
            (ya, oka, st), (yb, okb, _) = psi[a, name, p], psi[b, name, p]
            ok = oka & okb
            pairs.append({"ruler": name, "participant": p, "variant_a": a, "variant_b": b,
                          "r": round(float(np.corrcoef(ya[ok], yb[ok])[0, 1]), 4),
                          "r_within_stage": round(float(np.corrcoef(within_stage(ya[ok], st[ok]),
                                                                     within_stage(yb[ok], st[ok]))[0, 1]), 4)})
    for fname, data in (("branch_a_dev.csv", rows), ("branch_a_dev_variants.csv", pairs)):
        if data:
            with open(os.path.join(OUT, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(data[0]))
                w.writeheader()
                w.writerows(data)
    med = lambda xs: round(float(np.median(xs)), 3)
    print("median over development participants")
    for name in RULERS:
        for v in variants:
            sub = [r for r in rows if r["variant"] == v and r["ruler"] == name]
            if sub:
                print(f"  {name:17s} {v:11s} n={len(sub)} eta2 psi {med([r['eta2_stage_psi'] for r in sub])}"
                      f" pc1 {med([r['eta2_stage_pc1'] for r in sub])}; psi by stage "
                      + " ".join(f"{s} {med([r[f'psi_median_{s}'] for r in sub])}" for s in STAGES)
                      + f"; psi mean {med([r['psi_mean'] for r in sub])} sd {med([r['psi_sd'] for r in sub])}")
    for name in RULERS:
        for a, b in itertools.combinations(variants, 2):
            sub = [r for r in pairs if r["ruler"] == name and r["variant_a"] == a and r["variant_b"] == b]
            if sub:
                print(f"  {name:17s} {a} vs {b}: r {med([r['r'] for r in sub])} "
                      f"(min {min(r['r'] for r in sub)}), within stage {med([r['r_within_stage'] for r in sub])} "
                      f"(min {min(r['r_within_stage'] for r in sub)})")


if __name__ == "__main__":
    main()
