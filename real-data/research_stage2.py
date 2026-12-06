"""Research analyses on the frozen-ruler stage 2 outputs.

    python research_stage2.py stage2_cap_global_v3 [stage2_st_global_v2]

1. Temazepam - placebo on the given ruler, and side by side with a second ruler.
2. CAP diagnosis groups against "no pathology" (Mann-Whitney, BH-FDR within readout).
3. Jump events (|z| > 3 on lag-1 residuals) against CAP A-phases and hypnogram stage
   changes: per-night enrichment ratio P(event | jump) / P(event), NREM only for A-phases.
4. Stage ordering of psi on each dataset.
Writes CSVs, research_summary.json and figures into <ruler>/research/.
"""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "stage2_cap_global_v3")
CMP = os.path.join(HERE, sys.argv[2]) if len(sys.argv) > 2 else None
OUTD = os.path.join(RES, "research")
os.makedirs(OUTD, exist_ok=True)
fits = pd.read_csv(os.path.join(RES, "km_nights.csv"))
f1 = fits[fits.lag == 1]
MEAS = ["jump_rate_thr_per_h", "jump_rate_mix_per_h", "d0", "D2_const", "d2", "relax_time_s",
        "well_depth_Veff", "kurtosis_ratio", "closure_R2", "NAW"]
STN = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R"}
summary = {}


def bh(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1)
    return out


# 1. temazepam on this ruler and the comparison ruler
def tem(f):
    rows = []
    g = f[f.dataset == "edfx_st"]
    for kind, gg in g.groupby("readout"):
        for m in MEAS:
            p = gg.pivot_table(index="subject", columns="condition", values=m).dropna()
            d = p.temazepam - p.placebo
            if len(d) < 5 or (d == 0).all():
                continue
            rows.append({"readout": kind, "measure": m, "n": len(d), "placebo": p.placebo.median(),
                         "temazepam": p.temazepam.median(), "n_lower": int((d < 0).sum()),
                         "p_two_sided": stats.wilcoxon(d).pvalue})
    return pd.DataFrame(rows)


T = tem(f1)
if CMP:
    c = pd.read_csv(os.path.join(CMP, "km_nights.csv"))
    T = T.merge(tem(c[c.lag == 1]), on=["readout", "measure"], how="left", suffixes=("", "_st_ruler"))
T.to_csv(os.path.join(OUTD, "temazepam_by_ruler.csv"), index=False)

# 2. CAP groups vs no pathology
rows = []
cap = f1[f1.dataset == "cap"]
for kind, g in cap.groupby("readout"):
    ref = g[g.group == "no pathology"]
    for grp in ["nfle", "ins", "narco"]:
        x = g[g.group == grp]
        for m in MEAS:
            a, b = x[m].dropna(), ref[m].dropna()
            if len(a) < 4 or len(b) < 4:
                continue
            rows.append({"readout": kind, "group": grp, "measure": m, "n": len(a), "n_ref": len(b),
                         "median": a.median(), "median_ref": b.median(),
                         "p": stats.mannwhitneyu(a, b).pvalue})
G = pd.DataFrame(rows)
G["q_bh"] = np.nan
for kind in G.readout.unique():
    s = G.readout == kind
    G.loc[s, "q_bh"] = bh(G.loc[s, "p"])
G.to_csv(os.path.join(OUTD, "cap_groups.csv"), index=False)

# 3. jumps vs A-phases and stage changes
rows = []
for _, r in f1[f1.readout.isin(["psi", "pc1"])].iterrows():
    fn = os.path.join(RES, "psi", f"{r.record}.npz")
    if not os.path.exists(fn) or not np.isfinite(r.get("d0", np.nan)):
        continue
    z = np.load(fn)
    x, st, ap = z[r.readout].astype(float), z["stage"], z["aphase"]
    x0, x1 = x[:-1], x[1:]
    ok = np.isfinite(x0) & np.isfinite(x1)
    D1 = r.drift_c0 + r.drift_c1 * x0 + r.drift_c3 * x0 ** 3
    D2 = np.maximum(1e-12, r.d0 + r.d1 * x0 + r.d2 * x0 ** 2)
    zz = (x1 - x0 - D1 * 5.0) / np.sqrt(2 * D2 * 5.0)
    jump = ok & (np.abs(zz) > 3)
    change = np.r_[st[1:] != st[:-1]] & (st[1:] >= 0) & (st[:-1] >= 0)
    # A-phase at t or t+1 (token where the jump lands)
    aph = (ap[:-1] > 0) | (ap[1:] > 0)
    nrem = np.isin(st[:-1], [1, 2, 3])
    row = {"record": r.record, "dataset": r.dataset, "group": r.group, "readout": r.readout,
           "n_jumps": int(jump.sum())}
    if jump.sum() >= 5:
        base = change[ok].mean()
        row["stage_change_enrich"] = change[jump].mean() / base if base > 0 else np.nan
        row["jump_up_frac"] = float((zz[jump] > 0).mean())
        if r.dataset == "cap" and (ap > 0).any():
            jn = jump & nrem
            if jn.sum() >= 5:
                base = aph[ok & nrem].mean()
                row["aphase_enrich"] = aph[jn].mean() / base if base > 0 else np.nan
                for k in (1, 2, 3):
                    a = (ap[:-1] == k) | (ap[1:] == k)
                    b = a[ok & nrem].mean()
                    row[f"A{k}_enrich"] = a[jn].mean() / b if b > 0 else np.nan
    rows.append(row)
J = pd.DataFrame(rows)
J.to_csv(os.path.join(OUTD, "jump_events.csv"), index=False)
enr = {}
for kind, g in J.groupby("readout"):
    for col in ["stage_change_enrich", "aphase_enrich", "A1_enrich", "A2_enrich", "A3_enrich"]:
        v = g[col].dropna() if col in g else pd.Series(dtype=float)
        v = v[v > 0]
        if len(v) >= 5:
            enr[f"{kind}:{col}"] = {"n": len(v), "median": round(float(v.median()), 2),
                                    "p_log_gt0": float(stats.wilcoxon(np.log(v), alternative="greater").pvalue)}
summary["jump_enrichment"] = enr

# 4. stage ordering of psi
so = {}
for ds in ["cap", "edfx_st", "edfx_sc"]:
    vals = {s: [] for s in STN.values()}
    for rec in f1[(f1.dataset == ds) & (f1.readout == "psi")].record:
        z = np.load(os.path.join(RES, "psi", f"{rec}.npz"))
        for c, s in STN.items():
            m = (z["stage"] == c) & np.isfinite(z["psi"])
            if m.sum() > 30:
                vals[s].append(float(z["psi"][m].mean()))
    so[ds] = {s: round(float(np.median(v)), 3) for s, v in vals.items() if v}
summary["psi_median_by_stage"] = so

# 5. between-night offset vs within-night dynamics, and within-night stage separation
vd, rows = {}, []
for rec in f1[f1.readout == "psi"].record:
    z = np.load(os.path.join(RES, "psi", f"{rec}.npz"))
    st = z["stage"]
    for k in ("psi", "pc1"):
        x = z[k].astype(float)
        ok = np.isfinite(x) & np.isin(st, [0, 1, 2, 3, 4])
        x, s_ = x[ok], st[ok]
        mu = x.mean()
        eta = sum((s_ == c).sum() * (x[s_ == c].mean() - mu) ** 2 for c in range(5) if (s_ == c).any()) / ((x - mu) ** 2).sum()
        wn3 = (x[s_ == 0].mean() - x[s_ == 3].mean()) / x.std() if (s_ == 0).sum() > 30 and (s_ == 3).sum() > 30 else np.nan
        rows.append({"record": rec, "dataset": f1[f1.record == rec].dataset.iloc[0], "readout": k,
                     "night_mean": mu, "night_var": x.var(), "stage_eta2": eta, "wake_minus_N3_sd": wn3})
V = pd.DataFrame(rows)
V.to_csv(os.path.join(OUTD, "night_variance.csv"), index=False)
for k, g in V.groupby("readout"):
    b, w = g.night_mean.var(), g.night_var.mean()
    vd[k] = {"between_night_share": round(float(b / (b + w)), 3),
             "stage_eta2_median_by_dataset": g.groupby("dataset").stage_eta2.median().round(3).to_dict(),
             "wake_minus_N3_sd_median_by_dataset": g.groupby("dataset").wake_minus_N3_sd.median().round(3).to_dict()}
summary["variance_decomposition"] = vd

# figures
sc = pd.read_csv(os.path.join(RES, "nis_qscan.csv"))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
for col, lab in (("delta_eff", "range-normalized"), ("delta_eff_sd", "SD-normalized"), ("delta_eff_raw", "raw")):
    g = sc.groupby("q")[col]
    ax[0].errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", capsize=3, label=lab)
ax[0].set_xscale("log", base=2)
ax[0].set_xticks(sorted(sc.q.unique()), [str(q) for q in sorted(sc.q.unique())])
ax[0].axhline(0, color="k", lw=0.5)
ax[0].set_xlabel("q")
ax[0].set_ylabel("Δeff(q) = eff(q) − eff(16)")
ax[0].legend(fontsize=7)
ax[0].set_title("NIS+ q-scan (CAP ruler)", fontsize=9)
g = f1[(f1.dataset == "edfx_st") & (f1.readout == "pc1")].pivot_table(index="subject", columns="condition",
                                                                       values="jump_rate_mix_per_h")
for _, rr in g.iterrows():
    ax[1].plot([0, 1], [rr.placebo, rr.temazepam], color="0.6", lw=0.8)
ax[1].boxplot([g.placebo.dropna(), g.temazepam.dropna()], positions=[0, 1], widths=0.3)
ax[1].set_xticks([0, 1], ["placebo", "temazepam"])
ax[1].set_ylabel("mixture jump rate per h (PC1)")
ax[1].set_title("Temazepam, 22 pairs", fontsize=9)
gg = cap[cap.readout == "psi"]
order = ["no pathology", "nfle", "ins", "narco"]
ax[2].boxplot([gg[gg.group == o].relax_time_s.dropna() for o in order], widths=0.5)
ax[2].set_xticks(range(1, 5), ["none", "NFLE", "insomnia", "narcolepsy"])
ax[2].set_ylabel("psi relaxation time (s)")
ax[2].set_yscale("log")
ax[2].set_title("CAP groups", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(OUTD, "fig_summary.png"), dpi=160)

# example night: psi with hypnogram and jumps
rec = "n1" if os.path.exists(os.path.join(RES, "psi", "n1.npz")) else f1[f1.dataset == "cap"].record.iloc[0]
z = np.load(os.path.join(RES, "psi", f"{rec}.npz"))
r = f1[(f1.record == rec) & (f1.readout == "psi")].iloc[0]
x = z["psi"].astype(float)
t = np.arange(len(x)) * 5 / 3600
D1 = r.drift_c0 + r.drift_c1 * x[:-1] + r.drift_c3 * x[:-1] ** 3
D2 = np.maximum(1e-12, r.d0 + r.d1 * x[:-1] + r.d2 * x[:-1] ** 2)
zz = (x[1:] - x[:-1] - D1 * 5) / np.sqrt(2 * D2 * 5)
jmp = np.where(np.abs(zz) > 3)[0]
fig, ax = plt.subplots(3, 1, figsize=(11, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1, 0.6]})
ax[0].plot(t, x, lw=0.4, color="C0")
ax[0].plot(t[jmp + 1], x[jmp + 1], "r.", ms=3, label="|z| > 3")
ax[0].set_ylabel("psi (pooled SD)")
ax[0].legend(fontsize=7, loc="upper right")
ax[0].set_title(f"{rec}: psi on the frozen CAP ruler", fontsize=9)
stv = z["stage"].astype(float)
stv[stv < 0] = np.nan
lvl = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
ax[1].step(t, [lvl.get(int(s), np.nan) if np.isfinite(s) else np.nan for s in stv], lw=0.6, color="k")
ax[1].set_yticks([0, 1, 2, 3, 4], ["N3", "N2", "N1", "R", "W"], fontsize=7)
ax[2].fill_between(t, 0, (z["aphase"] > 0).astype(float), step="mid", color="C1", lw=0)
ax[2].set_yticks([])
ax[2].set_ylabel("A-phase", fontsize=7)
ax[2].set_xlabel("hours")
fig.tight_layout()
fig.savefig(os.path.join(OUTD, "fig_example_night.png"), dpi=160)

json.dump(summary, open(os.path.join(OUTD, "research_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
