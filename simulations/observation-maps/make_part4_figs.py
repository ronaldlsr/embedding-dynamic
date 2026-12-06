"""Figures 11 to 13 (Part 4): second-system trend check, encoder variants, calibration."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "axes.titlesize": 10.5})
LAB = {"ID": "identity", "W20": "window 20", "G20": "Gauss 0.2", "TANH1": "tanh(x)", "SINH": "sinh(x)"}
COL = {"ID": "#1b344a", "W20": "#d9993b", "G20": "#a8431a", "TANH1": "#6a4c9c", "SINH": "#3b8f8f"}

# ---- Figure 11: second and third system
t = pd.read_csv(HERE/"trend_check2.csv"); s2 = t[t.system.str.startswith("S2")]; s3 = t[t.system.str.startswith("S3")]
fig, ax = plt.subplots(2, 2, figsize=(11.2, 8))
L2 = [0., .1, .2]; L3 = [.025, .05, .1]
a = ax[0, 0]; a.plot(L2, L2, ":", color="k", label="Truth")
for m in LAB: a.plot(L2, [s2[(s2["map"] == m) & (s2.level == v)].d2.median() for v in L2], "-o", ms=4, color=COL[m], label=LAB[m])
a.set(xticks=L2, xlabel="True d$_2$", ylabel="Fitted d$_2$", title="A  S2: fitted d$_2$"); a.legend(fontsize=7.5, ncol=2)
a = ax[0, 1]
for m in LAB: a.plot(L2, [(s2[(s2["map"] == m) & (s2.level == v)].d2 > 0).mean()*100 for v in L2], "-o", ms=4, color=COL[m], label=LAB[m])
a.set(xticks=L2, xlabel="True d$_2$", ylabel="Seeds with d$_2$ > 0 (%)", title="B  S2: share of seeds with positive d$_2$", ylim=(-5, 105)); a.legend(fontsize=7.5, loc="center right")
a = ax[1, 0]; a.plot(L3, L3, ":", color="k", label="True jump rate")
for m in LAB: a.plot(L3, [s3[(s3["map"] == m) & (s3.level == v)].flag_rate.median() for v in L3], "-o", ms=4, color=COL[m], label=LAB[m])
a.set(xscale="log", yscale="log", xticks=L3, xticklabels=["0.025", "0.05", "0.1"], xlabel="True jump rate", ylabel="Flags per time unit",
      title="C  S3: threshold flags"); a.minorticks_off(); a.legend(fontsize=7.5, ncol=2, loc="upper right"); a.set_ylim(.015, 8)
a = ax[1, 1]
for m in LAB: a.plot(L3, [s3[(s3["map"] == m) & (s3.level == v)].t2.median() for v in L3], "-o", ms=4, color=COL[m], label=LAB[m])
a.set(xscale="log", xticks=L3, xticklabels=["0.025", "0.05", "0.1"], xlabel="True jump rate", ylabel="Implied timescale t$_2$ (lag 2.4)",
      title="D  S3: slowest timescale"); a.minorticks_off(); a.legend(fontsize=7.5)
fig.suptitle("Figure 11 | Trend check on S2 (noise curvature) and S3 (jump rate)", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE/"fig11_trend_second_system.png", dpi=150); plt.close(fig)

# ---- Figure 12: encoder variants
p = HERE/"encoder_check2.csv"
if p.exists():
    e = pd.read_csv(p); e = e[e.kind == "target"]
    names = ["PC1", "AE-w1", "AE-w3", "AE-w6", "SLOW-w1", "LIN-w1"]
    lab = {"PC1": "PC1", "AE-w1": "AE, 1 frame", "AE-w3": "AE, 3 frames", "AE-w6": "AE, 6 frames", "SLOW-w1": "AE + slowness", "LIN-w1": "linear AE"}
    cc = {"PC1": "#555", "AE-w1": "#c0392b", "AE-w3": "#e67e22", "AE-w6": "#d4ac0d", "SLOW-w1": "#2a9d8f", "LIN-w1": "#1b344a"}
    Ds = [0.25, 0.125, 0.0833]; xt = [1, 2, 3]
    fig, ax = plt.subplots(2, 2, figsize=(11.2, 8)); g = e[e.lift == "PNL"]
    for k, (col, yl, tt) in enumerate([("bod", "Fitted barrier / d$_0$", "A  Tanh lift: barrier relative to noise"), ("t2", "Implied timescale t$_2$ (lag 2.4)", "B  Tanh lift: slowest timescale")]):
        a = ax[0, k]
        if col == "bod": a.plot([1, 3], [1, 3], ":", color="k", label="Truth")
        else: a.plot(xt, [g[g.D == D].t2_exact.iloc[0] for D in Ds], ":", color="k", label="Exact")
        for n in names:
            h = g[g.model == n]
            for i, ini in enumerate(sorted(h.init.unique())):
                hh = h[h.init == ini]; a.plot(xt, [hh[hh.D == D][col].median() for D in Ds], "-o" if n == "PC1" else "-", ms=3, lw=1, color=cc[n], alpha=.8, label=lab[n] if i == 0 else None)
        a.set(xticks=xt, xlabel="True barrier / D", ylabel=yl, yscale="log", title=tt)
        a.yaxis.set_major_locator(FixedLocator([.5, 1, 2, 3, 5] if col == "bod" else [5, 10, 20, 50])); a.yaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_formatter(FormatStrFormatter("%g")); a.legend(fontsize=7.5, ncol=2 if col == "bod" else 1, loc="upper left")
    a = ax[1, 0]
    for j, n in enumerate(names):
        h = g[g.model == n].groupby(["init", "D"]).d2.median()
        a.scatter(np.full(len(h), j) + np.random.default_rng(j).uniform(-.15, .15, len(h)), h.values, s=14, color=cc[n])
    a.axhline(0, ls=":", color="k"); a.set(xticks=range(len(names)), xticklabels=[lab[n] for n in names], ylabel="Fitted d$_2$ (truth 0)", title="C  Tanh lift: d$_2$ by readout (all inits and levels)")
    a.tick_params(axis="x", labelsize=8, rotation=20)
    a = ax[1, 1]; g2 = e[(e.lift == "PNUI2") & (e.D == 0.0833)]
    for j, n in enumerate(names):
        h = g2[g2.model == n].groupby("init").corr_x.median()
        a.scatter(np.full(len(h), j) + np.random.default_rng(j).uniform(-.15, .15, len(h)), h.values, s=18, color=cc[n])
    a.set(xticks=range(len(names)), xticklabels=[lab[n] for n in names], ylabel="|corr| with the latent", ylim=(-.03, 1.05),
          title="D  Strong nuisance: does the readout find the latent?"); a.tick_params(axis="x", labelsize=8, rotation=20)
    fig.suptitle("Figure 12 | Encoder variants: context window, slowness penalty, linear autoencoder", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(HERE/"fig12_encoder_variants.png", dpi=150); plt.close(fig)

# ---- Figure 13: calibration
c = pd.read_csv(HERE/"calibration.csv"); cm = c[~c["map"].str.contains(":")]
fig, ax = plt.subplots(2, 2, figsize=(11.2, 8)); maps = list(LAB)
VC = {"raw": ("#999", "Raw"), "cal_ou": ("#2a9d8f", "OU null reference"), "cal_anchor": ("#a8431a", "Known anchor level")}
def ratio_panel(a, sysn, q, title, yl):
    h = cm[(cm.system == sysn) & (cm.quantity == q)]
    for k, (v, (colr, lb)) in enumerate(VC.items()):
        for j, m in enumerate(maps):
            hh = h[h["map"] == m].dropna(subset=[v]); r = hh[v]/hh.truth
            r = np.where(r > 0, r, np.nan)
            a.scatter(np.full(len(r), j) + (k-1)*.22, r, s=18, color=colr, label=lb if j == 0 else None, marker="o")
    a.axhline(1, ls=":", color="k"); a.set(yscale="log", xticks=range(len(maps)), xticklabels=[LAB[m] for m in maps], ylabel=yl, title=title)
    a.legend(fontsize=7.5)
ratio_panel(ax[0, 0], "S1_double_well", "bod", "A  S1 barrier/D, estimate / truth", "Estimate / truth")
ratio_panel(ax[0, 1], "S1_double_well", "d0", "B  S1 noise d$_0$, estimate / truth", "Estimate / truth")
a = ax[1, 0]; h = cm[(cm.system == "S2_multiplicative") & (cm.quantity == "d2")]; a.plot(L2, L2, ":", color="k", label="Truth")
for m in maps:
    hh = h[h["map"] == m].sort_values("level")
    a.plot(hh.level, hh.raw, "--", color=COL[m], lw=1, alpha=.7); a.plot(hh.level, hh.cal_ou, "-o", ms=4, color=COL[m], label=LAB[m])
a.set(xticks=L2, xlabel="True d$_2$", ylabel="d$_2$", title="C  S2 d$_2$: raw (dashed) and OU-calibrated (solid)", ylim=(-.7, 1.5)); a.legend(fontsize=7.5, ncol=2)
ratio_panel(ax[1, 1], "S3_jump_diffusion", "flag_excess", "D  S3 flag rate (OU: excess over reference), / true rate", "Estimate / true jump rate")
ax[1, 1].set_ylim(.1, 150)
fig.suptitle("Figure 13 | Calibration within one map: OU null reference and a known anchor level", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE/"fig13_calibration.png", dpi=150); plt.close(fig)
print("figures written")
