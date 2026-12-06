"""Figure 10: ordering across true noise levels under maps (trend_check.csv) and under a trained encoder (encoder_check.csv)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "axes.titlesize": 10.5})
tc = pd.read_csv(HERE/"trend_check.csv"); ec = pd.read_csv(HERE/"encoder_check.csv")
Ds = [0.25, 0.125, 0.0833]; xt = [1, 2, 3]                       # true barrier/D = 0.25/D
def med(df, key, col): return [df[(df[key[0]] == key[1]) & (df.D == D)][col].median() for D in Ds]
tcm = {"identity": "ID", "window 20": "W20", "Gauss 0.2": "G20", "tanh(x)": "TANH1", "sinh(x)": "SINH"}
col = {"identity": "#1b344a", "window 20": "#d9993b", "Gauss 0.2": "#a8431a", "tanh(x)": "#6a4c9c", "sinh(x)": "#3b8f8f"}
ae = ec[(ec.lift == "PNL") & ec.model.str.startswith("AE")]; pc = ec[(ec.lift == "PNL") & (ec.model == "PC1")]
fig, ax = plt.subplots(2, 2, figsize=(11.2, 8))
a = ax[0, 0]; a.plot([1, 3], [1, 3], ":", color="k", label="Truth")
for k, v in tcm.items(): a.plot(xt, med(tc, ("map", v), "bod"), "-o", ms=4, color=col[k], label=k)
for m in sorted(ae.model.unique()): a.plot(xt, med(ae, ("model", m), "bod"), "-", color="#c0392b", lw=.8, alpha=.7)
a.plot(xt, med(ae, ("model", "AE0"), "bod"), "-", color="#c0392b", lw=.8, alpha=.7, label="autoencoder (5 inits)")
a.plot(xt, med(pc, ("model", "PC1"), "bod"), "-s", ms=4, color="#555", label="PC1, tanh lift")
a.set(xticks=xt, xlabel="True barrier / D", ylabel="Fitted barrier / d$_0$", yscale="log", title="A  Barrier relative to noise"); a.legend(fontsize=7.5, ncol=2)
a = ax[0, 1]; ex = [tc[tc.D == D].t2_exact.iloc[0] for D in Ds]; a.plot(xt, ex, ":", color="k", label="Exact")
for k, v in tcm.items(): a.plot(xt, med(tc, ("map", v), "t2"), "-o", ms=4, color=col[k], label=k)
for m in sorted(ae.model.unique()): a.plot(xt, med(ae, ("model", m), "t2"), "-", color="#c0392b", lw=.8, alpha=.7)
a.plot(xt, med(pc, ("model", "PC1"), "t2"), "-s", ms=4, color="#555", label="PC1, tanh lift")
a.set(xticks=xt, xlabel="True barrier / D", ylabel="Implied timescale t$_2$ (lag 2.4)", yscale="log", title="B  Slowest timescale"); a.legend(fontsize=7.5)
a = ax[1, 0]; a.axhline(.25, ls=":", color="k", label="Truth 0.25")
for k, v in tcm.items(): a.plot(xt, med(tc, ("map", v), "barrier"), "-o", ms=4, color=col[k], label=k)
for m in sorted(ae.model.unique()): a.plot(xt, med(ae, ("model", m), "barrier"), "-", color="#c0392b", lw=.8, alpha=.7)
a.plot(xt, med(pc, ("model", "PC1"), "barrier"), "-s", ms=4, color="#555", label="PC1, tanh lift")
a.set(xticks=xt, xlabel="True barrier / D", ylabel="Fitted barrier (raw)", yscale="log", title="C  Raw barrier; the truth is flat", ylim=(3e-4, 10)); a.legend(fontsize=7.5, ncol=2, loc="lower left")
a = ax[1, 1]; sub = ec[ec.lift == "PNUI2"]; names = ["PC1"]+[f"AE{k}" for k in range(5)]; c3 = {0.25: "#1b344a", 0.125: "#d9993b", 0.0833: "#3b8f8f"}
for D in Ds:
    a.plot(range(len(names)), [sub[(sub.model == m) & (sub.D == D)].t2.median() for m in names], "o", color=c3[D], label=f"D = {D}  (exact {sub[sub.D == D].t2_exact.iloc[0]:.1f})")
a.set(xticks=range(len(names)), xticklabels=["PC1"]+[f"init {k}" for k in range(5)], yscale="log", ylabel="Implied timescale t$_2$ (lag 2.4)", title="D  Strong nuisance: timescale by readout"); a.set_ylim(0.4, 150); a.legend(fontsize=7.5, ncol=1, loc="upper center")
fig.suptitle("Figure 10 | Trend across true noise levels under maps and under a trained encoder", fontsize=12); fig.tight_layout(rect=(0, 0, 1, .97))
fig.savefig(HERE/"fig10_trend_encoder.png", dpi=150)
