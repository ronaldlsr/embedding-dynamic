"""Figures for the real-data research note (writes figures/fig_rd*.png)."""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
RUN = {"ST ruler": "stage2_st_global_v2", "CAP ruler": "stage2_cap_global_v3",
       "CAP ruler, night-centred": "stage2_cap_global_v3_nightcentred"}
DS = {"cap": "CAP", "edfx_st": "Sleep-EDFx hospital", "edfx_sc": "Sleep-EDFx home"}
STN = ["W", "N1", "N2", "N3", "R"]

# Figure 1: q-scan
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True)
for a, (lab, d) in zip(ax, RUN.items()):
    s = pd.read_csv(os.path.join(HERE, d, "nis_qscan.csv"))
    s = s[s.range_frac > 0.05] if "range_frac" in s else s
    for col, name, c in (("eff", "range-normalized", "C0"), ("eff_sd", "SD-normalized", "C1"), ("eff_raw", "raw (package)", "0.6")):
        if col not in s:
            continue
        v = s.assign(dv=s[col] - s[s.q == 16][col].mean()).groupby("q").dv
        a.errorbar(v.mean().index, v.mean(), yerr=v.std(), marker="o", ms=3.5, capsize=2.5, lw=1.1, color=c, label=name)
    a.axhline(0, color="k", lw=0.5)
    a.set_xscale("log", base=2)
    a.set_xticks([1, 2, 3, 4, 6, 8, 12, 16], ["1", "2", "3", "4", "6", "8", "12", "16"])
    a.set_xlabel("q (bottleneck dimension)")
    a.set_title(lab, fontsize=9)
ax[0].set_ylabel("Δeff(q) = eff(q) − eff(16)")
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rd1_qscan.png"), dpi=180)
plt.close(fig)


# Figure 2: per-night offset and stage profile
def stage_profile(run, kind="psi"):
    out = {ds: {s: [] for s in STN} for ds in DS}
    means = {ds: [] for ds in DS}
    f = pd.read_csv(os.path.join(HERE, run, "km_nights.csv"))
    f = f[(f.lag == 1) & (f.readout == "psi")]
    for _, r in f.iterrows():
        z = np.load(os.path.join(HERE, run, "psi", f"{r.record}.npz"))
        x, st = z[kind].astype(float), z["stage"]
        ok = np.isfinite(x) & np.isin(st, [0, 1, 2, 3, 4])
        means[r.dataset].append((x[ok].mean(), x[ok].std()))
        mu, sd = x[ok].mean(), x[ok].std()
        for c, s in enumerate(STN):
            m = ok & (st == c)
            if m.sum() > 30:
                out[r.dataset][s].append((x[m].mean() - mu) / sd)
    return out, means


fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
_, mraw = stage_profile(RUN["CAP ruler"])
for i, (ds, lab) in enumerate(DS.items()):
    v = np.array(mraw[ds])
    ax[0].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v[:, 0], s=7, alpha=0.7)
    ax[0].errorbar(i + 0.3, np.median(v[:, 0]), yerr=np.median(v[:, 1]), fmt="k_", capsize=3)
ax[0].set_xticks(range(3), ["CAP", "hospital", "home"])
ax[0].set_ylabel("psi, night mean (pooled SD units)")
ax[0].set_title("A. CAP ruler: per-night mean of psi\n(bar: median within-night SD)", fontsize=9)
for a, run, t in ((ax[1], RUN["CAP ruler"], "B. Stage profile, CAP ruler"),
                  (ax[2], RUN["CAP ruler, night-centred"], "C. Stage profile, night-centred")):
    prof, _ = stage_profile(run)
    for ds, lab in DS.items():
        med = [np.median(prof[ds][s]) if prof[ds][s] else np.nan for s in STN]
        a.plot(range(5), med, marker="o", ms=3.5, label=lab)
    a.set_xticks(range(5), STN)
    a.axhline(0, color="k", lw=0.5)
    a.set_ylabel("psi by stage (within-night SD)")
    a.set_title(t, fontsize=9)
    a.set_ylim(-1.6, 1.6)
ax[2].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rd2_offset.png"), dpi=180)
plt.close(fig)

# Figure 3: example night on the night-centred ruler
run = RUN["CAP ruler, night-centred"]
rec = "n1"
f = pd.read_csv(os.path.join(HERE, run, "km_nights.csv"))
r = f[(f.record == rec) & (f.readout == "psi") & (f.lag == 1)].iloc[0]
z = np.load(os.path.join(HERE, run, "psi", f"{rec}.npz"))
x = z["psi"].astype(float)
t = np.arange(len(x)) * 5 / 3600
D1 = r.drift_c0 + r.drift_c1 * x[:-1] + r.drift_c3 * x[:-1] ** 3
D2 = np.maximum(1e-12, r.d0 + r.d1 * x[:-1] + r.d2 * x[:-1] ** 2)
zz = (x[1:] - x[:-1] - D1 * 5) / np.sqrt(2 * D2 * 5)
j = np.where(np.abs(zz) > 3)[0]
fig, ax = plt.subplots(3, 1, figsize=(10.5, 4.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.3, 0.5]})
ax[0].plot(t, x, lw=0.4, color="C0")
ax[0].plot(t[j + 1], x[j + 1], ".", color="C3", ms=3, label="|z| > 3")
ax[0].set_ylabel("psi")
ax[0].legend(fontsize=7, frameon=False, loc="upper right")
ax[0].set_title("CAP night n1 (no pathology) on the night-centred CAP ruler", fontsize=9)
lvl = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}
ax[1].step(t, [lvl.get(int(s), np.nan) for s in z["stage"]], lw=0.6, color="k")
ax[1].set_yticks(range(5), ["N3", "N2", "N1", "R", "W"], fontsize=7)
ax[2].fill_between(t, 0, (z["aphase"] > 0).astype(float), step="mid", color="C1", lw=0)
ax[2].set_yticks([])
ax[2].set_ylabel("A-phase", fontsize=7)
ax[2].set_xlabel("hours from recording start")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rd3_example.png"), dpi=180)
plt.close(fig)

# Figure 4: jump enrichment and temazepam relaxation time by lag
J = pd.read_csv(os.path.join(HERE, run, "research", "jump_events.csv"))
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0))
cols = [("stage_change_enrich", "stage change"), ("A1_enrich", "A1"), ("A2_enrich", "A2"), ("A3_enrich", "A3")]
for k, (kind, c) in enumerate((("pc1", "C2"), ("psi", "C0"))):
    g = J[J.readout == kind]
    med = [g[cn][g[cn] > 0].median() for cn, _ in cols]
    q1 = [g[cn][g[cn] > 0].quantile(0.25) for cn, _ in cols]
    q3 = [g[cn][g[cn] > 0].quantile(0.75) for cn, _ in cols]
    xx = np.arange(4) + (k - 0.5) * 0.35
    ax[0].bar(xx, med, width=0.33, color=c, label=kind.upper() if kind == "pc1" else "psi",
              yerr=[np.subtract(med, q1), np.subtract(q3, med)], capsize=2)
ax[0].axhline(1, color="k", lw=0.6)
ax[0].set_yscale("log")
ax[0].set_yticks([0.3, 0.5, 1, 2, 3, 5], ["0.3", "0.5", "1", "2", "3", "5"])
ax[0].minorticks_off()
ax[0].set_xticks(range(4), [n for _, n in cols])
ax[0].set_ylabel("P(event | jump) / P(event)")
ax[0].set_title("A. Jumps vs hypnogram and CAP A-phases (median, IQR)", fontsize=9)
ax[0].legend(fontsize=7, frameon=False)
T = pd.read_csv(os.path.join(HERE, run, "temazepam_tests.csv"))
T = T[(T.readout == "psi") & (T.measure == "relax_time_s")]
ax[1].plot(T.lag * 5, T.placebo_median, "o-", label="placebo", color="0.4")
ax[1].plot(T.lag * 5, T.temazepam_median, "o-", label="temazepam", color="C3")
for _, rr in T.iterrows():
    ax[1].annotate(f"p={rr.p_two_sided:.3f}", (rr.lag * 5, rr.temazepam_median), fontsize=6.5,
                   xytext=(3, 4), textcoords="offset points")
ax[1].set_xlabel("lag (s)")
ax[1].set_ylabel("psi relaxation time (s), median")
ax[1].set_title("B. Temazepam vs placebo, night-centred psi", fontsize=9)
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_rd4_jumps_temazepam.png"), dpi=180)
plt.close(fig)
print("ok")
