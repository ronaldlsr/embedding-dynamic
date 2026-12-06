"""Step 0c figures, in the same order as the step-0b figures (trajectory, potential, diffusion, jumps).

fig5_map_trajectory.png  S1 path seen through selected maps
fig6_map_potential.png   barrier, stationary potential, implied timescale, switch rate
fig7_map_diffusion.png   apparent diffusion, d2 sign, state-dependence test, second-state checks
fig8_map_jumps.png       threshold flags on jump-free systems; S3 hit rate and false flags

Reads per_seed.csv, summary.csv, density.npz, examples_S1_seed5100.npz, config.json. Run: python make_map_figs.py
"""
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
runs = pd.read_csv(OUT/"per_seed.csv"); summ = pd.read_csv(OUT/"summary.csv").set_index(["system", "map"])
dens = np.load(OUT/"density.npz"); ex = np.load(OUT/"examples_S1_seed5100.npz"); cfg = json.load(open(OUT/"config.json"))
NAVY, GREY, TEAL, ORG, RUST, LT, PUR = "#1b344a", "#8a8f94", "#116f67", "#c98a3c", "#a54816", "#4f9a8f", "#6b4c9a"
S1, S2, S3, N0 = "S1_double_well", "S2_multiplicative", "S3_jump_diffusion", "N0_OU_constant_noise"
SC = {N0: GREY, S1: TEAL, S2: NAVY, S3: RUST}; SN = {N0: "N0", S1: "S1", S2: "S2", S3: "S3"}
ORDER = ["ID", "B1", "B6", "W6", "W20", "W60", "G05", "G20", "T05", "TANH1", "TANH2", "SINH", "PLIN", "PNL", "PNUI03", "PNUI2"]
SHORT = {"ID": "identity", "B1": "token mean", "B6": "block 6", "W6": "window 6", "W20": "window 20", "W60": "window 60",
         "G05": "Gauss 0.05", "G20": "Gauss 0.2", "T05": "t(3) 0.05", "TANH1": "tanh(x)", "TANH2": "tanh(2x)", "SINH": "sinh(x)",
         "PLIN": "PC1 linear", "PNL": "PC1 tanh", "PNUI03": "PC1 +weak nuis.", "PNUI2": "PC1 +strong nuis."}
SEL = {"ID": NAVY, "W60": ORG, "G20": RUST, "TANH2": PUR, "PNL": TEAL, "PNUI2": GREY}
DT = cfg["token"]; T2_EXACT = cfg["checks"]["exact_t2"][S1]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18, "font.size": 10})
X = np.arange(len(ORDER))
def xt(a, fs=8):
    a.set_xticks(X, [SHORT[m] for m in ORDER], rotation=55, ha="right", fontsize=fs)
    for v in (.5, 2.5, 5.5, 8.5, 11.5): a.axvline(v, color=GREY, lw=.5, alpha=.5)
def med(system, col): return np.array([summ[col].get((system, m), np.nan) for m in ORDER])
def seeds(system, m, col): return runs[(runs.system == system) & (runs["map"] == m)][col].values
def jit(n, s): return np.random.default_rng(s).uniform(-.18, .18, n)

# ---------------- Figure 5: trajectories ----------------
fig, ax = plt.subplots(len(SEL), 1, figsize=(12, 9), sharex=True, layout="constrained")
for a, (m, c) in zip(ax, SEL.items()):
    off = 59*DT if m == "W60" else 0.            # trailing window: plot at the time of its last token
    a.plot(off + np.arange(len(ex[m]))*DT, ex[m], lw=.55, color=c)
    a.set_ylabel("y"); a.set_title(cfg['maps'][m], fontsize=9.5, loc="left", pad=2)
ax[-1].set_xlabel("Time"); ax[-1].set_xlim(0, 200)
fig.suptitle("Figure 5 | The same S1 path (seed 5100) seen through six observation maps", fontsize=12)
fig.savefig(OUT/"fig5_map_trajectory.png", dpi=150); plt.close(fig)

# ---------------- Figure 6: potential and timescale ----------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.6), layout="constrained")
a = ax[0, 0]; FLOOR = 2e-3
for i, m in enumerate(ORDER):
    v = seeds(S1, m, "barrier_over_d0"); a.plot(i + jit(len(v), i), np.maximum(v, FLOOR), ".", ms=4, color=TEAL, alpha=.7)
    a.plot([i-.3, i+.3], [max(np.median(v), FLOOR)]*2, color="k", lw=1.5)
a.axhline(2.0, color=NAVY, ls=":", lw=1.3, label="Truth, barrier/D = 2")
a.set(yscale="log", ylabel="Fitted barrier / d$_0$", title="A  S1 barrier relative to noise, by map (bar = median)")
a.text(.01, .02, "points at the floor: no double well in the fitted drift", transform=a.transAxes, fontsize=7.5, color=GREY)
xt(a); a.legend(fontsize=8.5, loc="lower left", bbox_to_anchor=(0, .06))
a = ax[0, 1]; g = dens["grid"]; c_ = (g[1:]+g[:-1])/2
for m, c in SEL.items():
    h = dens[f"{S1}|{m}"]; ok = h > 0; u = -np.log(h[ok]); u = u-u.min(); u[u > 5] = np.nan; a.plot(c_[ok], u, color=c, lw=1.8 if m == "ID" else 1.3, label=SHORT[m])
a.set(title="B  S1 stationary potential U = -ln p, standardised y", xlabel="(y - mean) / SD", ylabel="U - U$_{min}$", ylim=(-.1, 7.2))
a.legend(fontsize=8.5, ncol=3, loc="upper center")
a = ax[1, 0]; lags = [k*DT for k in cfg["msm_lags_tokens"]]
for m, c in {**SEL, "B6": LT}.items():
    sub = runs[(runs.system == S1) & (runs["map"] == m)]
    a.plot(lags, [sub[f"t2_lag{l:g}"].median() for l in lags], "-o", ms=4, color=c, label=SHORT[m])
a.axhline(T2_EXACT, color=NAVY, ls=":", lw=1.3, label=f"Exact {T2_EXACT:.1f}")
a.set(xscale="log", yscale="log", xlabel="Transition-matrix lag", ylabel="Slowest implied timescale t$_2$",
      title="C  S1 implied timescale vs lag (median of 32 seeds)"); a.legend(fontsize=8, ncol=2)
a = ax[1, 1]
a.plot(X, med(S1, "t2_lag24_ratio"), "o", color=TEAL, label="Implied timescale t$_2$ (lag 2.4)")
a.plot(X, med(S1, "switches_ratio"), "s", mfc="white", color=RUST, label="Well-to-well switch rate")
a.plot(X, med(S1, "barrier_ratio"), "^", color=ORG, ms=5, label="Fitted barrier")
a.axhline(1, color=NAVY, lw=1, ls=":")
a.set(yscale="log", ylabel="Ratio to identity (median, paired by seed)", title="D  S1: invariants and barrier, ratio to step 0b", ylim=(5e-3, 300))
xt(a); a.legend(fontsize=8.5, loc="upper left")
fig.suptitle("Figure 6 | Potential well and timescales under observation maps", fontsize=12)
fig.savefig(OUT/"fig6_map_potential.png", dpi=150); plt.close(fig)

# ---------------- Figure 7: diffusion ----------------
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.8), layout="constrained")
a = ax[0, 0]
for k, mk in [(S1, "o"), (N0, "s")]:
    a.plot(X, med(k, "d0_ratio"), mk, color=SC[k], label=f"{SN[k]} fitted d$_0$")
    D = .125 if k == S1 else .5
    th = {"B1": 2/3, "G05": 1+.05**2/(D*DT), "G20": 1+.2**2/(D*DT), "T05": 1+.05**2/(D*DT)}
    a.plot([ORDER.index(m) for m in th], list(th.values()), "x", color=SC[k], ms=9, mew=1.6, label=f"{SN[k]} theory")
a.axhline(1, color=NAVY, lw=1, ls=":")
a.set(yscale="log", ylabel="d$_0$ / d$_0$ (identity)", title="A  Apparent diffusion at the centre, ratio to step 0b"); xt(a); a.legend(fontsize=8.5, ncol=2)
a = ax[0, 1]
for k, mk, dx in [(N0, "s", -.2), (S1, "o", 0), (S2, "D", .2)]:
    a.plot(X+dx, med(k, "d2_dimless"), mk, color=SC[k], ms=5, label=f"{SN[k]}" + (" (truth > 0)" if k == S2 else " (truth 0)"))
a.axhline(0, color=NAVY, lw=1, ls=":")
a.set(yscale="symlog", ylabel="d$_2$ SD$^2$ / d$_0$  (median)", title="B  Curvature of fitted D$^{(2)}$, dimensionless"); a.set_yscale("symlog", linthresh=.05)
xt(a); a.legend(fontsize=8.5)
a = ax[1, 0]
for k, mk, dx in [(N0, "s", -.2), (S1, "o", 0), (S2, "D", .2)]:
    a.plot(X+dx, 100*med(k, "d2_positive"), mk, color=SC[k], ms=5, label=SN[k])
a.axhline(65.2, color=RUST, ls=":", lw=1.2, label="Liu et al.: 65.2% of nights")
a.set(ylabel="Seeds with d$_2$ > 0 (%)", title="C  Sign of d$_2$ by map", ylim=(-4, 104)); xt(a); a.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, .92))
a = ax[1, 1]
rows_ = [(N0, "density_two_wells", "N0: two wells in -ln p"), (S2, "density_two_wells", "S2: two wells in -ln p"),
         (N0, "bistable_drift", "N0: double-well drift fit"), (S1, "bistable_drift", "S1: double-well drift fit"),
         (S1, "density_two_wells", "S1: two wells in -ln p"), (N0, "stateD_detect", "N0: F-test p < 0.05"), (S1, "stateD_detect", "S1: F-test p < 0.05")]
M = np.array([100*med(k, c) for k, c, _ in rows_])
im = a.imshow(M, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if np.isfinite(M[i, j]): a.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7.5, color="white" if M[i, j] > 55 else "k")
        else: a.text(j, i, "–", ha="center", va="center", fontsize=7.5, color=GREY)
a.set_yticks(range(len(rows_)), [r[2] for r in rows_], fontsize=8.5); a.set_xticks(X, [SHORT[m] for m in ORDER], rotation=55, ha="right", fontsize=8)
a.grid(False); a.set_title("D  Second-state and state-dependence calls (% of 32 seeds)")
fig.suptitle("Figure 7 | Diffusion geometry under observation maps", fontsize=12)
fig.savefig(OUT/"fig7_map_diffusion.png", dpi=150); plt.close(fig)

# ---------------- Figure 8: jumps ----------------
fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2), layout="constrained")
a = ax[0]
for k, mk, dx in [(N0, "s", -.2), (S1, "o", 0), (S2, "D", .2)]:
    a.plot(X+dx, med(k, "flag_rate"), mk, color=SC[k], ms=5, label=f"{SN[k]} (no jumps)")
a.axhline(.0027/DT, color=NAVY, ls=":", lw=1.2, label="Gaussian tail at one token step")
a.set(yscale="log", ylabel="Flags per time unit (median)", title="A  |whitened residual| > 3 on jump-free systems"); xt(a); a.legend(fontsize=8, loc="upper left")
a = ax[1]
a.plot(X, med(S3, "hit_rate"), "o", color=RUST, label="Fraction of true jumps flagged (left)")
a.set(ylabel="Hit rate", ylim=(-.03, 1), title="B  S3: jump detection through each map"); xt(a)
b = a.twinx(); b.plot(X, med(S3, "false_flags"), "s", mfc="white", color=NAVY, label="False flags per time (right)")
b.axhline(.05, color=RUST, ls=":", lw=1.2, label="True jump rate 0.05"); b.set_yscale("log"); b.set_ylabel("False flags per time unit"); b.grid(False)
b.spines["right"].set_visible(True)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = b.get_legend_handles_labels(); a.legend(h1+h2, l1+l2, fontsize=8.5, loc="upper left")
fig.suptitle("Figure 8 | Jump detection under observation maps", fontsize=12)
fig.savefig(OUT/"fig8_map_jumps.png", dpi=150); plt.close(fig)
print("ok")
