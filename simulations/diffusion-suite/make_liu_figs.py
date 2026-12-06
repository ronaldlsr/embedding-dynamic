"""Step 0b figures arranged in the order of Liu et al. (medRxiv 2026) for side-by-side comparison.

fig1_trajectory.png  ~ Liu Fig. 1B   order-parameter trajectories and fluctuation amplitude
fig2_potential.png   ~ Liu Fig. 2A, 3C  symmetric quartic potential (minimum = 0), lag and record length
fig3_diffusion.png   ~ Liu Fig. 3A-B  d2 across seeds, D2(x) profile, state-dependence test, Ito -ln p
fig4_jumps.png       ~ Liu Fig. 2C-D, 3D, 4C  whitened-jump flags, hit rate, moment jump rate

Uses per_seed.csv and bin_estimates.csv from run_suite.py; regenerates S1-S3 paths from the same
seeds (cached in /tmp) for trajectories and densities. Run: python make_liu_figs.py
"""
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_suite import SYSTEMS, SEEDS, N, DT, simulate, stationary_pdf, f, Dx

OUT = Path(__file__).resolve().parent
runs = pd.read_csv(OUT/"per_seed.csv"); bins = pd.read_csv(OUT/"bin_estimates.csv")
NAVY, GREY, TEAL, ORG, RUST, LT = "#1b344a", "#8a8f94", "#116f67", "#c98a3c", "#a54816", "#4f9a8f"
LAGC = {0.02: TEAL, 0.1: LT, 0.5: ORG, 1.0: RUST}
NAME = {"N0_OU_constant_noise": "N0 constant-noise null", "S1_double_well": "S1 double well",
        "S2_multiplicative": "S2 state-dependent noise", "S3_jump_diffusion": "S3 double well + jumps"}
SC = {"N0_OU_constant_noise": GREY, "S1_double_well": TEAL, "S2_multiplicative": NAVY, "S3_jump_diffusion": RUST}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .18, "font.size": 10})
stats = {}

CACHE = Path("/tmp/step0b_paths.npz")
if CACHE.exists(): paths = dict(np.load(CACHE))
else:
    paths = {k: simulate(SYSTEMS[k], SEEDS, N)[0][:, 1:].ravel() for k in ("S1_double_well", "S3_jump_diffusion", "S2_multiplicative")}
    np.savez(CACHE, **paths)
P = {k: v.reshape(len(SEEDS), -1) for k, v in paths.items()}
L = 1000.0
r1000 = runs[runs.duration == L]

# ---------------- Figure 1: trajectories (Liu Fig. 1B) ----------------
fig = plt.figure(figsize=(13, 8.2), layout="constrained")
gs = fig.add_gridspec(3, 3, width_ratios=[5, 1, 1.6])
keys = ["S1_double_well", "S2_multiplicative", "S3_jump_diffusion"]
t = np.arange(10000)*DT
for i, k in enumerate(keys):
    x = P[k][0, :10000]
    a = fig.add_subplot(gs[i, 0]); a.plot(t, x, lw=.55, color=SC[k])
    a.set(title=f"{'ABC'[i]}  {NAME[k]}: one path, seed 5100 (200 time units)", ylabel="Order parameter x", ylim=(-2.6, 2.6))
    if i == 2:
        a.set_xlabel("Time")
    h = fig.add_subplot(gs[i, 1], sharey=a)
    g = np.linspace(-2.6, 2.6, 521)
    h.hist(P[k].ravel(), bins=80, range=(-2.6, 2.6), density=True, orientation="horizontal", color=SC[k], alpha=.45)
    h.plot(stationary_pdf(SYSTEMS[k], g), g, color=NAVY, lw=1.4)
    h.set(xlabel="p(x)" if i == 2 else None); h.tick_params(labelleft=False)
# fluctuation amplitude per seed (Liu Fig. 1B right)
b = fig.add_subplot(gs[:, 2])
sds = [P[k].std(1) for k in keys]
bp = b.boxplot(sds, tick_labels=["S1", "S2", "S3"], widths=.55, patch_artist=True, medianprops=dict(color="k"))
for patch, k in zip(bp["boxes"], keys): patch.set(facecolor=SC[k], alpha=.35)
for j, (k, v) in enumerate(zip(keys, sds)):
    b.plot(np.full(len(v), j+1) + np.random.default_rng(0).uniform(-.12, .12, len(v)), v, ".", color=SC[k], ms=4)
b.set(title="D  Path SD per seed\n(T = 1,000)", ylabel="SD of x")
stats["fig1_sd_median"] = {k: float(np.median(v)) for k, v in zip(keys, sds)}
fig.suptitle("Figure 1 | Simulated order-parameter trajectories with stationary densities (bars: simulation, line: theory)", fontsize=12)
fig.savefig(OUT/"fig1_trajectory.png", dpi=150); plt.close(fig)

# ---------------- Figure 2: potential (Liu Fig. 2A, 3C) ----------------
x = np.linspace(-1.8, 1.8, 721)
def V_fit(r): return -(r.c1*x**2/2 + r.c3*x**4/4)
def sym_barrier(c1, c3): return c1**2/(4*-c3) if (c1 > 0 and c3 < 0) else 0.0
def shift(v): return v - v.min()
V_true = x**4/4 - x**2/2
fig, ax = plt.subplots(2, 2, figsize=(12, 9.2), layout="constrained")
s1 = runs[runs.system == "S1_double_well"]
a = ax[0, 0]; a.plot(x, shift(V_true), color=NAVY, lw=2.4, label="Truth  (barrier 0.250)")
stats["fig2_barrier_by_lag"] = {}
for lag, c in LAGC.items():
    sl = s1[(s1.duration == L) & (s1.lag == lag)]
    med = np.median([V_fit(r) for r in sl.itertuples()], 0)
    bb = float(np.median([sym_barrier(r.c1, r.c3) for r in sl.itertuples()])); stats["fig2_barrier_by_lag"][lag] = bb
    a.plot(x, shift(med), color=c, lw=1.6, ls="--", label=f"Fit, lag {lag:g}  (barrier {bb:.3f})")
a.set(title="A  S1 potential by lag (T = 1,000, median of 32 seeds)", xlabel="State x", ylabel="V(x) - V$_{min}$", ylim=(-.03, .62))
a.legend(fontsize=8.5, loc="upper center")
a = ax[0, 1]
for T, c, al in [(50.0, ORG, .55), (1000.0, TEAL, .7)]:
    sl = s1[(s1.duration == T) & (s1.lag == 0.02)]
    for i, r in enumerate(sl.itertuples()):
        a.plot(x, shift(V_fit(r)), color=c, lw=.8, alpha=al, label=f"T = {T:,.0f} (32 seeds)" if i == 0 else None)
a.plot(x, shift(V_true), color=NAVY, lw=2.4, label="Truth")
a.set(title="B  S1 potential per seed (lag 0.02)", xlabel="State x", ylabel="V(x) - V$_{min}$", ylim=(-.03, 1.0))
a.legend(fontsize=8.5, loc="upper center")
# C: well depth by record length (Liu Fig. 3C, length-matched comparison)
a = ax[1, 0]
data = [[sym_barrier(r.c1, r.c3) for r in s1[(s1.duration == T) & (s1.lag == 0.02)].itertuples()] for T in (50.0, 250.0, 1000.0)]
bp = a.boxplot(data, tick_labels=["T = 50", "T = 250", "T = 1,000"], widths=.5, patch_artist=True, medianprops=dict(color="k"))
for p_ in bp["boxes"]: p_.set(facecolor=TEAL, alpha=.3)
for j, v in enumerate(data):
    a.plot(np.full(len(v), j+1) + np.random.default_rng(1).uniform(-.1, .1, len(v)), v, ".", color=TEAL, ms=4)
a.axhline(.25, color=NAVY, ls=":", lw=1.2, label="True barrier 0.25")
a.set(title="C  S1 well depth by record length (lag 0.02)", ylabel="Barrier = well depth"); a.legend(fontsize=8.5)
stats["fig2_barrier_by_length"] = {T: dict(median=float(np.median(v)), lo=float(min(v)), hi=float(max(v)), zero=int(sum(np.array(v) == 0)))
                                   for T, v in zip((50, 250, 1000), data)}
# D: stationary -ln p with and without jumps
a = ax[1, 1]; g = np.linspace(-2.2, 2.2, 881)
U = -np.log(stationary_pdf(SYSTEMS["S1_double_well"], g)); a.plot(g, U-U.min(), color=NAVY, lw=2.4, label="Theory, jump-free  (barrier 2.0)")
for k, col, lab in [("S1_double_well", TEAL, "S1 simulated"), ("S3_jump_diffusion", RUST, "S3 simulated, with jumps")]:
    h, e = np.histogram(paths[k], np.linspace(-2.2, 2.2, 89), density=True); cc = (e[1:]+e[:-1])/2; ok = h > 0
    u = -np.log(h[ok]); u -= u.min(); bar = float(np.interp(0, cc[ok], u)); stats[f"fig2_neglogp_barrier_{k}"] = bar
    a.plot(cc[ok], u, "o", ms=3.5, color=col, label=f"{lab}  (barrier {bar:.2f})")
a.set(title="D  Stationary potential U = -ln p (32 seeds pooled)", xlabel="State x", ylabel="U(x) - U$_{min}$", ylim=(-.2, 6.5))
a.legend(fontsize=8.5, loc="upper center")
fig.suptitle("Figure 2 | Potential well, shifted so the minimum is zero (Liu et al. Fig. 2A convention)", fontsize=12)
fig.savefig(OUT/"fig2_potential.png", dpi=150); plt.close(fig)

# ---------------- Figure 3: diffusion geometry (Liu Fig. 3A-B) ----------------
fig, ax = plt.subplots(2, 2, figsize=(12, 9.2), layout="constrained")
a = ax[0, 0]
order = ["N0_OU_constant_noise", "S1_double_well", "S2_multiplicative", "S3_jump_diffusion"]
truth_d2 = {"N0_OU_constant_noise": 0, "S1_double_well": 0, "S2_multiplicative": .1, "S3_jump_diffusion": 0}
for j, k in enumerate(order):
    for lag, dx_ in [(0.02, -.16), (1.0, .16)]:
        v = r1000[(r1000.system == k) & (r1000.lag == lag)].d2.values
        a.plot(np.full(len(v), j+dx_) + np.random.default_rng(j).uniform(-.06, .06, len(v)), v, ".", color=LAGC[lag], ms=4,
               label=f"Lag {lag:g}" if j == 0 else None)
        a.plot([j+dx_-.1, j+dx_+.1], [np.median(v)]*2, color="k", lw=1.4)
    a.plot([j-.32, j+.32], [truth_d2[k]]*2, color=NAVY, ls=":", lw=1.4, label="Truth" if j == 0 else None)
a.axhline(0, color=GREY, lw=.6)
a.set_xticks(range(4), ["N0", "S1", "S2", "S3"])
a.set(title="A  Fitted d$_2$ per seed (T = 1,000; bar = median)", ylabel="d$_2$"); a.legend(fontsize=8.5)
stats["fig3_d2_median"] = {f"{k}|{lag}": float(r1000[(r1000.system == k) & (r1000.lag == lag)].d2.median()) for k in order for lag in (0.02, 1.0)}
stats["fig3_d2_positive_frac_lag0.02"] = {k: float((r1000[(r1000.system == k) & (r1000.lag == 0.02)].d2 > 0).mean()) for k in order}
# B: D2(x) profile at median coefficients vs binned and truth, S2 (Liu Fig. 3B)
a = ax[0, 1]; k = "S2_multiplicative"; p2 = SYSTEMS[k]; g2 = np.linspace(-2.2, 2.2, 441)
a.plot(g2, Dx(g2, p2), color=NAVY, lw=2.4, label="Truth  0.5 - 0.1x + 0.1x$^2$")
sb = bins[(bins.system == k) & bins.eligible & (bins.duration == L)] if "duration" in bins else bins[(bins.system == k) & bins.eligible]
for lag in (0.02, 1.0):
    s_ = sb[sb.lag == lag].groupby("bin_id")[["xmean", "second_res"]].mean()
    a.plot(s_.xmean, s_.second_res, "o", ms=4, color=LAGC[lag], label=f"Binned, lag {lag:g}")
    m = r1000[(r1000.system == k) & (r1000.lag == lag)][["d0", "d1", "d2"]].median()
    a.plot(g2, m.d0 + m.d1*g2 + m.d2*g2**2, color=LAGC[lag], lw=1.4, ls="--",
           label=f"Fit at median: d$_1$ {m.d1:.3f}, d$_2$ {m.d2:.3f}")
a.set(title="B  S2 diffusion profile D$^{(2)}$(x)", xlabel="State x", ylabel="D$^{(2)}$(x)"); a.legend(fontsize=8.2)
# C: state-dependence test on nulls
a = ax[1, 0]; lags = [0.02, 0.1, 0.5, 1.0]
for k in order:
    sub = r1000[r1000.system == k]
    a.plot(lags, [(sub[sub.lag == l].pF < .05).mean() for l in lags], "-o", color=SC[k], label=f"{NAME[k]}, overlapping")
    a.plot(lags, [(sub[sub.lag == l].pF_nonoverlap < .05).mean() for l in lags], "--o", mfc="white", color=SC[k], label="  non-overlapping")
a.axhline(.05, color=GREY, lw=1, ls=":"); a.set_xscale("log")
a.set(title="C  F-test for state-dependent noise: fraction p < 0.05", xlabel="Lag", ylabel="Fraction of 32 seeds", ylim=(-.03, 1.05))
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=SC[k], marker="o", lw=1.5, label=k.split("_")[0]) for k in order]
hs += [Line2D([], [], color="k", lw=1.5, label="overlapping"), Line2D([], [], color="k", ls="--", marker="o", mfc="white", lw=1.5, label="non-overlapping")]
a.legend(handles=hs, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False)
# D: S2 Ito -ln p vs drift potential
a = ax[1, 1]; g2 = np.linspace(-2.6, 2.6, 1041)
V2 = -np.concatenate([[0], np.cumsum((f(g2[1:], p2)+f(g2[:-1], p2))/2*np.diff(g2))])
U2 = -np.log(stationary_pdf(p2, g2))
a.plot(g2, (V2-V2.min())/p2["d0"], color=GREY, lw=2, ls=":", label="Drift potential / d$_0$  (minimum at 0)")
a.plot(g2, U2-U2.min(), color=NAVY, lw=2.4, label=f"Ito -ln p with D(x)  (minimum at {g2[np.argmin(U2)]:.2f})")
h, e = np.histogram(paths["S2_multiplicative"], np.linspace(-2.6, 2.6, 105), density=True); cc = (e[1:]+e[:-1])/2; ok = h > 0
u = -np.log(h[ok]); a.plot(cc[ok], u-u.min(), "o", ms=3.5, color=TEAL, label="S2 simulated")
a.set(title="D  S2: state-dependent noise reshapes the well", xlabel="State x", ylabel="U(x) - U$_{min}$", ylim=(-.2, 6.5))
a.legend(fontsize=8.5, loc="upper center")
fig.suptitle("Figure 3 | Diffusion geometry: quadratic D$^{(2)}$ coefficients, profile and state-dependence test", fontsize=12)
fig.savefig(OUT/"fig3_diffusion.png", dpi=150); plt.close(fig)

# ---------------- Figure 4: jumps (Liu Fig. 2C-D, 3D, 4C) ----------------
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), layout="constrained")
a = ax[0]
for k in order:
    sub = r1000[r1000.system == k]
    a.plot(lags, [sub[sub.lag == l].flag_rate.median() for l in lags], "-o", color=SC[k], label=NAME[k])
a.axhline(.05, color=RUST, ls=":", lw=1.2, label="True S3 jump rate 0.05")
a.set(xscale="log", yscale="log", title="A  Whitened |residual| > 3 flags per time", xlabel="Lag", ylabel="Flags per time unit")
a.legend(fontsize=8)
a = ax[1]; s3 = r1000[(r1000.system == "S3_jump_diffusion")]
v = s3[s3.lag == 0.02]
a.plot(v.false_flags_per_time, v.hit_rate, "o", ms=5, color=RUST, label="One seed (T = 1,000)")
a.axvline(.05, color=RUST, ls=":", lw=1.2, label="True jump rate 0.05")
a.set(title="B  S3 at lag 0.02: hit rate vs false flags", xlabel="False flags per time unit", ylabel="Fraction of true jumps flagged", xlim=(.04, .11))
a.legend(fontsize=8)
a = ax[2]
for j, (k, col) in enumerate([("S3_jump_diffusion", RUST)]):
    for i, T in enumerate((50.0, 250.0, 1000.0)):
        v = runs[(runs.system == k) & (runs.duration == T) & (runs.lag == 0.02)].lam_km.dropna().values
        pos = i
        a.plot(np.full(len(v), pos) + np.random.default_rng(i).uniform(-.05, .05, len(v)), v, ".", color=col, ms=4,
               label=NAME[k] if i == 0 else None)
        a.plot([pos-.1, pos+.1], [np.median(v)]*2, color="k", lw=1.4)
a.axhline(.05, color=RUST, ls=":", lw=1.2, label="True S3 rate 0.05")
a.set_xticks(range(3), ["T = 50", "T = 250", "T = 1,000"])
a.set(yscale="log", title="C  Moment estimate of jump rate λ (lag 0.02)", ylabel="λ per time unit"); a.legend(fontsize=8)
stats["fig4_lam_median"] = {f"{k}|{T}": float(runs[(runs.system == k) & (runs.duration == T) & (runs.lag == 0.02)].lam_km.median())
                            for k in ("N0_OU_constant_noise", "S3_jump_diffusion") for T in (50.0, 250.0, 1000.0)}
fig.suptitle("Figure 4 | Jumps: threshold flags and moment estimates against known truth", fontsize=12)
fig.savefig(OUT/"fig4_jumps.png", dpi=150); plt.close(fig)

json.dump(stats, open(OUT/"liu_order_stats.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
