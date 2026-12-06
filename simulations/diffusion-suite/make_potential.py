"""Step 0b potential figure, drawn in the convention of Liu et al. (medRxiv 2026, Fig. 2A):
quartic Landau-Ginzburg potential, shifted so the well minimum is zero (barrier = well depth).

Drift potential   V(x)   = -int D1 dx  (fit: D1 = c0 + c1 x + c3 x^3; drawn symmetric, c0 dropped)
Stationary view   U(x)   = -ln p(x)    (Ito / Risken; for additive noise U = V/D + const)
Run: python make_potential.py   (needs run_suite.py and per_seed.csv beside it; ~2 min)
"""
from pathlib import Path
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_suite import SYSTEMS, SEEDS, N, simulate, stationary_pdf, f, Dx

OUT = Path(__file__).resolve().parent
runs = pd.read_csv(OUT/"per_seed.csv")
x = np.linspace(-1.8, 1.8, 721)
NAVY, GREY = "#1b344a", "#8a8f94"
LAGC = {0.02: "#116f67", 0.1: "#4f9a8f", 0.5: "#c98a3c", 1.0: "#a54816"}

def V_fit(r, x): return -(r.c1*x**2/2 + r.c3*x**4/4)      # symmetric quartic, as in Liu et al. Fig. 2A (tilt c0 dropped)
def sym_barrier(c1, c3): return c1**2/(4*-c3) if (c1 > 0 and c3 < 0) else 0.0
def depth(v):
    """Liu et al. well_depth: min(left peak, right peak) - V(minimum); the global minimum's well."""
    i = np.argmin(v)
    pk = [j for j in range(1, len(v)-1) if v[j] >= v[j-1] and v[j] >= v[j+1]]
    if not pk: return 0.0
    L = [v[j] for j in pk if j < i]; R = [v[j] for j in pk if j > i]
    side = [max(L) if L else v[0], max(R) if R else v[-1]]
    return float(min(side) - v[i])
def shift(v): return v - v.min()

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .18, "font.size": 10})
fig, ax = plt.subplots(2, 2, figsize=(12, 9.4), layout="constrained")
V_true = x**4/4 - x**2/2
stats_out = {}

# A: S1, lag dependence (median curve over 32 seeds, T = 1000)
a = ax[0, 0]
a.plot(x, shift(V_true), color=NAVY, lw=2.4, label="Truth  (barrier 0.250)")
s1 = runs[(runs.system == "S1_double_well") & (runs.duration == 1000.0)]
stats_out["A_barrier_median_curve"] = {}
for lag, c in LAGC.items():
    curves = np.array([V_fit(r, x) for r in s1[s1.lag == lag].itertuples()])
    med = np.median(curves, 0); sl = s1[s1.lag == lag]
    b = float(np.median([sym_barrier(r.c1, r.c3) for r in sl.itertuples()])); stats_out["A_barrier_median_curve"][lag] = b
    a.plot(x, shift(med), color=c, lw=1.6, ls="--", label=f"Fit, lag {lag:g}  (barrier {b:.3f})")
a.set(title="A  S1 double well: fitted potential by lag (T = 1,000)",
      xlabel="State x", ylabel="V(x) - V$_{min}$", ylim=(-.03, .62))
a.legend(fontsize=8.5, loc="upper center")

# B: S1, record length at lag 0.02, every seed
b_ = ax[0, 1]
for T, c, lw, al in [(50.0, "#c98a3c", .8, .55), (1000.0, "#116f67", .8, .7)]:
    sub = s1.loc[(s1.lag == 0.02)] if T == 1000 else runs[(runs.system == "S1_double_well") & (runs.duration == T) & (runs.lag == 0.02)]
    bars = []
    for i, r in enumerate(sub.itertuples()):
        v = V_fit(r, x); bars.append(sym_barrier(r.c1, r.c3))
        b_.plot(x, shift(v), color=c, lw=lw, alpha=al, label=f"T = {T:,.0f} (32 seeds)" if i == 0 else None)
    stats_out[f"B_barrier_T{int(T)}"] = dict(median=float(np.median(bars)), lo=float(np.min(bars)), hi=float(np.max(bars)))
b_.plot(x, shift(V_true), color=NAVY, lw=2.4, label="Truth")
b_.set(title="B  S1: one fitted potential per seed (lag 0.02)", xlabel="State x", ylabel="V(x) - V$_{min}$", ylim=(-.03, 1.0))
b_.legend(fontsize=8.5, loc="upper center")

# simulate paths for stationary densities (same seeds and generator as run_suite.py)
CACHE = Path("/tmp/step0b_paths.npz")
if CACHE.exists(): paths = dict(np.load(CACHE))
else:
    paths = {k: simulate(SYSTEMS[k], SEEDS, N)[0][:, 1:].ravel() for k in ("S1_double_well", "S3_jump_diffusion", "S2_multiplicative")}
    np.savez(CACHE, **paths)

def neglog_hist(z, edges):
    h, e = np.histogram(z, edges, density=True); c = (e[1:]+e[:-1])/2; ok = h > 0
    return c[ok], -np.log(h[ok])

# C: stationary effective potential -ln p, S1 vs S3 (jumps)
c_ = ax[1, 0]
edges = np.linspace(-2.2, 2.2, 89); g = np.linspace(-2.2, 2.2, 881)
U_th = -np.log(stationary_pdf(SYSTEMS["S1_double_well"], g)); U_th -= U_th.min()
c_.plot(g, U_th, color=NAVY, lw=2.4, label="Theory, jump-free: V/D  (barrier 2.0)")
for k, col, lab in [("S1_double_well", "#116f67", "S1 simulated"), ("S3_jump_diffusion", "#a54816", "S3 simulated, with jumps")]:
    cc, u = neglog_hist(paths[k], edges); u -= u.min()
    bar = float(np.interp(0, cc, u) - 0)
    stats_out[f"C_{k}_barrier_neglogp"] = bar
    c_.plot(cc, u, "o", ms=3.5, color=col, label=f"{lab}  (barrier {bar:.2f})")
c_.set(title="C  Stationary potential U = -ln p, S1 and S3 (pooled)",
       xlabel="State x", ylabel="U(x) - U$_{min}$", ylim=(-.2, 6.5))
c_.legend(fontsize=8.5, loc="upper center")

# D: S2, drift potential vs Ito effective potential with state-dependent noise
d_ = ax[1, 1]; p2 = SYSTEMS["S2_multiplicative"]
g2 = np.linspace(-2.6, 2.6, 1041)
V2 = -np.concatenate([[0], np.cumsum((f(g2[1:], p2)+f(g2[:-1], p2))/2*np.diff(g2))])
U2 = -np.log(stationary_pdf(p2, g2))
d_.plot(g2, shift(V2/p2["d0"]), color=GREY, lw=2, ls=":", label="Drift potential / d$_0$  (minimum at 0)")
d_.plot(g2, shift(U2), color=NAVY, lw=2.4, label=f"Ito -ln p with D(x)  (minimum at {g2[np.argmin(U2)]:.2f})")
cc, u = neglog_hist(paths["S2_multiplicative"], np.linspace(-2.6, 2.6, 105))
d_.plot(cc, u-u.min(), "o", ms=3.5, color="#116f67", label="S2 simulated")
ax2 = d_.twinx(); ax2.plot(g2, Dx(g2, p2), color="#c98a3c", lw=1.3); ax2.set_ylabel("D(x)", color="#c98a3c")
ax2.tick_params(axis="y", colors="#c98a3c"); ax2.grid(False); ax2.spines["top"].set_visible(False)
d_.set(title="D  S2 single well with D(x) = 0.5 - 0.1x + 0.1x$^2$", xlabel="State x", ylabel="U(x) - U$_{min}$", ylim=(-.2, 6.5))
d_.legend(fontsize=8.5, loc="upper center")
stats_out["D_U_min_location"] = float(g2[np.argmin(U2)])

fig.suptitle("Step 0b | Simulated Landau-Ginzburg potentials, shifted so the well minimum is zero (Liu et al. Fig. 2A convention)", fontsize=12)
fig.savefig(OUT/"suite_potential.png", dpi=150); plt.close(fig)
json.dump(stats_out, open(OUT/"potential_stats.json", "w"), indent=1)
print(json.dumps(stats_out, indent=1))
