"""Paper 2, step 0b: direct-observation calibration of the Kramers-Moyal pipeline
on the three ingredients of a Landau-Ginzburg jump-diffusion (double well,
state-dependent noise, Poisson jumps) plus no-jump and constant-noise nulls.
Run: python run_suite.py   (writes outputs beside itself)

All SDEs are written in Ito form  dx = f(x) dt + sqrt(2 D(x)) dW + dJ,
so the first two infinitesimal KM coefficients are exactly f(x) and D(x)
(plus lambda*s^2 in D2 when jumps are present). No noise-induced drift is added.
"""
from pathlib import Path
import json, platform
import numpy as np, scipy, pandas as pd, matplotlib
from scipy import integrate, stats
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
DT, SUB = 0.02, 20                      # saved step, Euler-Maruyama substeps per saved step
SEEDS = list(range(5100, 5132))
N = 50000                               # saved intervals = 1000 time units
LENGTHS = [2500, 12500, 50000]
LAGS = [1, 5, 25, 50]
NB, MIN = 21, 50
JUMP_Z = 3.0                            # preprint-style whitened-residual threshold

SYSTEMS = {
  # S1: symmetric double well, additive noise. U = -x^2/2 + x^4/4, barrier 1/4, D = 0.125 -> dU/D = 2
  "S1_double_well": dict(a=1., b=1., d0=.125, d1=0., d2=0., lam=0., s=0.),
  # S2: single well with quadratic (multiplicative) diffusion, preprint sign pattern d1<0, d2>0
  "S2_multiplicative": dict(a=-1., b=0., d0=.5, d1=-.1, d2=.1, lam=0., s=0.),
  # S3: S1 plus compound-Poisson Gaussian jumps
  "S3_jump_diffusion": dict(a=1., b=1., d0=.125, d1=0., d2=0., lam=.05, s=.8),
}
# drift f(x) = a x - b x^3 ; D(x) = d0 + d1 x + d2 x^2

def f(x, p): return p["a"]*x - p["b"]*x**3
def Dx(x, p): return p["d0"] + p["d1"]*x + p["d2"]*x*x

def stationary_pdf(p, grid):
    """Ito stationary density of the continuous part: p ~ exp(int f/D) / D."""
    g = f(grid, p)/Dx(grid, p)
    phi = integrate.cumulative_trapezoid(g, grid, initial=0)
    w = np.exp(phi - phi.max())/Dx(grid, p)
    return w/np.trapezoid(w, grid)

def simulate(p, seeds, n, sub=SUB, burn=20.):
    h = DT/sub
    k = len(seeds)
    rngs = [np.random.Generator(np.random.PCG64(s)) for s in seeds]
    x = np.array([r.normal(0, .3) for r in rngs])
    out = np.empty((k, n+1)); jumps = np.zeros((k, n), np.int32)
    def advance(x, nsub, rec=None):
        CH = 5000
        done = 0
        while done < nsub:
            m = min(CH, nsub-done)
            z = np.stack([r.standard_normal(m) for r in rngs], 1)
            if p["lam"] > 0:
                u = np.stack([r.random(m) for r in rngs], 1)
                js = np.stack([r.normal(0, p["s"], m) for r in rngs], 1)
                hit = u < p["lam"]*h
            for j in range(m):
                x = x + f(x, p)*h + np.sqrt(2*np.maximum(Dx(x, p), 0)*h)*z[j]
                if p["lam"] > 0 and hit[j].any():
                    x = x + hit[j]*js[j]
                    if rec is not None: rec[:, (done+j)//sub] += hit[j]
            done += m
        return x
    x = advance(x, int(burn/h))
    out[:, 0] = x
    for blk in range(0, n, 500):                      # 500 saved steps per block
        m = min(500, n-blk)
        rec = np.zeros((k, m), np.int32) if p["lam"] > 0 else None
        # integrate m saved steps, storing each saved point
        for i in range(m):
            x = advance(x, sub, None if rec is None else rec[:, i:i+1])
            out[:, blk+i+1] = x
        if rec is not None: jumps[:, blk:blk+m] = rec
    return out, jumps

def km_bins(x, k, edges, stride=1):
    lag = k*DT
    u, dx = x[:-k][::stride], (x[k:]-x[:-k])[::stride]
    i = np.searchsorted(edges, u, side="right")-1
    ok = (i >= 0) & (i < len(edges)-1)
    bc = lambda v=None: np.bincount(i[ok], None if v is None else v[ok], minlength=len(edges)-1)
    c = bc(); den = np.where(c, c, np.nan)
    xm = bc(u)/den
    m1 = bc(dx)/den
    m2 = bc(dx**2)/den
    return dict(i=i, ok=ok, u=u, dx=dx, count=c, xmean=xm, drift=m1/lag,
                second_raw=m2/(2*lag), second_res=(m2-m1**2)/(2*lag),
                m4=bc(dx**4)/den/lag, m6=bc(dx**6)/den/lag, lag=lag)

def wls(X, y, w):
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X*W[:, None], y*W, rcond=None)
    rss = np.sum(w*(y-X@beta)**2)
    return beta, rss

def ftest(b):
    g = b["count"] >= MIN
    xm, w, y = b["xmean"][g], b["count"][g].astype(float), b["second_res"][g]
    _, rss2 = wls(np.c_[np.ones_like(xm), xm, xm**2], y, w)
    _, rss0 = wls(np.ones((len(xm), 1)), y, w)
    dfd = max(len(xm)-3, 1)
    return stats.f.sf(((rss0-rss2)/2)/(rss2/dfd), 2, dfd)

def analyse(x, k, p, edges, true_jumps=None):
    b = km_bins(x, k, edges)
    g = b["count"] >= MIN
    xm, w = b["xmean"][g], b["count"][g].astype(float)
    # cubic drift fit  f = c0 + c1 x + c3 x^3  (Landau-Ginzburg normal form + offset)
    X3 = np.c_[np.ones_like(xm), xm, xm**3]
    cf, _ = wls(X3, b["drift"][g], w)
    # quadratic diffusion fit on drift-corrected residual moment, nested F-test vs constant
    y = b["second_res"][g]
    X2 = np.c_[np.ones_like(xm), xm, xm**2]; dq, rss2 = wls(X2, y, w)
    _, rss0 = wls(np.ones((len(xm), 1)), y, w)
    nb = len(xm); F = ((rss0-rss2)/2)/(rss2/max(nb-3, 1))
    pF = stats.f.sf(F, 2, max(nb-3, 1))
    # nonparametric jump moments (Anvari et al. 2016 style), pooled over central bins
    cen = g & (np.abs(b["xmean"]) < (1.5 if p["b"] > 0 else 1.0))
    wc = b["count"][cen]
    M4 = np.average(b["m4"][cen], weights=wc); M6 = np.average(b["m6"][cen], weights=wc)
    s2 = M6/(5*M4); lam = M4/(3*s2**2)
    # preprint-style detection: whitened residual beyond JUMP_Z
    a1 = cf[0] + cf[1]*b["u"] + cf[2]*b["u"]**3
    dvar = np.polyval(dq[::-1], b["u"])
    r = (b["dx"]-a1*b["lag"])/np.sqrt(np.maximum(2*dvar*b["lag"], 1e-12))
    flag = np.abs(r) > JUMP_Z
    pF_no = pF if k == 1 else ftest(km_bins(x, k, edges, stride=k))   # non-overlapping increments
    res = dict(c0=cf[0], c1=cf[1], c3=cf[2], d0=dq[0], d1=dq[1], d2=dq[2], F=F, pF=pF, pF_nonoverlap=pF_no,
               bins=nb, lam_km=lam, s_km=np.sqrt(s2), flag_rate=flag.mean()/b["lag"],
               n_flag=int(flag.sum()))
    if cf[1] > 0 and cf[2] < 0:   # double-well shape recovered
        res["barrier"] = cf[1]**2/(4*(-cf[2]))
    else:
        res["barrier"] = np.nan
    if true_jumps is not None and k == 1:
        tj = true_jumps[:len(b["dx"])] > 0
        res["hit_rate"] = flag[tj].mean() if tj.any() else np.nan
        res["false_flags_per_time"] = (flag & ~tj).sum()/(len(b["dx"])*DT)
    return b, res

def coupled_step_check(p, seed=SEEDS[0], n=10000):
    """Same Brownian path integrated at h = DT/SUB and h = DT/(2 SUB) (continuous part only)."""
    rng = np.random.Generator(np.random.PCG64(seed)); h2 = DT/(2*SUB)
    xf = xc = 0.3; pf, pc = [], []
    for _ in range(n):
        z = rng.standard_normal(2*SUB)
        for j in range(2*SUB):
            xf = xf + f(xf, p)*h2 + np.sqrt(2*max(Dx(xf, p), 0)*h2)*z[j]
        zc = (z[0::2]+z[1::2])/np.sqrt(2)
        for j in range(SUB):
            xc = xc + f(xc, p)*2*h2 + np.sqrt(2*max(Dx(xc, p), 0)*2*h2)*zc[j]
        pf.append(xf); pc.append(xc)
    pf, pc = np.array(pf), np.array(pc)
    return dict(step_check_rms_path_diff=float(np.sqrt(np.mean((pf-pc)**2))), step_check_path_sd=float(pf.std()),
                step_check_var_fine=float(pf.var()), step_check_var_coarse=float(pc.var()))

def transitions(x, lo=-.5, hi=.5):
    """Core-to-core switches and residence times between cores."""
    st = np.where(x < lo, -1, np.where(x > hi, 1, 0))
    nz = np.flatnonzero(st); s = st[nz]
    ch = np.flatnonzero(np.diff(s) != 0)
    t = nz[ch+1]*DT
    return len(ch), np.diff(t)

def mfpt(p, x0=-.5, xb=.5, lo=-4):
    """Exact mean first-passage time x0 -> xb for additive-noise S1 (reflecting at lo)."""
    U = lambda y: -(p["a"]*y**2/2 - p["b"]*y**4/4)
    D = p["d0"]
    inner = lambda y: integrate.quad(lambda z: np.exp(-U(z)/D), lo, y)[0]
    return integrate.quad(lambda y: np.exp(U(y)/D)*inner(y), x0, xb)[0]/D

def main():
    rows, binrows, checks = [], [], {}
    trajs = {}
    for name, p in SYSTEMS.items():
        x, jumps = simulate(p, SEEDS, N)
        trajs[name] = (x, jumps)
        sd = x.std()
        edges = np.linspace(-3*sd, 3*sd, NB+1) if p["b"] == 0 else np.linspace(-2, 2, NB+1)
        grid = np.linspace(-4, 4, 4001)
        pdf = stationary_pdf(p, grid)
        tv = np.trapezoid(grid**2*pdf, grid)
        ck = dict(var_sim=float(x[:, 1:].var()), var_continuous_theory=float(tv))
        if name == "S1_double_well":
            n, res = zip(*[transitions(xi) for xi in x])
            allres = np.concatenate(res)
            ck.update(switches_per_path=float(np.mean(n)), mean_residence=float(allres.mean()),
                      mfpt_exact=mfpt(p), kramers_asymptotic=float(2*np.pi/np.sqrt(2*p["a"]*p["a"])*np.exp(.25/p["d0"])))
        if p["lam"] > 0:
            ck.update(jumps_per_time=float(jumps.sum()/(len(SEEDS)*N*DT)), lam_true=p["lam"])
        ck.update(coupled_step_check(p))
        if p["lam"] > 0:      # pooled nonparametric jump moments, all seeds, T=1000, lag 0.02
            M4 = M6 = 0.; c = 0
            for xi in x:
                bb = km_bins(xi, 1, edges); sel = (bb["count"] >= MIN) & (np.abs(bb["xmean"]) < 1.5)
                M4 += np.sum(bb["m4"][sel]*bb["count"][sel]); M6 += np.sum(bb["m6"][sel]*bb["count"][sel]); c += bb["count"][sel].sum()
            s2 = (M6/c)/(5*M4/c)
            ck.update(pooled_lam_km=float((M4/c)/(3*s2*s2)), pooled_s_km=float(np.sqrt(s2)), s_true=p["s"])
        checks[name] = ck
        for si, seed in enumerate(SEEDS):
            for n in LENGTHS:
                y = x[si, :n+1]
                for k in LAGS:
                    b, r = analyse(y, k, p, edges, jumps[si, :n] if p["lam"] > 0 else None)
                    key = dict(system=name, seed=seed, duration=n*DT, lag=k*DT)
                    rows.append({**key, **r})
                    if n == N:
                        tf = f(b["xmean"], p); td = Dx(b["xmean"], p) + p["lam"]*p["s"]**2/2
                        binrows.append(pd.DataFrame(dict(**key, bin_id=np.arange(NB), count=b["count"],
                            eligible=b["count"] >= MIN, xmean=b["xmean"], drift=b["drift"], drift_truth=tf,
                            second_raw=b["second_raw"], second_res=b["second_res"], D_truth=td)))
    # constant-noise null for the F-test: exact OU (a=1, D=.5), same seeds as step 0
    from scipy.signal import lfilter
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed)); r_ = np.exp(-DT); S = np.sqrt(.5)
        x0 = rng.normal(0, S); z = rng.normal(0, S*np.sqrt(1-r_*r_), N)
        x = np.r_[x0, lfilter([1.], [1., -r_], z, zi=[r_*x0])[0]]
        p = dict(a=-1., b=0., d0=.5, d1=0., d2=0., lam=0., s=0.)
        edges = np.linspace(-3*S, 3*S, NB+1)
        for n in LENGTHS:
            for k in LAGS:
                _, r = analyse(x[:n+1], k, p, edges)
                rows.append(dict(system="N0_OU_constant_noise", seed=seed, duration=n*DT, lag=k*DT, **r))
    runs = pd.DataFrame(rows); bins = pd.concat(binrows, ignore_index=True)
    runs.to_csv(OUT/"per_seed.csv", index=False); bins.to_csv(OUT/"bin_estimates.csv", index=False)
    agg = runs.groupby(["system", "duration", "lag"]).agg(
        c1=("c1", "mean"), c1_sd=("c1", "std"), c3=("c3", "mean"), c3_sd=("c3", "std"),
        barrier=("barrier", "median"), barrier_valid=("barrier", lambda v: np.isfinite(v).mean()),
        d0=("d0", "mean"), d1=("d1", "mean"), d2=("d2", "mean"),
        stateD_detect=("pF", lambda v: (v < .05).mean()),
        stateD_detect_nonoverlap=("pF_nonoverlap", lambda v: (v < .05).mean()),
        lam_km=("lam_km", "median"), s_km=("s_km", "median"),
        flag_rate=("flag_rate", "mean"), hit_rate=("hit_rate", "mean"),
        false_flags=("false_flags_per_time", "mean"))
    agg.to_csv(OUT/"summary.csv")
    meta = dict(dt=DT, substeps=SUB, seeds=SEEDS, intervals=LENGTHS, lag_steps=LAGS, n_bins=NB,
                min_pairs=MIN, jump_threshold_z=JUMP_Z, systems=SYSTEMS, convention="Ito",
                integrator="Euler-Maruyama, burn-in 20 time units", rng="PCG64 per seed",
                checks=checks, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, pandas=pd.__version__, matplotlib=matplotlib.__version__)
    (OUT/"config.json").write_text(json.dumps(meta, indent=2))
    figures(trajs, bins, runs)
    pd.set_option("display.width", 250)
    print(json.dumps(checks, indent=1)); print(agg.round(4).to_string())

def figures(trajs, bins, runs):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .18})
    C = {0.02: "#116f67", 1.0: "#a54816"}
    fig, ax = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
    titles = {"S1_double_well": "S1 double well", "S2_multiplicative": "S2 state-dependent noise",
              "S3_jump_diffusion": "S3 double well + jumps"}
    for row, (name, (x, _)) in enumerate(trajs.items()):
        t = np.arange(10001)*DT
        ax[row, 0].plot(t, x[0, :10001], lw=.6, color="#177b78")
        ax[row, 0].set(title=f"{titles[name]}: one path (200 units)", xlabel="Time", ylabel="x")
        sub = bins[(bins.system == name) & bins.eligible]
        for col, (m, lab) in enumerate([("drift", "Drift  D1(x)"), ("second_res", "Diffusion  D2(x)")], 1):
            for lag in (0.02, 1.0):
                s = sub[sub.lag == lag].groupby("bin_id")
                av = s[[m, "xmean", "drift_truth", "D_truth"]].mean()
                se = s[m].sem()*stats.t.ppf(.975, s.size()-1)
                ax[row, col].errorbar(av.xmean, av[m], yerr=se, fmt=".", color=C[lag], capsize=2, label=f"Lag {lag:g}")
            tr = sub[sub.lag == 0.02].groupby("bin_id")[["xmean", "drift_truth" if m == "drift" else "D_truth"]].mean()
            ax[row, col].plot(tr.xmean, tr.iloc[:, 1], color="#1b344a", lw=1.6, label="Infinitesimal truth")
            ax[row, col].set(title=f"{titles[name]}: {lab}", xlabel="State x"); ax[row, col].legend(fontsize=8)
    fig.suptitle("Step 0b | KM recovery on directly observed Landau-Ginzburg ingredients (1,000 units, 32 seeds)", fontsize=14)
    fig.savefig(OUT/"suite_recovery.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 5.6), layout="constrained")
    lab = {"N0_OU_constant_noise": "N0 constant-noise OU (null)", "S1_double_well": "S1 double well, additive",
           "S2_multiplicative": "S2 true state-dependent noise", "S3_jump_diffusion": "S3 double well + jumps"}
    col = {"N0_OU_constant_noise": "#8a8a8a", "S1_double_well": "#2a9d8f", "S2_multiplicative": "#1b344a", "S3_jump_diffusion": "#a54816"}
    L = runs[runs.duration == 1000.].groupby(["system", "lag"])
    for sysn in ["N0_OU_constant_noise", "S1_double_well", "S2_multiplicative"]:
        ov = L["pF"].apply(lambda v: (v < .05).mean()).loc[sysn]
        no = L["pF_nonoverlap"].apply(lambda v: (v < .05).mean()).loc[sysn]
        ax[0].plot(ov.index, ov.values, "-o", color=col[sysn], label=sysn.split("_")[0] + " overlapping")
        ax[0].plot(no.index, no.values, "--s", color=col[sysn], mfc="white", label=sysn.split("_")[0] + " non-overlapping")
    ax[0].axhline(.05, color="grey", lw=.8)
    ax[0].set_xscale("log"); ax[0].set_ylim(-.03, 1.05)
    ax[0].set(title="A  Quadratic-vs-constant noise F-test, T = 1,000", xlabel="Lag", ylabel="Fraction of seeds with p < 0.05")
    ax[0].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    ax[0].text(.02, .62, "N0 constant-noise OU (null)\nS1 additive double well\nS2 true state-dependent noise", transform=ax[0].transAxes, fontsize=8, va="top")
    fr = L["flag_rate"].mean()
    for sysn in ["N0_OU_constant_noise", "S1_double_well", "S3_jump_diffusion"]:
        ax[1].plot(fr.loc[sysn].index, fr.loc[sysn].values, "-o", color=col[sysn], label=lab[sysn])
    ax[1].axhline(SYSTEMS["S3_jump_diffusion"]["lam"], color="#a54816", ls="--", lw=.8, label="True S3 jump rate 0.05")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set(title="B  Steps with |whitened residual| > 3, T = 1,000", xlabel="Lag", ylabel="Flags per time unit"); ax[1].legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2, frameon=False)
    s1 = runs[(runs.system == "S1_double_well") & (runs.lag == 0.02)]
    for dur, c in [(50., "#8bc8bd"), (250., "#2a9d8f"), (1000., "#1b344a")]:
        v = s1[s1.duration == dur].barrier.dropna()
        ax[2].hist(v, bins=np.linspace(0, .6, 31), histtype="step", lw=2, color=c, label=f"T = {dur:g} ({len(v)}/32 fits bistable)")
    ax[2].axvline(.25, color="k", lw=1, ls=":", label="True barrier 0.25")
    ax[2].set(title="C  S1 barrier from cubic drift fit, lag 0.02", xlabel="Barrier height", ylabel="Seeds"); ax[2].legend(fontsize=8)
    fig.savefig(OUT/"suite_tests.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    main()
