"""Paper 2, step 0c: observation maps and lift-plus-PCA applied to the step-0b systems.

The latent paths are the step-0b paths (same seeds, same draws; checked against step 0b below).
Each map turns the latent x(t) into an observed y(t); the step-0b KM pipeline (run_suite.analyse)
is then run on y at a lag of one observed step, plus a transition-operator (Markov-state) estimate
of the slowest implied timescale. One "token" is one saved step (0.02 time units).

Run: python run_maps.py   (about 6 min on two cores; writes outputs beside itself)
"""
from pathlib import Path
import json, sys
import numpy as np, pandas as pd
from scipy.signal import lfilter
from scipy import linalg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"diffusion-suite"))
import run_suite as rs
from run_suite import SYSTEMS, SEEDS, N, SUB, NB, f, Dx

DT = rs.DT                                # one token
MSM_LAGS = [6, 30, 60, 120, 300]          # tokens -> 0.12, 0.6, 1.2, 2.4, 6.0 time units
NQ = 20                                   # quantile states for the transition matrix
MAPS = {                                  # id: (label, family)
    "ID":     ("Identity (step 0b)", "baseline"),
    "B1":     ("Mean within one token", "averaging"),
    "B6":     ("6-token block mean", "averaging"),
    "W6":     ("6-token moving mean, stride 1", "context"),
    "W20":    ("20-token moving mean, stride 1", "context"),
    "W60":    ("60-token moving mean, stride 1", "context"),
    "G05":    ("Gaussian noise, SD 0.05", "noise"),
    "G20":    ("Gaussian noise, SD 0.2", "noise"),
    "T05":    ("Student-t(3) noise, SD 0.05", "noise"),
    "TANH1":  ("tanh(x)", "nonlinear"),
    "TANH2":  ("tanh(2x)", "nonlinear"),
    "SINH":   ("sinh(x)", "nonlinear"),
    "PLIN":   ("64-d linear lift, PC1", "pca"),
    "PNL":    ("64-d tanh lift, PC1", "pca"),
    "PNUI03": ("tanh lift + weak nuisance, PC1", "pca"),
    "PNUI2":  ("tanh lift + strong nuisance, PC1", "pca"),
}
G = {"TANH1": np.tanh, "TANH2": lambda x: np.tanh(2*x), "SINH": np.sinh}
NOISE = {"G05": ("g", .05), "G20": ("g", .2), "T05": ("t", .05)}
LIFT_SEED, NCH = 7000, 64
_L = np.random.Generator(np.random.PCG64(LIFT_SEED))
A_LIN, W_NL, B_NL, C_NUI = _L.normal(0, 1, NCH), _L.normal(0, 1, NCH), _L.normal(0, .5, NCH), _L.normal(0, 1, NCH)
LIFT = {"PLIN": dict(kind="lin", sigma=.5, kappa=0.), "PNL": dict(kind="nl", sigma=.1, kappa=0.),
        "PNUI03": dict(kind="nl", sigma=.1, kappa=.3), "PNUI2": dict(kind="nl", sigma=.1, kappa=2.)}
NUI_RATE = 10.                            # nuisance OU: relaxation time 0.1, unit variance


def simulate_with_means(p, seeds, n, sub=SUB, burn=20.):
    """run_suite.simulate with identical random draws, also returning the mean of x within each token."""
    h = DT/sub; k = len(seeds)
    rngs = [np.random.Generator(np.random.PCG64(s)) for s in seeds]
    x = np.array([r.normal(0, .3) for r in rngs])
    out = np.empty((k, n+1)); mean = np.empty((k, n)); jumps = np.zeros((k, n), np.int32)
    def advance(x, nsub, acc=None, rec=None):
        done = 0
        while done < nsub:
            m = min(5000, nsub-done)
            z = np.stack([r.standard_normal(m) for r in rngs], 1)
            if p["lam"] > 0:
                u = np.stack([r.random(m) for r in rngs], 1)
                js = np.stack([r.normal(0, p["s"], m) for r in rngs], 1)
                hit = u < p["lam"]*h
            for j in range(m):
                x = x + f(x, p)*h + np.sqrt(2*np.maximum(Dx(x, p), 0)*h)*z[j]
                if p["lam"] > 0 and hit[j].any():
                    x = x + hit[j]*js[j]
                    if rec is not None: rec += hit[j]
                if acc is not None: acc += x
            done += m
        return x
    x = advance(x, int(burn/h)); out[:, 0] = x
    for i in range(n):
        acc = np.zeros(k); rec = np.zeros(k, np.int32)
        x = advance(x, sub, acc, rec)
        out[:, i+1] = x; mean[:, i] = acc/sub; jumps[:, i] = rec
    return out, mean, jumps

def ou_null():
    """N0 exactly as in run_suite.main (exact OU update, a = 1, D = 0.5)."""
    xs = []
    for seed in SEEDS:
        rng = np.random.Generator(np.random.PCG64(seed)); r_ = np.exp(-DT); S = np.sqrt(.5)
        x0 = rng.normal(0, S); z = rng.normal(0, S*np.sqrt(1-r_*r_), N)
        xs.append(np.r_[x0, lfilter([1.], [1., -r_], z, zi=[r_*x0])[0]])
    return np.array(xs)

def movavg(x, w):
    c = np.cumsum(np.r_[0., x]); return (c[w:]-c[:-w])/w          # y[j] = mean(x[j..j+w-1])

def lift(x, spec, seed):
    """Fixed random 'encoder': 64 channels of x (linear or tanh features) plus optional 64 nuisance channels."""
    rng = np.random.Generator(np.random.PCG64(seed + 20000)); n = len(x)
    Z = np.outer(x, A_LIN) if spec["kind"] == "lin" else np.tanh(np.outer(x, W_NL) + B_NL)
    Z = Z + spec["sigma"]*rng.standard_normal((n, NCH))
    if spec["kappa"] > 0:
        r_ = np.exp(-NUI_RATE*DT)
        nu = lfilter([1.], [1., -r_], rng.normal(0, np.sqrt(1-r_*r_), n), zi=[r_*rng.normal()])[0]
        Z = np.hstack([Z, spec["kappa"]*np.outer(nu, C_NUI) + spec["sigma"]*rng.standard_normal((n, NCH))])
    return Z

def msm_t2(y, k, step, nq=NQ):
    """Slowest implied timescale from a row-normalised, symmetrised count matrix on quantile states."""
    q = np.quantile(y, np.linspace(0, 1, nq+1)[1:-1]); s = np.searchsorted(q, y)
    C = np.zeros((nq, nq)); np.add.at(C, (s[:-k], s[k:]), 1.); C = C + C.T
    ev = np.sort(linalg.eigvals(C/C.sum(1, keepdims=True)).real)[::-1]
    return float(-k*step/np.log(ev[1])) if 0 < ev[1] < 1 else np.nan

def exact_t2(p, lo=-3.5, hi=3.5, m=1200):
    """Slowest relaxation time of the continuous part: 1/|lambda_1| of L = f d/dx + D d2/dx2 (reflecting ends)."""
    g = np.linspace(lo, hi, m); h = g[1]-g[0]; Lm = np.zeros((m, m))
    for i in range(m):
        d, a = Dx(g[i], p)/h**2, f(g[i], p)/(2*h)
        lo_, hi_ = max(i-1, 0), min(i+1, m-1)
        Lm[i, lo_] += d - a; Lm[i, hi_] += d + a; Lm[i, i] -= 2*d
    ev = np.sort(np.abs(linalg.eigvals(Lm).real)); return float(1/ev[1])

def density_barrier(y, nb=30):
    """Depth of the shallower well of U = -ln p if the stationary histogram has two wells, else 0."""
    lo, hi = np.quantile(y, [.005, .995]); h, _ = np.histogram(y, np.linspace(lo, hi, nb+1), density=True)
    h = np.convolve(np.r_[h[0], h, h[-1]], np.ones(3)/3, "valid"); U = -np.log(np.maximum(h, 1e-12))
    mins = [i for i in range(nb) if (i == 0 or U[i] < U[i-1]) and (i == nb-1 or U[i] <= U[i+1])]
    if len(mins) < 2: return 0.0
    a, b = sorted(sorted(mins, key=lambda i: U[i])[:2])
    return float(U[a:b+1].max() - max(U[a], U[b]))

def analyse_obs(y, step, p, edges, jumps=None):
    """Step-0b KM pipeline at a lag of one observed step (step = tokens per observed sample)."""
    rs.DT = DT*step
    try: b, r = rs.analyse(y, 1, p, edges, jumps)
    finally: rs.DT = DT
    r["bistable_drift"] = bool(r["c1"] > 0 and r["c3"] < 0)
    r["barrier"] = r["barrier"] if r["bistable_drift"] else 0.0
    r["barrier_over_d0"] = r["barrier"]/r["d0"] if r["d0"] > 0 else np.nan
    return b, r


def main():
    cache = Path("/tmp/step0c_latent.npz")
    if cache.exists(): lat = dict(np.load(cache))
    else:
        lat = {}
        for name, p in SYSTEMS.items():
            x, mu, jm = simulate_with_means(p, SEEDS, N)
            lat[name], lat[name+"|mean"], lat[name+"|jumps"] = x, mu, jm
        lat["N0_OU_constant_noise"] = ou_null()
        np.savez(cache, **lat)
    systems = dict(SYSTEMS); systems["N0_OU_constant_noise"] = dict(a=-1., b=0., d0=.5, d1=0., d2=0., lam=0., s=0.)
    checks = {}
    old = Path("/tmp/step0b_paths.npz")                      # step-0b paths, if still cached
    if old.exists():
        o = np.load(old)
        checks["max_abs_diff_vs_step0b_paths"] = {k: float(np.abs(lat[k][:, 1:].ravel() - o[k]).max()) for k in o.files}
    checks["exact_t2"] = {"S1_double_well": exact_t2(SYSTEMS["S1_double_well"]),
                          "S2_multiplicative": exact_t2(SYSTEMS["S2_multiplicative"], -6, 6),
                          "N0_OU_constant_noise": exact_t2(systems["N0_OU_constant_noise"], -5, 5)}

    if "--summary-only" in sys.argv:                       # reuse per_seed.csv, redo ratios and summary only
        return summarise(pd.read_csv(HERE/"per_seed.csv"), checks)
    rows, binrows, dens, examples = [], [], {}, {}
    grid = np.linspace(-3, 3, 61)
    for name, p in systems.items():
        X = lat[name]; sd = X.std()
        base = np.linspace(-2, 2, NB+1) if p["b"] > 0 else (np.linspace(-3*np.sqrt(.5), 3*np.sqrt(.5), NB+1)
                                                           if name.startswith("N0") else np.linspace(-3*sd, 3*sd, NB+1))
        qlo, qhi = float((X < -.5).mean()), float((X < .5).mean())      # core thresholds as quantiles
        jm = lat.get(name+"|jumps") if p["lam"] > 0 else None
        # PCA is fitted once per system and lift on all seeds pooled (a frozen encoder and a frozen projection)
        pcs = {}
        for mid, spec in LIFT.items():
            S1_, S2_, Sx, cnt = 0., 0., 0., 0
            for si, seed in enumerate(SEEDS):
                Z = lift(X[si], spec, seed); S1_ = S1_ + Z.sum(0); S2_ = S2_ + Z.T @ Z; Sx = Sx + Z.T @ X[si]; cnt += len(Z)
            mu = S1_/cnt; cov = S2_/cnt - np.outer(mu, mu); w, v = np.linalg.eigh(cov)
            sign = np.sign(v[:, -1] @ (Sx/cnt - mu*X.mean())) or 1.            # one global sign and scale per projection
            pcs[mid] = dict(mu=mu, v1=v[:, -1]*sign/np.sqrt(w[-1])*sd, v2=v[:, -2],
                            evr1=float(w[-1]/w.sum()), evr2=float(w[-2]/w.sum()))
        for mid, (label, fam) in MAPS.items():
            if mid == "B1" and name+"|mean" not in lat: continue      # N0 uses an exact update: no sub-token path
            ys, jjs, extras, step, edges = [], [], [], 1, base
            for si, seed in enumerate(SEEDS):
                x = X[si]; jj, extra = None if jm is None else jm[si], {}
                rng = np.random.Generator(np.random.PCG64(seed + 10000))
                if mid == "ID": y = x
                elif mid == "B1": y = lat[name+"|mean"][si]; jj = None if jm is None else jm[si][1:]
                elif mid == "B6": y = x[:(len(x)//6)*6].reshape(-1, 6).mean(1); step, jj = 6, None
                elif fam == "context":
                    w = int(mid[1:]); y = movavg(x, w); jj = None if jm is None else jm[si][w-1:]
                elif fam == "noise":
                    kind, s = NOISE[mid]
                    e = rng.standard_normal(len(x)) if kind == "g" else rng.standard_t(3, len(x))/np.sqrt(3)
                    y = x + s*e
                elif fam == "nonlinear":
                    y = G[mid](x); edges = np.linspace(G[mid](base[0]), G[mid](base[-1]), NB+1)
                else:
                    pc = pcs[mid]; Z = lift(x, LIFT[mid], seed) - pc["mu"]; y = Z @ pc["v1"]; y2 = Z @ pc["v2"]
                    extra = dict(corr_pc1_latent=abs(np.corrcoef(y, x)[0, 1]), corr_pc2_latent=abs(np.corrcoef(y2, x)[0, 1]),
                                 evr1=pc["evr1"], evr2=pc["evr2"])
                ys.append(y); jjs.append(jj); extras.append(extra)
            pooled = np.concatenate(ys)
            if p["b"] > 0: lo, hi = np.quantile(pooled, [qlo, qhi])      # core thresholds: pooled quantiles of the observed coordinate
            m_, s_ = pooled.mean(), pooled.std()
            dens[f"{name}|{mid}"] = np.histogram((pooled-m_)/s_, grid, density=True)[0]
            for si, seed in enumerate(SEEDS):
                y, jj = ys[si], jjs[si]
                try: b, r = analyse_obs(y, step, p, edges, jj)
                except Exception as err:
                    r, b = dict(error=str(err)[:80]), None
                r.update(extras[si])
                if b is not None:                                     # share of steps where the fitted quadratic D is not positive
                    r["dfit_nonpositive"] = float((r["d0"] + r["d1"]*y + r["d2"]*y*y <= 0).mean())
                for k in MSM_LAGS:
                    r[f"t2_lag{k*DT:g}"] = msm_t2(y, k//step, DT*step) if k % step == 0 else np.nan
                if p["b"] > 0:
                    st = np.where(y < lo, -1, np.where(y > hi, 1, 0)); nz = st[np.flatnonzero(st)]
                    r["switches_per_1000"] = float((np.diff(nz) != 0).sum()/(len(y)*DT*step)*1000)
                r["density_barrier"] = density_barrier(y); r["sd"] = float(y.std())
                rows.append(dict(system=name, map=mid, family=fam, seed=seed, step_tokens=step, **r))
                if b is not None:
                    binrows.append(pd.DataFrame(dict(system=name, map=mid, seed=seed, bin_id=np.arange(NB), count=b["count"],
                        eligible=b["count"] >= rs.MIN, xmean=b["xmean"], drift=b["drift"], second_res=b["second_res"])))
                if si == 0 and name == "S1_double_well": examples[mid] = y[:10000//step].astype(np.float32)
        print(name, "done", flush=True)

    runs = pd.DataFrame(rows); runs.to_csv(HERE/"per_seed.csv", index=False)
    pd.concat(binrows, ignore_index=True).to_csv(HERE/"bin_estimates.csv", index=False)
    np.savez(HERE/"density.npz", grid=grid, **dens); np.savez(HERE/"examples_S1_seed5100.npz", **examples)
    summarise(runs, checks)

def summarise(runs, checks):
    # ratios to the identity map on the same seed, then medians
    key = ["system", "seed"]; ratio_cols = ["barrier", "barrier_over_d0", "d0", "flag_rate", "t2_lag2.4", "t2_lag0.6", "t2_lag6", "switches_per_1000", "sd"]
    idm = runs[runs["map"] == "ID"].set_index(key)[[c for c in ratio_cols if c in runs]]
    j = runs.join(idm.add_suffix("_ID"), on=key)
    for c in idm.columns: j[c+"_ratio"] = j[c]/j[c+"_ID"]
    j["d2_dimless"] = j.d2*j.sd**2/j.d0
    agg = j.groupby(["system", "map"], sort=False).agg(
        n=("seed", "size"), bistable_drift=("bistable_drift", "mean"), density_two_wells=("density_barrier", lambda v: (v > .2).mean()),
        barrier=("barrier", "median"), barrier_ratio=("barrier_ratio", "median"),
        barrier_over_d0=("barrier_over_d0", "median"), barrier_over_d0_ratio=("barrier_over_d0_ratio", "median"),
        d0=("d0", "median"), d0_ratio=("d0_ratio", "median"), d1=("d1", "median"), d2=("d2", "median"),
        d2_dimless=("d2_dimless", "median"), d2_positive=("d2", lambda v: (v > 0).mean()), stateD_detect=("pF", lambda v: (v < .05).mean()),
        flag_rate=("flag_rate", "median"), flag_rate_ratio=("flag_rate_ratio", "median"),
        hit_rate=("hit_rate", "mean"), false_flags=("false_flags_per_time", "mean"),
        t2_lag06=("t2_lag0.6", "median"), t2_lag24=("t2_lag2.4", "median"), t2_lag24_ratio=("t2_lag2.4_ratio", "median"),
        t2_lag06_ratio=("t2_lag0.6_ratio", "median"), t2_lag6=("t2_lag6", "median"), t2_lag6_ratio=("t2_lag6_ratio", "median"),
        dfit_nonpositive=("dfit_nonpositive", "median"),
        switches=("switches_per_1000", "median"), switches_ratio=("switches_per_1000_ratio", "median"),
        sd_ratio=("sd_ratio", "median"), corr_pc1=("corr_pc1_latent", "median"), corr_pc2=("corr_pc2_latent", "median"),
        evr1=("evr1", "median"))
    agg.insert(0, "label", [MAPS[m][0] for m in agg.index.get_level_values("map")])
    agg.to_csv(HERE/"summary.csv")
    meta = dict(token=DT, seeds=SEEDS, intervals=N, msm_lags_tokens=MSM_LAGS, msm_states=NQ, maps={k: v[0] for k, v in MAPS.items()},
                noise=NOISE, lifts=LIFT, lift_seed=LIFT_SEED, channels=NCH, nuisance_rate=NUI_RATE,
                noise_rng="PCG64(seed + 10000)", lift_noise_rng="PCG64(seed + 20000)", checks=checks,
                numpy=np.__version__, pandas=pd.__version__)
    (HERE/"config.json").write_text(json.dumps(meta, indent=2))
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print(json.dumps(checks, indent=1)); print(agg.round(3).to_string())

if __name__ == "__main__":
    main()
