"""Step 1 of Part 4: trend check on a second and third system, same five maps and 16 seeds as trend_check.py (S1).
S2 (OU drift, state-dependent noise D(x) = 0.5 - 0.1 x + d2 x^2): d2 = 0, 0.1, 0.2. Readouts: d2 and the scale-free d2 * var(y) / d0.
S3 (S1 double well plus compound-Poisson jumps, jump SD 0.8): rate = 0.025, 0.05, 0.1. Readouts: steps flagged beyond 3 whitened SD
per time unit, the KM jump-rate estimate and the implied timescale t2.
Writes trend_check2.csv and latent_var.json (latent variance per level, used by calibration.py).
"""
import json
import numpy as np, pandas as pd
from run_maps import *

seeds = SEEDS[:16]; MAPS5 = ["ID", "W20", "G20", "TANH1", "SINH"]
LEVELS = [("S2_multiplicative", "d2", v) for v in [0., .1, .2]] + [("S3_jump_diffusion", "lam", v) for v in [.025, .05, .1]]

def observe(mid, x, seed, base):
    rng = np.random.Generator(np.random.PCG64(seed+10000)); edges = base
    if mid == "ID": y = x
    elif mid == "W20": y = movavg(x, 20)
    elif mid == "G20": y = x + .2*rng.standard_normal(len(x))
    else: y = G[mid](x); edges = np.linspace(G[mid](base[0]), G[mid](base[-1]), NB+1)
    return y, edges

if __name__ == "__main__":
    out, var = [], {}
    for name, key, val in LEVELS:
        p = dict(SYSTEMS[name]); p[key] = val
        x, mu, jm = simulate_with_means(p, seeds, N); var[f"{name}|{val}"] = float(x.var())
        base = np.linspace(-2, 2, NB+1) if p["b"] > 0 else np.linspace(-3*x.std(), 3*x.std(), NB+1)
        for mid in MAPS5:
            for si, seed in enumerate(seeds):
                y, edges = observe(mid, x[si], seed, base)
                jj = jm[si] if (p["lam"] > 0 and mid != "W20") else None
                b, r = analyse_obs(y, 1, p, edges, jj)
                out.append(dict(system=name, level_key=key, level=val, map=mid, seed=seed, d0=r["d0"], d1=r["d1"], d2=r["d2"],
                                d2_scalefree=r["d2"]*y.var()/r["d0"] if r["d0"] > 0 else np.nan, pF=r["pF"],
                                flag_rate=r["flag_rate"], lam_km=r["lam_km"], hit_rate=r.get("hit_rate", np.nan),
                                bod=r["barrier_over_d0"], t2=msm_t2(y, 120, DT), true_jumps_per_time=jm[si].sum()/(N*DT)))
        print(name, key, val, "done", flush=True)
    df = pd.DataFrame(out); df.to_csv("trend_check2.csv", index=False)
    json.dump(var, open("latent_var.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    s2 = df[df.system.str.startswith("S2")]; s3 = df[df.system.str.startswith("S3")]
    print(s2.groupby(["map", "level"])[["d2", "d2_scalefree"]].median().round(3).unstack("level").to_string())
    print(s2.groupby(["map", "level"]).d2.apply(lambda v: (v > 0).mean()).unstack("level").to_string())
    print(s3.groupby(["map", "level"])[["flag_rate", "lam_km", "t2"]].median().round(3).unstack("level").to_string())
