"""Does the ordering across true parameters survive the observation maps? S1 with D = 0.0833, 0.125, 0.25 (barrier/D = 3, 2, 1)."""
import numpy as np, pandas as pd, sys
from run_maps import *
seeds = SEEDS[:16]; out = []
for D in [0.0833, 0.125, 0.25]:
    p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D; p["d1"] = 0.; p["d2"] = 0.
    x, mu, jm = simulate_with_means(p, seeds, N); t2x = exact_t2(p)
    base = np.linspace(-2, 2, NB+1)
    for mid in ["ID", "W20", "G20", "TANH1", "SINH"]:
        for si, seed in enumerate(seeds):
            rng = np.random.Generator(np.random.PCG64(seed+10000)); xx = x[si]; edges = base
            if mid == "ID": y = xx
            elif mid == "W20": y = movavg(xx, 20)
            elif mid == "G20": y = xx + .2*rng.standard_normal(len(xx))
            else: y = G[mid](xx); edges = np.linspace(G[mid](base[0]), G[mid](base[-1]), NB+1)
            b, r = analyse_obs(y, 1, p, edges, None)
            out.append(dict(D=D, map=mid, seed=seed, barrier=r["barrier"], d0=r["d0"], bod=r["barrier_over_d0"], t2=msm_t2(y, 120, DT), t2_exact=t2x))
    print(D, "done", flush=True)
df = pd.DataFrame(out); df.to_csv("trend_check.csv", index=False)
print(df.groupby(["map", "D"])[["barrier", "bod", "t2", "t2_exact"]].median().round(3).unstack("D").to_string())
