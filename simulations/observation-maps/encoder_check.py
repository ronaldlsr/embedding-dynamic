"""Trained-encoder check: a 1-D bottleneck MLP autoencoder on the 64-d lifts of S1 (PNL: tanh lift; PNUI2: strong fast nuisance).
Three true noise levels D = 0.0833, 0.125, 0.25 (barrier/D = 3, 2, 1; true barrier 0.25 throughout).
The encoder is trained once on pooled frames from all three levels (frozen), 5 initialisation seeds, then the step-0b KM pipeline and
the transition-matrix timescale are run on its 1-D output. PC1 (pooled) is given for comparison.
Output sign and scale are fixed from the latent (sign by correlation, scale to the latent SD), as for PCA in step 0c.
"""
import numpy as np, pandas as pd, torch, time
from pathlib import Path
from run_maps import *
torch.set_num_threads(2)
DS = [0.0833, 0.125, 0.25]; seeds = SEEDS[:16]; HERE = Path(__file__).resolve().parent
cache = Path("/tmp/enc_latent.npz")
if cache.exists(): lat = dict(np.load(cache))
else:
    lat = {}
    for D in DS:
        p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D; p["d1"] = 0.; p["d2"] = 0.
        lat[str(D)] = simulate_with_means(p, seeds, N)[0][:, 1:]; print("latent", D, flush=True)
    np.savez(cache, **lat)
def frames(mid, D, si): return lift(lat[str(D)][si], LIFT[mid], seeds[si]).astype(np.float32)

def train(Zs, init_seed, epochs=8):
    torch.manual_seed(init_seed); d = Zs.shape[1]
    enc = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    dec = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(), torch.nn.Linear(64, d))
    opt = torch.optim.Adam(list(enc.parameters())+list(dec.parameters()), 2e-3)
    X = torch.from_numpy(Zs); n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n); tot = 0.
        for i in range(0, n, 1024):
            b = X[perm[i:i+1024]]; loss = ((dec(enc(b))-b)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()*len(b)
    return enc, tot/n

rows = []
for mid in ["PNL", "PNUI2"]:
    t0 = time.time()
    tr = np.concatenate([frames(mid, D, si)[::5] for D in DS for si in range(len(seeds))])
    mu = tr.mean(0); sdv = tr.std(0)+1e-6; trn = (tr-mu)/sdv
    # PC1 baseline, pooled
    w, v = np.linalg.eigh(np.cov(trn.T)); pc1 = v[:, -1]
    models = {"PC1": None}
    for k in range(5): models[f"AE{k}"] = train(trn, 100+k)
    xs_all = np.concatenate([lat[str(D)].ravel() for D in DS]); xsd = xs_all.std()
    for name, m in models.items():
        enc = None if m is None else m[0]
        def enc_fn(Z):
            Zn = (Z-mu)/sdv
            if enc is None: return Zn@pc1
            with torch.no_grad(): return enc(torch.from_numpy(Zn.astype(np.float32))).numpy()[:, 0]
        ys = {(D, si): enc_fn(frames(mid, D, si)) for D in DS for si in range(len(seeds))}
        allx = np.concatenate([lat[str(D)][si] for D in DS for si in range(len(seeds))]); ally = np.concatenate(list(ys.values()))
        c = np.corrcoef(ally, allx)[0, 1]; sign = np.sign(c) or 1.; a, b = ally.mean(), ally.std()
        for D in DS:
            p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D; p["d1"] = 0.; p["d2"] = 0.
            for si, seed in enumerate(seeds):
                y = sign*(ys[(D, si)]-a)/b*xsd; edges = np.linspace(-2, 2, NB+1)
                try: bb, r = analyse_obs(y, 1, p, edges, None)
                except Exception as err: continue
                rows.append(dict(lift=mid, model=name, D=D, seed=seed, corr_x=abs(np.corrcoef(y, lat[str(D)][si])[0, 1]),
                    barrier=r["barrier"], d0=r["d0"], d2=r["d2"], bod=r["barrier_over_d0"], flag_rate=r["flag_rate"],
                    t2=msm_t2(y, 120, DT), t2_exact=exact_t2(p)))
        print(mid, name, "done", round(time.time()-t0), "s", flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE/"encoder_check.csv", index=False)
med = df.groupby(["lift", "model", "D"])[["corr_x", "bod", "barrier", "d0", "d2", "t2", "flag_rate"]].median().round(3)
med.to_csv(HERE/"encoder_check_medians.csv")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200); print(med.to_string())
