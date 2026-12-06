"""Steps 2 and 3 of Part 4: encoder variants on the S1 lifts (PNL: tanh lift; PNUI2: tanh lift + strong fast nuisance).
Same three true noise levels as encoder_check.py (D = 0.0833, 0.125, 0.25; barrier/D = 3, 2, 1), 16 seeds, 5 initialisations each.
  AE-w1, AE-w3, AE-w6 : MLP autoencoder with a 1-D bottleneck; input = 1, 3 or 6 consecutive frames (one frame = 0.02 time units)
  SLOW-w1             : the same MLP plus a slowness penalty, beta * mean((z[t+1]-z[t])^2) / var(z)
  LIN-w1              : linear autoencoder (one linear layer each way)
  PC1                 : pooled PC1 for comparison
Every model is trained once on pooled frames (all levels and seeds, every 20th window, 8 epochs), then frozen.
Output sign and scale are fixed from the latent, as in encoder_check.py. A window output is aligned with the latent at the window's last frame.
For step 4, an OU null reference (drift -x, constant D equal to the latent variance of each level, so the variance matches) is pushed through
the same lift, window and frozen encoder, with the same sign and scale. Rows with kind = "ref" are these references.
Writes encoder_check2.csv and encoder_check2_medians.csv.
Run: python encoder_check2.py [threads] [lifts]   e.g. "python encoder_check2.py 1 PNUI2" writes encoder_check2_PNUI2.csv,
and an optional third argument picks variants ("python encoder_check2.py 1 PNUI2 AE-w6" writes encoder_check2_PNUI2_AE-w6.csv);
parts can run as separate processes, then: python encoder_check2.py merge (concatenates encoder_check2_PN*.csv)
"""
import numpy as np, pandas as pd, torch, time, sys
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter
from run_maps import *
if sys.argv[1:2] == ["merge"]:
    import glob
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("encoder_check2_PN*.csv"))], ignore_index=True)
    df.to_csv("encoder_check2.csv", index=False)
    med = df[df.kind == "target"].groupby(["lift", "model", "D"])[["corr_x", "bod", "barrier", "d0", "d2", "t2", "flag_rate"]].median().round(3)
    med.to_csv("encoder_check2_medians.csv"); pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
    print(med.to_string()); sys.exit()
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
LIFTS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["PNL", "PNUI2"]
VSEL = sys.argv[3].split(",") if len(sys.argv) > 3 else None          # optional subset, e.g. "AE-w6" or "SLOW-w1,LIN-w1"
OUT = "encoder_check2.csv" if len(LIFTS) == 2 else f"encoder_check2_{LIFTS[0]}" + (f"_{sys.argv[3].replace(',', '_')}" if VSEL else "") + ".csv"
DS = [0.0833, 0.125, 0.25]; seeds = SEEDS[:16]; HERE = Path(__file__).resolve().parent; BETA = 1.0
lat = dict(np.load("/tmp/enc_latent.npz")) if Path("/tmp/enc_latent.npz").exists() else None
if lat is None:
    lat = {}
    for D in DS:
        p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D
        lat[str(D)] = simulate_with_means(p, seeds, N)[0][:, 1:]
    np.savez("/tmp/enc_latent.npz", **lat)
grid = np.linspace(-4, 4, 4001)
def s1(D): p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D; return p
VAR = {D: float(np.trapezoid(grid**2*rs.stationary_pdf(s1(D), grid), grid)) for D in DS}

def ou(D, seed, n=N):
    rng = np.random.Generator(np.random.PCG64(seed+30000)); r_ = np.exp(-DT); S = np.sqrt(D)
    x0 = rng.normal(0, S); return lfilter([1.], [1., -r_], rng.normal(0, S*np.sqrt(1-r_*r_), n), zi=[r_*x0])[0]
REF = {(D, si): ou(VAR[D], s) for D in DS for si, s in enumerate(seeds)}

def window(Z, w):
    if w == 1: return Z.astype(np.float32)
    V = sliding_window_view(Z, w, axis=0)                     # (n-w+1, d, w)
    return np.ascontiguousarray(V.transpose(0, 2, 1).reshape(len(V), -1), dtype=np.float32)
def frames(mid, x, seed, w): return window(lift(x, LIFT[mid], seed), w)

def train(X0, X1, init_seed, kind, epochs=8):
    torch.manual_seed(init_seed); d = X0.shape[1]
    if kind == "LIN": enc, dec = torch.nn.Linear(d, 1), torch.nn.Linear(1, d)
    else:
        enc = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
        dec = torch.nn.Sequential(torch.nn.Linear(1, 64), torch.nn.Tanh(), torch.nn.Linear(64, d))
    opt = torch.optim.Adam(list(enc.parameters())+list(dec.parameters()), 2e-3)
    A, B = torch.from_numpy(X0), torch.from_numpy(X1); n = len(A)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 1024):
            idx = perm[i:i+1024]; a = A[idx]; za = enc(a); loss = ((dec(za)-a)**2).mean()
            if kind == "SLOW":
                zb = enc(B[idx]); loss = loss + BETA*((zb-za)**2).mean()/(za.var()+1e-6)
            opt.zero_grad(); loss.backward(); opt.step()
    return enc

VARIANTS = [("PC1", 1), ("AE", 1), ("AE", 3), ("AE", 6), ("SLOW", 1), ("LIN", 1)]
rows = []
for mid in LIFTS:
    for kind, w in VARIANTS:
        if VSEL and f"{kind}-w{w}" not in VSEL: continue
        t0 = time.time(); X0, X1 = [], []
        for D in DS:
            for si in range(len(seeds)):
                F = frames(mid, lat[str(D)][si], seeds[si], w); X0.append(F[:-1:20].copy()); X1.append(F[1::20].copy()); del F   # copies, so the full window array is freed
        X0 = np.concatenate(X0); X1 = np.concatenate(X1); mu = X0.mean(0); sdv = X0.std(0)+1e-6
        X0 = ((X0-mu)/sdv).astype(np.float32); X1 = ((X1-mu)/sdv).astype(np.float32)
        if kind == "PC1": pc1 = np.linalg.eigh(np.cov(X0.T))[1][:, -1]; encs = {"PC1": None}
        else: encs = {f"{kind}-w{w}/{k}": train(X0, X1, 100+k, kind) for k in range(5)}
        del X0, X1
        for name, enc in encs.items():
            def run(x, seed):
                Zn = (frames(mid, x, seed, w)-mu)/sdv
                if enc is None: return Zn@pc1
                with torch.no_grad(): return enc(torch.from_numpy(Zn.astype(np.float32))).numpy()[:, 0]
            ys = {(D, si): run(lat[str(D)][si], seeds[si]) for D in DS for si in range(len(seeds))}
            xa = {(D, si): lat[str(D)][si][w-1:] for D in DS for si in range(len(seeds))}
            ally = np.concatenate(list(ys.values())); allx = np.concatenate(list(xa.values()))
            sign = np.sign(np.corrcoef(ally, allx)[0, 1]) or 1.; a, b, xsd = ally.mean(), ally.std(), allx.std()
            T = lambda y: sign*(y-a)/b*xsd
            for D in DS:
                for si, seed in enumerate(seeds):
                    for kindrow, y, x, p in [("target", T(ys[(D, si)]), xa[(D, si)], s1(D)),
                                             ("ref", T(run(REF[(D, si)], seed)), REF[(D, si)][w-1:], dict(a=-1., b=0., d0=VAR[D], d1=0., d2=0., lam=0., s=0.))]:
                        try: bb, r = analyse_obs(y, 1, p, np.linspace(-2, 2, NB+1), None)
                        except Exception: continue
                        rows.append(dict(kind=kindrow, lift=mid, model=name.split("/")[0], init=name.split("/")[-1], window=w, D=D, seed=seed,
                            corr_x=abs(np.corrcoef(y, x)[0, 1]), barrier=r["barrier"], d0=r["d0"], d2=r["d2"], bod=r["barrier_over_d0"],
                            flag_rate=r["flag_rate"], t2=msm_t2(y, 120, DT), d_true=p["d0"],
                            t2_exact=exact_t2(p) if kindrow == "target" else 1.0))
        print(mid, kind, w, "done", round(time.time()-t0), "s", flush=True)
        pd.DataFrame(rows).to_csv(HERE/OUT, index=False)
df = pd.DataFrame(rows); df.to_csv(HERE/OUT, index=False)
if len(LIFTS) < 2: sys.exit()
med = df[df.kind == "target"].groupby(["lift", "model", "D"])[["corr_x", "bod", "barrier", "d0", "d2", "t2", "flag_rate"]].median().round(3)
med.to_csv(HERE/"encoder_check2_medians.csv")
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300); print(med.to_string())
