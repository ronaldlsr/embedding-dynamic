"""Level 2, step 2: synthetic recordings with a known hidden state, encoded by frozen SleepFM-Clinical.

Chain: hidden state x(t) from a known SDE (the Level 1 systems, one value per 5-s token,
0.02 time units per token, so one relaxation time of the unit-rate systems is 250 s)
-> mixing weight w = 1/(1 + exp(-1.5 x))
-> each 5-s token of every channel is cos(pi w/2) * (a real wake token) + sin(pi w/2) * (a real N3 token),
   both drawn at random from one source night's pools (pool RMS set to 1 per channel)
-> z-score per channel over the record -> SleepFM-Clinical base model, 5-min sliding window, centre token.

Random token draws carry no temporal order, so every temporal dependence in the signal comes from x.
Channels: EEG Fpz-Cz, EOG, EEG Pz-Oz (BAS) and submental EMG; RESP and EKG are absent (zero embedding),
as in the Sleep-EDFx telemetry nights. BAS and EMG are encoded separately by the model.

    python make_corpus.py list                   # write manifest.csv
    python make_corpus.py run [worker] [n_workers] [max_records]
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "real-data"))
sys.path.insert(0, os.path.join(HERE, "..", "diffusion-suite"))
sys.path.insert(0, os.path.join(HERE, "..", "simulations", "diffusion-suite"))   # layout of the GitHub repository
import run_suite as rs  # noqa: E402  (Level 1 simulator; DT = 0.02, 20 Euler substeps per saved step)

OUT = os.environ.get("L2_OUT", "/tmp/l2")
SOURCES = ["ST7011", "ST7022", "ST7041", "ST7052"]
N_TOK = 6000          # 8.33 h; 120 time units at 0.02 per token
K_MIX = 1.5
PATCH = 640

S1 = rs.SYSTEMS["S1_double_well"]
S2 = rs.SYSTEMS["S2_multiplicative"]
S3 = rs.SYSTEMS["S3_jump_diffusion"]
OU = dict(a=-1., b=0., d0=.5, d1=0., d2=0., lam=0., s=0.)
_g = np.linspace(-4, 4, 4001)
S1_VAR = float(np.trapezoid(_g ** 2 * rs.stationary_pdf(S1, _g), _g))


def with_(p, **kw):
    q = dict(p)
    q.update(kw)
    return q


# group: (parameters, records, first seed, kind, level name, level value)
GROUPS = {
    "S1":    (S1, 12, 7000, "sde", "D", 0.125),
    "N0":    (OU, 12, 7100, "sde", "D", 0.5),
    "S2":    (S2, 12, 7200, "sde", "d2", 0.1),
    "S3":    (S3, 12, 7300, "sde", "lam", 0.05),
    "N0m":   (with_(OU, d0=S1_VAR), 8, 7400, "sde", "D", S1_VAR),      # OU matched to the S1 variance (reference)
    "IID":   (S1, 8, 7500, "iid", "", np.nan),                          # S1 values in random order: no dependence
    "CONST": (S1, 4, 7600, "const", "", np.nan),                        # x = 0 throughout: no state
    "S1lo":  (with_(S1, d0=0.0833), 8, 7700, "sde", "D", 0.0833),
    "S1hi":  (with_(S1, d0=0.25), 8, 7800, "sde", "D", 0.25),
    "S2lo":  (with_(S2, d2=0.0), 8, 7900, "sde", "d2", 0.0),
    "S2hi":  (with_(S2, d2=0.2), 8, 8000, "sde", "d2", 0.2),
    "S3lo":  (with_(S3, lam=0.025), 8, 8100, "sde", "lam", 0.025),
    "S3hi":  (with_(S3, lam=0.1), 8, 8200, "sde", "lam", 0.1),
    "S1fast": (S1, 8, 8300, "fast", "D", 0.125),                        # 0.1 time units per token (1 unit = 50 s; slowest timescale 880 s)
}
ORDER = ["S1", "N0", "S2", "S3", "N0m", "IID", "CONST", "S1lo", "S1hi", "S1fast", "S2lo", "S2hi", "S3lo", "S3hi"]


def manifest():
    rows = []
    for g in ORDER:
        p, n, seed0, kind, lev, val = GROUPS[g]
        for i in range(n):
            rows.append(dict(record=f"{g}_{i:02d}", group=g, kind=kind, seed=seed0 + i, source=SOURCES[i % 4],
                             level_name=lev, level=val, dt=0.1 if kind == "fast" else 0.02, **p))
    # run order: first record of every group, then the second, ... so that early stops stay balanced
    rows.sort(key=lambda r: (int(r["record"].split("_")[1]) >= 4, ORDER.index(r["group"]) >= 7,
                             int(r["record"].split("_")[1]), ORDER.index(r["group"])))
    with open(os.path.join(HERE, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "records")


def latent(row):
    """Hidden state per token and the number of true jumps inside each token interval."""
    p = {k: float(row[k]) for k in ("a", "b", "d0", "d1", "d2", "lam", "s")}
    seed, kind = int(row["seed"]), row["kind"]
    if kind == "const":
        return np.zeros(N_TOK), np.zeros(N_TOK - 1, np.int32)
    step = 5 if kind == "fast" else 1
    x, j = rs.simulate(p, [seed], (N_TOK - 1) * step)
    x, j = x[0], j[0]
    if step > 1:
        x, j = x[::step], j.reshape(-1, step).sum(1)
    if kind == "iid":
        x = np.random.Generator(np.random.PCG64(seed + 50000)).permutation(x)
    return x, j.astype(np.int32)


def synth(x, src, seed):
    """Mix real wake and N3 tokens with weights set by x; returns {modality: (C, n*640) float16}."""
    rng = np.random.Generator(np.random.PCG64(seed + 90000))
    w = 1 / (1 + np.exp(-K_MIX * x))
    cw, cd = np.cos(np.pi * w / 2), np.sin(np.pi * w / 2)
    iw = rng.integers(0, len(src["W_BAS"]), len(x))
    idp = rng.integers(0, len(src["D_BAS"]), len(x))
    sig = {"RESP": None, "EKG": None}
    for m in ("BAS", "EMG"):
        W, D = src[f"W_{m}"].astype(np.float32), src[f"D_{m}"].astype(np.float32)
        W = W / np.sqrt((W ** 2).mean((0, 2), keepdims=True))
        D = D / np.sqrt((D ** 2).mean((0, 2), keepdims=True))
        y = cw[:, None, None] * W[iw] + cd[:, None, None] * D[idp]          # (n, C, 640)
        y = y.transpose(1, 0, 2).reshape(y.shape[1], -1)
        y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
        sig[m] = y.astype(np.float16)
    return sig


def run(worker=0, n_workers=1, limit=None):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    from embed import load_model, embed_record
    os.makedirs(f"{OUT}/emb", exist_ok=True)
    os.makedirs(f"{OUT}/log", exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(HERE, "manifest.csv"))))
    if limit:
        rows = rows[:limit]
    rows = rows[worker::n_workers]
    model = load_model()
    src = {}
    for r in rows:
        out = f"{OUT}/emb/{r['record']}.npz"
        if os.path.exists(out):
            continue
        t = time.time()
        if r["source"] not in src:
            src[r["source"]] = dict(np.load(f"{OUT}/src/{r['source']}.npz"))
        x, j = latent(r)
        sig = synth(x, src[r["source"]], int(r["seed"]))
        centre, _ = embed_record(model, sig, N_TOK)
        np.savez(out + ".part.npz", centre=centre, x=x.astype(np.float32), jumps=j)
        os.replace(out + ".part.npz", out)
        log = {"record": r["record"], "seconds": round(time.time() - t, 1), "x_sd": float(x.std())}
        json.dump(log, open(f"{OUT}/log/{r['record']}.json", "w"))
        print(json.dumps(log), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "list":
        manifest()
    else:
        a = sys.argv[2:]
        run(int(a[0]) if a else 0, int(a[1]) if len(a) > 1 else 1, int(a[2]) if len(a) > 2 else None)
