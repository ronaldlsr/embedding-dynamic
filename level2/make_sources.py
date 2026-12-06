"""Level 2, step 1: token pools from real recordings.

Each source night (Sleep-EDFx telemetry, placebo) is preprocessed exactly as in the
real-data pipeline (real-data/prepare.py: 128 Hz, z-score per channel over the night)
and cut into 5-s tokens. Tokens scored wake form pool W, tokens scored N3 form pool D.
The 2% of tokens with the largest RMS in each pool are dropped (movement artefacts).

    python make_sources.py            # writes $L2_OUT/src/<record>.npz
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "real-data"))
from prepare import load_record  # noqa: E402

OUT = os.environ.get("L2_OUT", "/tmp/l2")
SOURCES = ["ST7011", "ST7022", "ST7041", "ST7052"]
PATCH = 640


def pools(rec):
    edf = glob.glob(f"{OUT}/raw/{rec}*-PSG.edf")[0]
    hyp = glob.glob(f"{OUT}/raw/{rec}*-Hypnogram.edf")[0]
    d = load_record(edf, "edfx_st", hyp)
    n = d["n_tok"]
    out = {}
    for m in ("BAS", "EMG"):
        x = d["sig"][m].astype(np.float32)                       # (C, n*640)
        out[m] = x.reshape(x.shape[0], n, PATCH).transpose(1, 0, 2)  # (n, C, 640)
    rms = np.sqrt((out["BAS"] ** 2).mean((1, 2)))
    res = {"used_BAS": ";".join(d["used"]["BAS"]), "used_EMG": ";".join(d["used"]["EMG"])}
    for name, code in (("W", 0), ("D", 3)):
        idx = np.where(d["stage"] == code)[0]
        idx = idx[rms[idx] <= np.quantile(rms[idx], 0.98)]
        res[f"{name}_BAS"] = out["BAS"][idx].astype(np.float16)
        res[f"{name}_EMG"] = out["EMG"][idx].astype(np.float16)
    return res


if __name__ == "__main__":
    os.makedirs(f"{OUT}/src", exist_ok=True)
    for rec in SOURCES:
        r = pools(rec)
        np.savez(f"{OUT}/src/{rec}.npz", **r)
        print(rec, "wake tokens", len(r["W_BAS"]), "N3 tokens", len(r["D_BAS"]), r["used_BAS"], r["used_EMG"],
              "rms W/D BAS", float(np.sqrt((r["W_BAS"].astype(np.float32) ** 2).mean())),
              float(np.sqrt((r["D_BAS"].astype(np.float32) ** 2).mean())),
              "EMG", float(np.sqrt((r["W_EMG"].astype(np.float32) ** 2).mean())),
              float(np.sqrt((r["D_EMG"].astype(np.float32) ** 2).mean())))
