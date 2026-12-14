"""Frozen SleepFM embeddings from recordings on the local disk.

Uses real-data/prepare.py and real-data/embed.py unchanged. real-data/run_pipeline.py does the same
work but downloads each record and deletes it afterwards.

    python embed_local.py telemetry [RECORD ...]     # Sleep-EDFx telemetry; all 44 nights if none named
    python embed_local.py anphy VARIANT [ID ...]     # ANPHY development participants; all if none named

Output in $PHYSIO_CACHE (default /home/ronald/research/cache/physiology):
  emb/<record>.npz                   centre, chunk (n_tok x 512, float16), stage per 5 s token, t_start
  log/<record>.json                  channels used, token count, seconds taken
  anphy/<variant>/emb/<id>.npz       the same for ANPHY, one folder per front-end variant
  anphy/<variant>/log/<id>.json
Records with an existing output are skipped.

ANPHY front end. The stored signals share one reference and carry 60 Hz noise (Gate 0 report 3.4,
3.5), so the channels are derived here before real-data/prepare.py::resample is applied unchanged.
The variants exist to show how much the readout depends on those two choices. None is locked; the
choice belongs to the investigator (open questions Q5 and Q23). Only development participants are
accepted while that is open.
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CACHE = os.environ.get("PHYSIO_CACHE", "/home/ronald/research/cache/physiology")
EDFX = os.environ.get("EDFX_ROOT", os.path.join(REPO, "..", "data", "physionet.org", "files", "sleep-edfx", "1.0.0"))
os.environ.setdefault("SLEEPFM_DIR", "/home/ronald/research/sleepfm-clinical/sleepfm")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "real-data"))


def telemetry_records():
    psg = sorted(glob.glob(os.path.join(EDFX, "sleep-telemetry", "ST7*-PSG.edf")))
    return [os.path.basename(p)[:6] for p in psg]


def telemetry_paths(record):
    folder = os.path.join(EDFX, "sleep-telemetry")
    psg = glob.glob(os.path.join(folder, f"{record}*-PSG.edf"))
    hyp = glob.glob(os.path.join(folder, f"{record}*-Hypnogram.edf"))
    if len(psg) != 1 or len(hyp) != 1:
        raise FileNotFoundError(f"{record}: expected one PSG and one hypnogram, found {len(psg)} and {len(hyp)}")
    return psg[0], hyp[0]


def save(folder, record, d, centre, chunk, seconds, extra=None):
    os.makedirs(os.path.join(folder, "emb"), exist_ok=True)
    os.makedirs(os.path.join(folder, "log"), exist_ok=True)
    out = os.path.join(folder, "emb", f"{record}.npz")
    np.savez(out + ".part.npz", centre=centre, chunk=chunk, stage=d["stage"].astype(np.int8), t_start=d["t_start"])
    os.replace(out + ".part.npz", out)
    log = {"record": record, "n_tok": int(d["n_tok"]), "hours": d["n_tok"] * 5 / 3600, "t_start": d["t_start"],
           "seconds": round(seconds, 1), **{f"ch_{m}": ";".join(v) for m, v in d["used"].items()}, **(extra or {})}
    with open(os.path.join(folder, "log", f"{record}.json"), "w") as f:
        json.dump(log, f)
    print(json.dumps(log), flush=True)


def run_telemetry(records):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    from embed import embed_record, load_model
    from prepare import load_record

    model = load_model()
    for record in records or telemetry_records():
        if os.path.exists(os.path.join(CACHE, "emb", f"{record}.npz")):
            continue
        t = time.time()
        psg, hyp = telemetry_paths(record)
        d = load_record(psg, "edfx_st", hyp)
        centre, chunk = embed_record(model, d["sig"], d["n_tok"])
        save(CACHE, record, d, centre, chunk, time.time() - t, {"torch": torch.__version__, "threads": torch.get_num_threads()})


# ---------------------------------------------------------------- ANPHY-Sleep
ANPHY = os.environ.get("ANPHY_ROOT", os.path.join(REPO, "..", "data", "osf.io", "r26fh"))
NATIVE_HZ = 1000.0
# EEG and EOG derivations as (signal, reference). EOG1 resembles F9 and EOG2 resembles F8/F10 in the
# stored data, so EOG1 is taken as the left eye; both go to the right-side reference, as in E1-M2, E2-M2.
EEG = [("F3", "R"), ("F4", "L"), ("C3", "R"), ("C4", "L"), ("O1", "R"), ("O2", "L"), ("EOG1", "R"), ("EOG2", "R")]
REFERENCE = {"tp": {"L": "TP9", "R": "TP10"}, "p": {"L": "P9", "R": "P10"}, "stored": {"L": None, "R": None}}
EKG = [("ECG1", "ECG2")]
EMG = [("ChEMG1", "ChEMG2"), ("LLEG+", "LLEG-"), ("RLEG+", "RLEG-")]
VARIANTS = {  # name: (reference sites, 60 Hz notch)
    "tp_notch": ("tp", True), "tp_raw": ("tp", False),
    "p_notch": ("p", True), "p_raw": ("p", False),
    "stored_raw": ("stored", False),
}


def anphy_channels(variant):
    ref, notch = VARIANTS[variant]
    return {"BAS": [(a, REFERENCE[ref][side]) for a, side in EEG], "RESP": [], "EKG": EKG, "EMG": EMG}, notch


def line_share(y, fs=128):
    """Share of the variance of y within 59-61 Hz."""
    from scipy.signal import welch
    y = y.astype(np.float64)
    f, p = welch(y - y.mean(), fs=fs, nperseg=4 * fs)
    return float(2.0 * p[(f >= 59) & (f <= 61)].mean() / max(y.var(), 1e-12))


def load_anphy(participant, variant):
    """The same dictionary as prepare.load_record, for the scored stretch of one ANPHY night."""
    from scipy.signal import filtfilt, iirnotch
    from prepare import EPOCH_S, FS, TOKEN_S, resample
    from src.data import anphy

    edf, txt = anphy.participant_paths(ANPHY, participant)
    rec = anphy.open_recording(edf)
    labels, _ = anphy.read_staging(txt)
    first, stop = anphy.scored_span(labels)
    t_a = first * EPOCH_S
    t_b = min(stop * EPOCH_S, np.floor(rec.duration))
    n_tok = int((t_b - t_a) // TOKEN_S)
    channels, notch = anphy_channels(variant)
    b, a = iirnotch(60.0, 30.0, fs=NATIVE_HZ)
    sig, used, line = {}, {}, {}
    for m, pairs in channels.items():
        rows = []
        for plus, minus in pairs:
            if rec.rate(plus) != NATIVE_HZ:
                raise ValueError(f"{participant}: {plus} is sampled at {rec.rate(plus)} Hz")
            x = rec.derive(plus, minus, t_a, t_b)
            if notch:
                x = filtfilt(b, a, x)
            y = resample(x, NATIVE_HZ)[: n_tok * TOKEN_S * FS]
            line[f"{plus}-{minus}" if minus else plus] = round(line_share(y), 4)
            rows.append(y)
        sig[m] = np.stack(rows) if rows else None
        used[m] = [f"{p}-{q}" if q else p for p, q in pairs]
    stage = np.repeat(anphy.stage_codes(labels)[first:stop], int(EPOCH_S // TOKEN_S))[:n_tok]
    return {"sig": sig, "stage": stage, "used": used, "t_start": float(t_a), "n_tok": n_tok, "line_share": line}


def run_anphy(variant, participants):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", "8")))
    from embed import embed_record, load_model

    with open(os.path.join(HERE, "results", "gate0", "split.json")) as f:
        development = json.load(f)["development"]
    refused = [p for p in participants if p not in development]
    if refused:
        sys.exit(f"not development participants: {refused}")
    folder = os.path.join(CACHE, "anphy", variant)
    model = load_model()
    for p in participants or development:
        if os.path.exists(os.path.join(folder, "emb", f"{p}.npz")):
            continue
        t = time.time()
        d = load_anphy(p, variant)
        t_load = time.time() - t
        centre, chunk = embed_record(model, d["sig"], d["n_tok"])
        save(folder, p, d, centre, chunk, time.time() - t,
             {"variant": variant, "seconds_load": round(t_load, 1), "line_share_at_128hz": d["line_share"],
              "torch": torch.__version__, "threads": torch.get_num_threads()})


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "telemetry":
        run_telemetry(sys.argv[2:])
    elif len(sys.argv) >= 3 and sys.argv[1] == "anphy" and sys.argv[2] in VARIANTS:
        run_anphy(sys.argv[2], sys.argv[3:])
    else:
        sys.exit(__doc__)
