"""Branch B: slow-wave measurement from the high-density electrodes. No learned quantity is read here.

    python detect.py prepare [ID ...]      # 1000 Hz EDF -> 100 Hz cache, one channel at a time
    python detect.py run [ID ...]          # re-reference, artifact measures, candidate half-waves

Development participants only, unless the evaluation has been released (common.participants).

prepare writes, under $PHYSIO_CACHE/branch_b/stored/<id>/:
  eeg100.npy     (83, n) float32, stored reference, zero-phase low-pass at 30 Hz, 100 Hz;
                 rows in the order of the positions file
  periph.npz     eog (EOG1 - EOG2 at 100 Hz), chin_fast (65-115 Hz power of ChEMG1 - ChEMG2 per epoch)
  meta.json
run writes, under $PHYSIO_CACHE/branch_b/<reference>/<id>/:
  measures.npz   per eligible electrode and 30 s epoch: slow, fast and broad power, peak, step
  candidates.npz every negative half-wave of 0.25-1.0 s below -30 uV with more than 50 uV peak to
                 peak; the detector specification is applied to these later (build_table.py)
"""
import json
import os
import sys
import time

import numpy as np

import common
from src.data import anphy
from src.physiology import reference, spectral
from src.physiology.slow_waves import DetectorSpec, half_waves

NATIVE_HZ = 1000.0
FS = 100.0
LOWPASS = 30.0
BANDS = {"slow": (0.5, 4.0), "fast": (20.0, 30.0), "broad": (0.5, 30.0)}
CANDIDATE = DetectorSpec(min_duration=0.25, max_duration=1.0, neg_peak=-30.0, p2p=50.0)
CHIN_BAND = (65.0, 115.0)


def stored_dir(p):
    return os.path.join(common.CACHE, "branch_b", "stored", p)


def prepare(p):
    out = stored_dir(p)
    if os.path.exists(os.path.join(out, "meta.json")):
        return
    os.makedirs(out, exist_ok=True)
    t = time.time()
    edf, _ = anphy.participant_paths(common.ANPHY, p)
    rec = anphy.open_recording(edf)
    if len(rec.segments) != 1:
        sys.exit(f"{p}: {len(rec.segments)} contiguous segments; gaps are not handled yet")
    names, _ = anphy.read_positions(os.path.join(common.ANPHY, "Co-registered average positions.pos"))
    seconds = int(np.floor(rec.duration))
    n = int(seconds * FS)
    eeg = np.lib.format.open_memmap(os.path.join(out, "eeg100.part.npy"), mode="w+", dtype=np.float32,
                                    shape=(len(names), n))
    for i, name in enumerate(names):
        if rec.rate(name) != NATIVE_HZ:
            sys.exit(f"{p}: {name} is sampled at {rec.rate(name)} Hz")
        y, _ = spectral.lowpass_decimate(rec.signal(name, 0.0, float(seconds)), NATIVE_HZ, LOWPASS, 10)
        eeg[i] = y[:n]
    eeg.flush()
    del eeg
    eog, _ = spectral.lowpass_decimate(rec.derive("EOG1", "EOG2", 0.0, float(seconds)), NATIVE_HZ, LOWPASS, 10)
    chin = rec.derive("ChEMG1", "ChEMG2", 0.0, float(seconds))
    chin = spectral.bandpass(chin, NATIVE_HZ, *CHIN_BAND, order=4)
    chin_fast = (spectral.epochs(chin, NATIVE_HZ, common.EPOCH_S) ** 2).mean(-1)
    np.savez(os.path.join(out, "periph.npz"), eog=eog[:n].astype(np.float32), chin_fast=chin_fast)
    os.replace(os.path.join(out, "eeg100.part.npy"), os.path.join(out, "eeg100.npy"))
    meta = {"participant": p, "names": names, "fs": FS, "lowpass_hz": LOWPASS, "seconds": seconds,
            "n_epochs": int(seconds // common.EPOCH_S), "took_s": round(time.time() - t, 1)}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    print(json.dumps({k: v for k, v in meta.items() if k != "names"}), flush=True)


def reference_signal(eeg, row, ref):
    """The signal subtracted from every electrode: mean of TP9 and TP10 ("tp") or of the eligible electrodes."""
    cmap = common.channel_map()["branch_b"]
    if ref == "tp":
        return np.mean([eeg[row[anphy.canonical(n)]] for n in cmap["reference"]], axis=0, dtype=np.float64)
    if ref == "average":
        rows = [row[anphy.canonical(e["name"])] for e in cmap["electrodes"]]
        out = np.zeros(eeg.shape[1])
        for r in rows:
            out += eeg[r]
        return out / len(rows)
    sys.exit(f"unknown reference {ref!r}")


def run(p, ref="tp"):
    out = common.branch_b_dir(p, ref)
    if os.path.exists(os.path.join(out, "candidates.npz")):
        return
    os.makedirs(out, exist_ok=True)
    t = time.time()
    cmap = common.channel_map()["branch_b"]
    with open(os.path.join(stored_dir(p), "meta.json")) as f:
        meta = json.load(f)
    row = {anphy.canonical(n): i for i, n in enumerate(meta["names"])}
    eligible = [e["name"] for e in cmap["electrodes"]]
    rows = [row[anphy.canonical(n)] for n in eligible]
    eeg = np.load(os.path.join(stored_dir(p), "eeg100.npy"), mmap_mode="r")
    ref_signal = reference_signal(eeg, row, ref)
    n_ep = meta["n_epochs"]
    measures = {k: np.zeros((len(rows), n_ep), np.float32) for k in list(BANDS) + ["peak", "step"]}
    cand = {k: [] for k in ("channel", "t_peak", "t_down", "t_up", "neg", "p2p")}
    for j, r in enumerate(rows):
        x = eeg[r].astype(np.float64) - ref_signal
        power = spectral.band_power(x, FS, list(BANDS.values()), common.EPOCH_S, n_ep)
        for k, v in zip(BANDS, power):
            measures[k][j] = v
        slow = spectral.bandpass(x, FS, *CANDIDATE.band, order=CANDIDATE.filter_order)
        measures["peak"][j] = np.abs(spectral.epochs(slow, FS, common.EPOCH_S, n_ep)).max(-1)
        measures["step"][j] = np.abs(np.diff(spectral.epochs(x, FS, common.EPOCH_S, n_ep), axis=-1)).max(-1)
        w = half_waves(slow, FS, 0.0, CANDIDATE)
        cand["channel"].append(np.full(len(w["t_peak"]), j, np.int16))
        for k in ("t_peak", "t_down", "t_up", "neg", "p2p"):
            cand[k].append(w[k])
    np.savez(os.path.join(out, "measures.npz"), names=np.array(eligible), **measures)
    np.savez(os.path.join(out, "candidates.part.npz"), names=np.array(eligible),
             **{k: np.concatenate(v) for k, v in cand.items()})
    os.replace(os.path.join(out, "candidates.part.npz"), os.path.join(out, "candidates.npz"))
    print(json.dumps({"participant": p, "reference": ref, "electrodes": len(rows), "epochs": n_ep,
                      "candidates": int(sum(len(v) for v in cand["channel"])),
                      "took_s": round(time.time() - t, 1)}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "prepare":
        for p in common.participants(sys.argv[2:]):
            prepare(p)
    elif len(sys.argv) >= 2 and sys.argv[1] == "run":
        ref = os.environ.get("BRANCH_B_REFERENCE", "tp")
        for p in common.participants(sys.argv[2:]):
            run(p, ref)
    else:
        sys.exit(__doc__)
