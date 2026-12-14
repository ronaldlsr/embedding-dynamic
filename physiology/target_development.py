"""Gate 1 development of the participation target: reliability under the alternatives the plan
names, and as a function of the aggregation window. Branch B quantities only; no learned quantity
is read, and the script stops once the detector specification is locked.

    python target_development.py

Reliability is always the odd/even-event estimate: events of a night are numbered in time order,
the target is computed from the odd-numbered and from the even-numbered events separately, the two
are correlated over N2 and N3 epochs after subtracting each stage's mean within the night, and the
correlation is Spearman-Brown corrected. Scale: empirical logit.

Writes results/gate1/target_development.csv.
"""
import csv
import os
import sys

import numpy as np

import analysis
import build_table as bt
import common
from detect import FS, stored_dir
from src.data import anphy
from src.physiology import events, spectral
from src.physiology import reliability as rel
from src.physiology.slow_waves import half_waves, meets

WINDOWS = (0, 1, 2, 5)          # epochs either side of the epoch: 30 s, 90 s, 150 s, 330 s
ANCHOR_HALF_SPAN = 0.2          # s, either side of the anchor's negative peak (Riedner et al. 2007)


def reliability(q, epoch, stage, n_valid, half, min_events=1):
    """Odd/even reliability of the windowed mean of q, and how many epochs enter it."""
    n_ep = len(stage)
    nrem = np.isin(stage, (2, 3))
    odd, even, co, ce = rel.event_halves(q, epoch, n_ep, use=nrem[epoch], half_window=half)
    rows = nrem & (co >= 1) & (ce >= 1) & (co + ce >= max(min_events, 2))
    if rows.sum() < 20:
        return np.nan, int(rows.sum()), np.nan
    k = n_valid[rows]
    _, sb = rel.split_half(analysis.logit(odd[rows], k), analysis.logit(even[rows], k), stage[rows])
    covered = (nrem & (co + ce >= max(min_events, 1))).sum() / nrem.sum()
    return float(sb), int(rows.sum()), float(covered)


def anchor_events(p, spec):
    """Events defined on the mean of the frontal electrodes; members are electrodes with a
    qualifying detection whose negative peak lies within ANCHOR_HALF_SPAN of the anchor's."""
    cmap, m, c, stage, meta = bt.load(p, "tp")
    valid, _ = bt.valid_mask(m, stage, bt.RULE)
    names = [anphy.canonical(n) for n in meta["names"]]
    eeg = np.load(os.path.join(stored_dir(p), "eeg100.npy"), mmap_mode="r")
    ref = np.mean([eeg[names.index(n)] for n in ("TP9", "TP10")], axis=0, dtype=np.float64)
    frontal = [names.index(anphy.canonical(e["name"])) for e in cmap if e["region"] == "frontal"]
    roi = np.zeros(eeg.shape[1])
    for r in frontal:
        roi += eeg[r]
    roi = spectral.bandpass(roi / len(frontal) - ref, FS, *spec.band, order=spec.filter_order)
    anchor = half_waves(roi, FS, 0.0, spec)["t_peak"]
    ok = meets(c, spec)
    t, ch = c["t_peak"][ok], c["channel"][ok]
    order = np.argsort(t)
    t, ch = t[order], ch[order]
    member = np.zeros((len(anchor), len(cmap)), bool)
    for i, a in enumerate(anchor):
        lo, hi = np.searchsorted(t, [a - ANCHOR_HALF_SPAN, a + ANCHOR_HALF_SPAN])
        member[i, ch[lo:hi]] = True
    n_ep = meta["n_epochs"]
    epoch = np.clip(np.floor(anchor / common.EPOCH_S).astype(int), 0, n_ep - 1)
    w = np.array([e["weight"] for e in cmap])
    v = valid[epoch]
    q = events.participation(member & v, v, w)
    q[(v @ w) < bt.MIN_VALID_WEIGHT] = np.nan
    return q, epoch, stage, valid.sum(1)


def variants():
    yield "default", {}, 1
    yield "events of at least 3 electrodes", {"min_members": 3}, 1
    yield "thresholds x 0.8", {"spec": bt.SPEC.scaled(0.8)}, 1
    yield "thresholds x 1.2", {"spec": bt.SPEC.scaled(1.2)}, 1
    yield "thresholds x 0.5", {"spec": bt.SPEC.scaled(0.5)}, 1
    yield "per-electrode relative thresholds", {"relative": True}, 1
    yield "at least 3 events", {}, 3
    yield "at least 5 events", {}, 5
    yield "valid weight at least 0.9", {"min_valid_weight": 0.9}, 1
    yield "uniform weights", {"weights": np.ones(81)}, 1


def main():
    if os.path.exists(common.DETECTOR_LOCK):
        sys.exit("refused: the detector specification is locked")
    rows = []
    dev = common.development()
    for name, kw, min_events in variants():
        built = [bt.build(p, **kw) for p in dev]
        for half in WINDOWS:
            res = [reliability(ev["q"], ev["epoch"], tab["stage"], tab["n_valid"], half, min_events)
                   for tab, ev in built]
            rows.append(row(name, half, res, dev))
    anchored = [anchor_events(p, bt.SPEC) for p in dev]
    for half in WINDOWS:
        rows.append(row("anchor: frontal mean", half, [reliability(q, e, s, k, half) for q, e, s, k in anchored],
                        dev))
    with open(os.path.join(common.GATE1, "target_development.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(f"{r['variant']:34s} {r['window_s']:4d} s  median {r['reliability_median']:6.3f}  "
              f"range {r['reliability_min']:6.3f} to {r['reliability_max']:6.3f}  "
              f"NREM epochs covered {r['coverage_median']:.2f}")


def row(name, half, res, dev):
    rel = np.array([r[0] for r in res])
    out = {"variant": name, "window_s": int((2 * half + 1) * common.EPOCH_S),
           "reliability_median": round(float(np.nanmedian(rel)), 4),
           "reliability_min": round(float(np.nanmin(rel)), 4), "reliability_max": round(float(np.nanmax(rel)), 4),
           "coverage_median": round(float(np.nanmedian([r[2] for r in res])), 4)}
    out.update({p: round(float(v), 4) for p, v in zip(dev, rel)})
    return out


if __name__ == "__main__":
    main()
