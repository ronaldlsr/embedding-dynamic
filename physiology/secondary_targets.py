"""Gate 1: reliability and remaining variation of the plan's secondary targets, for comparison with
the participation target. Branch B quantities only; no learned quantity is read.

    python secondary_targets.py

Targets (N2 and N3 epochs of the development participants):
  q_w        mean conditional participation, empirical logit            halves: odd / even events
  density    sum of Q_e over the epoch's events, square root            halves: odd / even events
  count      number of events, square root                              halves: odd / even 5 s bins
  amplitude  mean over events of the median peak-to-peak amplitude      halves: odd / even events
  log_power  log10 mean 0.5-4 Hz power over valid electrodes            halves: odd / even 5 s bins
  ap_power   frontal minus posterior log power                          halves: odd / even 5 s bins
  ap_q       frontal minus posterior participation                      halves: odd / even events

Reliability is the Spearman-Brown corrected correlation of the two halves, once after removing each
stage's mean within the night (the value held against the threshold) and once about the night mean.
R2 is held-out (leave one development participant out) for M0 and for M1 without the target's own
feature. "left" is reliability about the night mean minus R2 of that M1: the share of within-night
variance that is reproducible and not explained by the conventional baseline. The row sets of the
two differ slightly, so "left" is a guide, not an estimate.

Writes results/gate1/secondary_targets.csv.
"""
import csv
import os
import sys

import numpy as np

import analysis
import build_table as bt
import common
from detect import FS, reference_signal, stored_dir
from src.data import anphy
from src.physiology import reliability as rel
from src.physiology import spectral
from src.stats import models
from src.stats.models import Model

BIN_S = 5.0
OWN = {"q_w": (), "density": (), "count": ("n_events", "n_events_s"), "amplitude": ("amplitude", "amplitude_s"),
       "log_power": ("log_power", "log_power_s"), "ap_power": (), "ap_q": ()}
NEED_EVENT = {"q_w": True, "density": False, "count": False, "amplitude": True, "log_power": False,
              "ap_power": False, "ap_q": True}


def bin_power(p, reference="tp"):
    """0.5-4 Hz power per electrode, epoch and 5 s bin: (81, n_epochs, 6). Cached."""
    path = os.path.join(common.branch_b_dir(p, reference), "bin_power.npy")
    if os.path.exists(path):
        return np.load(path)
    cmap, _, _, _, meta = bt.load(p, reference)
    names = [anphy.canonical(n) for n in meta["names"]]
    eeg = np.load(os.path.join(stored_dir(p), "eeg100.npy"), mmap_mode="r")
    ref = reference_signal(eeg, {n: i for i, n in enumerate(names)}, reference)
    n_ep = meta["n_epochs"]
    k = int(common.EPOCH_S / BIN_S)
    out = np.zeros((len(cmap), n_ep, k), np.float32)
    for j, e in enumerate(cmap):
        x = spectral.bandpass(eeg[names.index(anphy.canonical(e["name"]))] - ref, FS, *bt.SPEC.band,
                              order=bt.SPEC.filter_order)
        out[j] = (spectral.epochs(x, FS, BIN_S, n_ep * k) ** 2).mean(-1).reshape(n_ep, k)
    np.save(path, out)
    return out


def log_mean_power(power, valid, rows):
    v = valid[:, rows]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log10(np.where(v, power.T[:, rows], 0.0).sum(1) / v.sum(1))


def window_sum(x, half):
    """Sum over the epochs e - half .. e + half, skipping values that are not finite."""
    return np.convolve(np.nan_to_num(x), np.ones(2 * half + 1), "same")


def wide_halves(p, half=5):
    """Half-measures of each target aggregated over the epochs e - half .. e + half.

    Only N2 and N3 epochs that are eligible contribute to a window.
    """
    tab, ev = bt.build(p)
    n_ep = len(tab["epoch"])
    cmap = common.channel_map()["branch_b"]["electrodes"]
    region = np.array([e["region"] for e in cmap])
    frontal, posterior = region == "frontal", np.isin(region, ("parietal", "occipital"))
    use_epoch = np.isin(tab["stage"], bt.NREM) & (tab["n_events"] >= 0)
    q, ep = ev["q"], ev["epoch"]
    use = use_epoch[ep]
    k = np.maximum(tab["n_valid"], 1)
    out = {}
    a, b, _, _ = rel.event_halves(q, ep, n_ep, use, half)
    out["q_w"] = (analysis.logit(a, k), analysis.logit(b, k))
    a, b, _, _ = rel.event_halves(q, ep, n_ep, use, half, total=True)
    out["density"] = (np.sqrt(2 * a), np.sqrt(2 * b))
    parity = np.floor(ev["time"] / BIN_S).astype(int) % 2
    out["count"] = tuple(np.sqrt(2 * window_sum(np.bincount(ep[use & (parity == i)], minlength=n_ep), half))
                         for i in (0, 1))
    out["amplitude"] = rel.event_halves(ev["amplitude"], ep, n_ep, use, half)[:2]
    out["ap_q"] = rel.event_halves(ev["q_frontal"] - ev["q_posterior"], ep, n_ep, use, half)[:2]
    power = bin_power(p)
    valid = ev["valid"] & use_epoch[:, None]

    def wide(pw, rows):
        v = valid[:, rows]
        total = np.apply_along_axis(window_sum, 0, np.where(v, pw.T[:, rows], 0.0), half).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.log10(total / np.apply_along_axis(window_sum, 0, v.astype(float), half).sum(1))

    odd, even = power[:, :, 0::2].mean(-1), power[:, :, 1::2].mean(-1)
    every = np.ones(len(cmap), bool)
    out["log_power"] = (wide(odd, every), wide(even, every))
    out["ap_power"] = (wide(odd, frontal) - wide(odd, posterior), wide(even, frontal) - wide(even, posterior))
    # the whole measure over the window
    n_all = window_sum(np.bincount(ep[use], minlength=n_ep), half)
    q_sum = window_sum(np.bincount(ep[use], weights=q[use], minlength=n_ep), half)
    whole = power.mean(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        y = {"q_w": analysis.logit(q_sum / n_all, k), "density": np.sqrt(q_sum), "count": np.sqrt(n_all),
             "amplitude": window_sum(np.bincount(ep[use], weights=ev["amplitude"][use], minlength=n_ep), half) / n_all,
             "ap_q": window_sum(np.bincount(ep[use], weights=(ev["q_frontal"] - ev["q_posterior"])[use],
                                            minlength=n_ep), half) / n_all,
             "log_power": wide(whole, every), "ap_power": wide(whole, frontal) - wide(whole, posterior)}
    return ({name: tuple(np.where(use_epoch, v, np.nan) for v in pair) for name, pair in out.items()}, tab,
            {name: np.where(use_epoch & np.isfinite(v), v, np.nan) for name, v in y.items()})


def halves(p):
    """For each target: (whole measure, half a, half b), arrays per epoch; plus the epoch table."""
    tab, ev = bt.build(p)
    n_ep = len(tab["epoch"])
    cmap = common.channel_map()["branch_b"]["electrodes"]
    region = np.array([e["region"] for e in cmap])
    frontal, posterior = region == "frontal", np.isin(region, ("parietal", "occipital"))
    every = np.ones(len(cmap), bool)
    eligible = tab["n_events"] >= 0
    k = tab["n_valid"]
    q, ep = ev["q"], ev["epoch"]
    out = {}
    a, b, _, _ = rel.event_halves(q, ep, n_ep)
    out["q_w"] = (analysis.logit(tab["q_w"], k), analysis.logit(a, k), analysis.logit(b, k))
    a, b, _, _ = rel.event_halves(q, ep, n_ep, total=True)
    density = np.where(tab["n_events"] > 0, tab["n_events"] * np.nan_to_num(tab["q_w"]), 0.0)
    out["density"] = (np.sqrt(density), np.sqrt(2 * a), np.sqrt(2 * b))
    parity = np.floor(ev["time"] / BIN_S).astype(int) % 2
    counts = [np.bincount(ep[parity == i], minlength=n_ep).astype(float) for i in (0, 1)]
    out["count"] = (np.sqrt(np.maximum(tab["n_events"], 0)), np.sqrt(2 * counts[0]), np.sqrt(2 * counts[1]))
    a, b, _, _ = rel.event_halves(ev["amplitude"], ep, n_ep)
    out["amplitude"] = (tab["amplitude"], a, b)
    a, b, _, _ = rel.event_halves(ev["q_frontal"] - ev["q_posterior"], ep, n_ep)
    out["ap_q"] = (tab["ap_q"], a, b)
    power = bin_power(p)
    odd, even = power[:, :, 0::2].mean(-1), power[:, :, 1::2].mean(-1)
    out["log_power"] = (tab["log_power"], log_mean_power(odd, ev["valid"], every),
                        log_mean_power(even, ev["valid"], every))
    out["ap_power"] = (tab["ap_power"],
                       log_mean_power(odd, ev["valid"], frontal) - log_mean_power(odd, ev["valid"], posterior),
                       log_mean_power(even, ev["valid"], frontal) - log_mean_power(even, ev["valid"], posterior))
    for name, (y, a, b) in out.items():
        out[name] = tuple(np.where(eligible, v, np.nan) for v in (y, a, b))
    return out, tab


def main():
    if os.path.exists(common.DETECTOR_LOCK):
        sys.exit("refused: the detector specification is locked")
    dev = common.development()
    built = {p: halves(p) for p in dev}
    wide = {p: wide_halves(p) for p in dev}
    rows = []
    for target in OWN:
        nights, r_stage, r_night, n_rows = [], [], [], []
        for p in dev:
            h, tab = built[p]
            y, a, b = h[target]
            n = analysis.night(p, table={k: v for k, v in tab.items() if k != "participant"}, y=y,
                               need_event=NEED_EVENT[target], unit_weights=target != "q_w")
            nights.append(n)
            use = n["eligible"]
            r_stage.append(rel.split_half(a[use], b[use], n["stage"][use])[1])
            r_night.append(rel.split_half(a[use], b[use])[1])
            n_rows.append(int((use & np.isfinite(a) & np.isfinite(b)).sum()))
        conventional = tuple(c for c in analysis.CONVENTIONAL if c in nights[0]["x"] and c not in OWN[target])
        m0 = analysis.M0
        m1 = Model("M1", columns=analysis.M0_COLUMNS + conventional, spline=analysis.TIME)
        losses = models.evaluate(analysis.assemble(nights), [m0, m1], grid=analysis.GRID)
        r2 = {m: np.array([1 - losses[p][m] / losses[p]["null"] for p in dev]) for m in ("M0", "M1")}
        left = np.array(r_night) - r2["M1"]
        row = {"target": target, "epochs_median": int(np.median([n["eligible"].sum() for n in nights])),
               "epochs_in_reliability_median": int(np.median(n_rows)),
               "reliability_within_stage_median": round(float(np.median(r_stage)), 3),
               "reliability_within_stage_min": round(float(np.min(r_stage)), 3),
               "reliability_within_stage_max": round(float(np.max(r_stage)), 3),
               "reliability_about_night_mean_median": round(float(np.median(r_night)), 3),
               "r2_M0_median": round(float(np.median(r2["M0"])), 3),
               "r2_M1_median": round(float(np.median(r2["M1"])), 3),
               "m1_features": ";".join(conventional),
               "left_after_M1_median": round(float(np.median(left)), 3),
               "left_after_M1_min": round(float(np.min(left)), 3)}
        r_wide = [rel.split_half(*wide[p][0][target], wide[p][1]["stage"])[1] for p in dev]
        r_wide_night = [rel.split_half(*wide[p][0][target])[1] for p in dev]
        wide_nights = [analysis.night(p, table={k: v for k, v in wide[p][1].items() if k != "participant"},
                                      y=wide[p][2][target], need_event=False, unit_weights=True) for p in dev]
        conventional_w = tuple(c for c in analysis.CONVENTIONAL if c in wide_nights[0]["x"] and c not in OWN[target])
        m1w = Model("M1", columns=analysis.M0_COLUMNS + conventional_w, spline=analysis.TIME)
        lw = models.evaluate(analysis.assemble(wide_nights), [m0, m1w], grid=analysis.GRID)
        r2w = {m: np.array([1 - lw[p][m] / lw[p]["null"] for p in dev]) for m in ("M0", "M1")}
        left_w = np.array(r_wide_night) - r2w["M1"]
        row.update({"reliability_330s_median": round(float(np.median(r_wide)), 3),
                    "reliability_330s_min": round(float(np.min(r_wide)), 3),
                    "reliability_330s_max": round(float(np.max(r_wide)), 3),
                    "reliability_330s_about_night_mean_median": round(float(np.median(r_wide_night)), 3),
                    "r2_M0_330s_median": round(float(np.median(r2w["M0"])), 3),
                    "r2_M1_330s_median": round(float(np.median(r2w["M1"])), 3),
                    "left_after_M1_330s_median": round(float(np.median(left_w)), 3),
                    "left_after_M1_330s_min": round(float(np.min(left_w)), 3)})
        row.update({f"rel_{p}": round(float(v), 3) for p, v in zip(dev, r_stage)})
        rows.append(row)
        print(f"{target:10s} epochs {row['epochs_median']:4d}  reliability within stage {row['reliability_within_stage_median']:6.3f} "
              f"({row['reliability_within_stage_min']:6.3f} to {row['reliability_within_stage_max']:6.3f})  "
              f"about night mean {row['reliability_about_night_mean_median']:6.3f}  R2 M0 {row['r2_M0_median']:6.3f}  "
              f"R2 M1 {row['r2_M1_median']:6.3f}  left {row['left_after_M1_median']:6.3f} (min {row['left_after_M1_min']:6.3f})"
              f"  | 330 s window: {row['reliability_330s_median']:6.3f} ({row['reliability_330s_min']:6.3f} to "
              f"{row['reliability_330s_max']:6.3f}) R2 M0 {row['r2_M0_330s_median']:6.3f} R2 M1 "
              f"{row['r2_M1_330s_median']:6.3f} left {row['left_after_M1_330s_median']:6.3f} "
              f"(min {row['left_after_M1_330s_min']:6.3f})")
    with open(os.path.join(common.GATE1, "secondary_targets.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
