"""Rehearsal of the epoch table, the model ladder and both nulls on the 44 Sleep-EDFx telemetry nights.

    python rehearse_edfx.py [DRAWS]

This is a test of the machinery, not an analysis. Telemetry was used while the rulers were built,
it has two midline derivations and no spatial target, and the outcome here is global slow-wave
power, which is not a candidate target of the study. Nothing it prints is a finding.

Outcome: log10 0.5-4 Hz power of Fpz-Cz per 30 s epoch, N2 and N3.
M0: stage, stage fractions and elapsed time as in the plan; fast (20-30 Hz) power of the epoch and
    of its support as the quality covariates.
M1: M0 + event count (epoch and support), amplitude over the support, Fpz-Cz minus Pz-Oz power
    contrast (epoch and support). Events from the detector of build_table.SPEC on Fpz-Cz.
M2, M3, M0psi, M3psi: as in the plan, night-centred CAP ruler.
Subjects are held out whole (two nights each).

Writes results/gate1/rehearsal_edfx_participants.csv, rehearsal_edfx_comparisons.csv and
rehearsal_edfx_nulls.csv.
"""
import csv
import glob
import os
import sys

import numpy as np

import analysis
import build_table as bt
import common
from src.learned.epochs import epoch_means
from src.learned.ruler import load_ruler
from src.physiology import artifacts, spectral
from src.physiology.slow_waves import half_waves
from src.stats import inference, models
from src.stats.models import Model

EDFX = os.environ.get("EDFX_ROOT", os.path.join(common.REPO, "..", "data", "physionet.org", "files",
                                                 "sleep-edfx", "1.0.0", "sleep-telemetry"))
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
QUALITY = ("fast", "fast_s")
CONVENTIONAL = ("n_events", "n_events_s", "amplitude_s", "ap_power", "ap_power_s")
BASE = ("stage_n3", "frac_w", "frac_n1", "frac_n3", "frac_r") + QUALITY
M0 = Model("M0", columns=BASE, spline=analysis.TIME)
M1 = Model("M1", columns=BASE + CONVENTIONAL, spline=analysis.TIME)
M0PSI = Model("M0psi", columns=BASE + ("psi",), spline=analysis.TIME)
M2 = Model("M2", columns=BASE + CONVENTIONAL + ("psi",), spline=analysis.TIME)
M3 = Model("M3", columns=BASE + CONVENTIONAL, ridge=("scores",), spline=analysis.TIME)
M3PSI = Model("M3psi", columns=BASE + CONVENTIONAL + ("psi",), ridge=("scores",), spline=analysis.TIME)
COMPARISONS = (("M0", "M1"), ("M0", "M0psi"), ("M1", "M2"), ("M1", "M3"), ("M2", "M3psi"))


def night(record, ruler):
    import mne

    d = np.load(os.path.join(common.CACHE, "emb", f"{record}.npz"))
    n_ep = len(d["stage"]) // 6
    stage = d["stage"][: n_ep * 6].reshape(n_ep, 6)[:, 0].astype(int)
    psg = glob.glob(os.path.join(EDFX, f"{record}*-PSG.edf"))[0]
    raw = mne.io.read_raw_edf(psg, include=list(CHANNELS), preload=True, verbose="ERROR")
    fs = float(raw.info["sfreq"])
    x = raw.get_data(picks=list(CHANNELS))[:, : int(n_ep * common.EPOCH_S * fs)] * 1e6
    slow, fast, broad = spectral.band_power(x, fs, [(0.5, 4.0), (20.0, 30.0), (0.5, 30.0)], common.EPOCH_S, n_ep)
    band = spectral.bandpass(x, fs, *bt.SPEC.band, order=bt.SPEC.filter_order)
    peak = np.abs(spectral.epochs(band, fs, common.EPOCH_S, n_ep)).max(-1)
    step = np.abs(np.diff(spectral.epochs(x, fs, common.EPOCH_S, n_ep), axis=-1)).max(-1)
    nrem = np.isin(stage, (2, 3))
    valid = ~artifacts.flags(peak, step, broad, fast, nrem, bt.RULE).any(0)
    w = half_waves(band[0], fs, 0.0, bt.SPEC)
    ep = np.floor(w["t_peak"] / common.EPOCH_S).astype(int)
    ok = (ep < n_ep) & valid[np.minimum(ep, n_ep - 1)]
    count = np.where(valid, np.bincount(ep[ok], minlength=n_ep), np.nan).astype(float)
    total = np.bincount(ep[ok], weights=w["p2p"][ok], minlength=n_ep)
    with np.errstate(invalid="ignore", divide="ignore"):
        amplitude = np.where(count > 0, total / count, np.nan)
        log_slow = np.where(valid, np.log10(slow), np.nan)
        log_fast = np.where(valid, np.log10(fast[0]), np.nan)
    ap = log_slow[0] - log_slow[1]
    psi, scores = ruler.apply(d["centre"], "psi")
    psi_e, _, _, _ = epoch_means(psi, 0.0, n_ep)
    scores_e, _, _, _ = epoch_means(scores, 0.0, n_ep)
    x = {"stage_n3": (stage == 3).astype(float), "elapsed_h": None, "fast": log_fast,
         "fast_s": analysis.window_mean(log_fast), "n_events": count, "n_events_s": analysis.window_mean(count),
         "amplitude_s": analysis.window_mean(amplitude), "ap_power": ap, "ap_power_s": analysis.window_mean(ap),
         "psi": psi_e, "scores": scores_e}
    for code, name in analysis.STAGE_FRACTIONS:
        x[name] = analysis.window_mean((stage == code).astype(float))
    sleep = np.flatnonzero(np.isin(stage, (1, 2, 3, 4)))
    onset = int(sleep[0]) if sleep.size else 0
    x["elapsed_h"] = (np.arange(n_ep) - onset) * common.EPOCH_S / 3600.0
    y = log_slow[0]
    eligible = nrem & valid & np.isfinite(y)
    for k, v in x.items():
        if k not in analysis.LEARNED_COLUMNS:
            eligible &= np.isfinite(v)
    return {"participant": record, "y": y, "w": np.ones(n_ep), "x": x, "eligible": eligible, "stage": stage,
            "onset": onset, "events": int(ok.sum())}


def main(draws):
    rng = np.random.default_rng(20261214)
    ruler = load_ruler(os.path.join(common.HERE, "rulers", "cap_nightcentred.json"), common.REPO)
    records = sorted(os.path.basename(f)[:6] for f in glob.glob(os.path.join(common.CACHE, "emb", "ST7*.npz")))
    nights = [night(r, ruler) for r in records]
    group = {r: r[3:5] for r in records}
    data = analysis.assemble(nights, group)
    print(len(records), "nights,", len(set(group.values())), "subjects,", len(data.y), "eligible epochs; events per night",
          int(np.median([n["events"] for n in nights])), flush=True)
    ladder = [M0, M1, M0PSI, M2, M3, M3PSI]
    losses = models.evaluate(data, ladder, grid=analysis.GRID)
    subjects = sorted(losses)
    with open(os.path.join(common.GATE1, "rehearsal_edfx_participants.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["subject", "epochs", "null"] + [m.name for m in ladder]
                    + [f"dr2_{a}_{b}" for a, b in COMPARISONS])
        for s in subjects:
            wr.writerow([s, losses[s]["n"], round(losses[s]["null"], 6)] + [round(losses[s][m.name], 6) for m in ladder]
                        + [round((losses[s][a] - losses[s][b]) / losses[s]["null"], 6) for a, b in COMPARISONS])
    rows = []
    for a, b in COMPARISONS:
        _, d = models.delta_r2(losses, a, b)
        rows.append({"comparison": f"{a} -> {b}", **{k: (round(v, 5) if isinstance(v, float) else v)
                                                    for k, v in inference.summarise(d, rng=rng).items()}})
        print(rows[-1], flush=True)
    null_rows = []
    for kind in ("shift", "swap"):
        res = analysis.null_draws(nights, group, [M2, M3], M1, kind, draws, rng)
        for name, v in res.items():
            obs = models.delta_r2(losses, "M1", name)[1].mean()
            rows.append({"comparison": f"null {kind}: M1 -> {name}", "n": draws, "mean": round(float(v.mean()), 5),
                         "median": round(float(np.median(v)), 5), "ci_low": round(float(np.quantile(v, 0.025)), 5),
                         "ci_high": round(float(np.quantile(v, 0.975)), 5),
                         "p_sign_flip": "", "n_positive": int((v >= obs).sum())})
            print(rows[-1], "observed", round(float(obs), 5), flush=True)
            null_rows += [(kind, name, i, round(float(x), 6)) for i, x in enumerate(v)]
    with open(os.path.join(common.GATE1, "rehearsal_edfx_comparisons.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(common.GATE1, "rehearsal_edfx_nulls.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["null", "model", "draw", "mean_delta_r2"])
        wr.writerows(null_rows)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
