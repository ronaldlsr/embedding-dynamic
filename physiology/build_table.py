"""Branch B epoch tables: artifact rule, detector specification, matching, participation.
No learned quantity is read here.

    python build_table.py [ID ...]

Reads the outputs of detect.py. Writes, under $PHYSIO_CACHE/branch_b/<reference>/<id>/:
  epochs.csv     one row per 30 s epoch of the recording (columns described in COLUMNS)
  events.npz     per matched event: time, epoch, q, member (events x electrodes)
and results/gate1/branch_b_dev.csv with one summary row per participant.

Every parameter is in SPEC, RULE and the constants below; results/gate1/detector_spec.md states
where each comes from.
"""
import csv
import json
import os
import sys

import numpy as np

import common
from detect import stored_dir
from src.data import anphy
from src.physiology import artifacts, events, spectral
from src.physiology.slow_waves import DetectorSpec, meets
from src.physiology.weights import REGIONS

SPEC = DetectorSpec()
RULE = artifacts.ArtifactRule()
MIN_VALID_WEIGHT = 0.8
MIN_MEMBERS = 1
EOG_BAND = (0.3, 2.0)
NREM = (2, 3)
COLUMNS = ["participant", "epoch", "t", "stage", "elapsed_h", "valid_weight", "n_valid", "artifact_burden",
           "n_events",
           "q_w", "q_odd", "q_even", "q_half0", "q_half1", "amplitude", "log_power",
           *[f"log_power_{r}" for r in REGIONS], "ap_power", "q_frontal", "q_posterior", "ap_q",
           "eog_slow", "chin_fast", "dataset_flagged"]


def load(p, ref):
    folder = common.branch_b_dir(p, ref)
    cmap = common.channel_map()["branch_b"]["electrodes"]
    m = dict(np.load(os.path.join(folder, "measures.npz")))
    c = dict(np.load(os.path.join(folder, "candidates.npz")))
    names = [e["name"] for e in cmap]
    if list(m["names"]) != names or list(c["names"]) != names:
        sys.exit(f"{p}: electrode order differs from channel_map.json")
    with open(os.path.join(stored_dir(p), "meta.json")) as f:
        meta = json.load(f)
    labels, _ = anphy.read_staging(anphy.participant_paths(common.ANPHY, p)[1])
    stage = np.full(meta["n_epochs"], -1, np.int8)
    codes = anphy.stage_codes(labels)[: meta["n_epochs"]]
    stage[: len(codes)] = codes
    return cmap, m, c, stage, meta


def valid_mask(m, stage, rule):
    """(epochs, electrodes) bool, and the electrodes dropped for the whole night."""
    nrem = np.isin(stage, NREM)
    flagged = artifacts.flags(m["peak"], m["step"], m["broad"], m["fast"], nrem, rule)
    bad = artifacts.bad_channels(flagged, nrem, rule)
    return (~flagged & ~bad[:, None]).T, bad


def region_log_power(power, valid, rows):
    """log10 of the mean slow power over the valid electrodes among ``rows``, per epoch."""
    v = valid[:, rows]
    total = np.where(v, power.T[:, rows], 0.0).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log10(total / v.sum(1))


def build(p, ref="tp", spec=SPEC, rule=RULE, weights=None, min_valid_weight=MIN_VALID_WEIGHT,
          min_members=MIN_MEMBERS, subset=None, relative=False):
    """Epoch table (dict of arrays), events and a summary for one participant.

    ``weights`` overrides the spatial weights; ``subset`` (bool per electrode) restricts the
    electrodes that count towards participation and the conventional features. With ``relative``
    the two amplitude thresholds are multiplied, per electrode, by that electrode's root-mean-square
    0.5-4 Hz amplitude over its valid N2 and N3 epochs divided by the median over electrodes.
    """
    cmap, m, c, stage, meta = load(p, ref)
    n_ep, n_ch = meta["n_epochs"], len(cmap)
    w = np.array([e["weight"] for e in cmap]) if weights is None else np.asarray(weights, float)
    region = np.array([e["region"] for e in cmap])
    half = np.array([e["half"] for e in cmap])
    valid, bad = valid_mask(m, stage, rule)
    if subset is not None:
        valid = valid & np.asarray(subset, bool)[None, :]
    if relative:
        nrem = np.isin(stage, NREM)
        use = valid[nrem]
        rms = np.sqrt(np.where(use, m["slow"].T[nrem], 0.0).sum(0) / np.maximum(use.sum(0), 1))
        scale = (rms / np.median(rms))[c["channel"]]
        d = c["t_up"] - c["t_down"]
        ok = ((d >= spec.min_duration) & (d <= spec.max_duration) & (c["neg"] < spec.neg_peak * scale)
              & (c["p2p"] > spec.p2p * scale))
    else:
        ok = meets(c, spec)
    ep = np.floor(c["t_peak"] / common.EPOCH_S).astype(int)
    ok &= (ep >= 0) & (ep < n_ep)
    ok[ok] &= valid[ep[ok], c["channel"][ok]]
    ev = events.match(c["channel"][ok], c["t_peak"][ok], c["neg"][ok], c["p2p"][ok], n_ch, spec.span)
    tab = events.epoch_table(ev, valid, w, common.EPOCH_S, n_ep, 0.0, min_valid_weight, min_members)
    eligible = tab["n_events"] >= 0
    e_ep, e_m, e_v = tab["event_epoch"], tab["event_member"], tab["event_valid"]

    def q_subset(rows):
        q = events.participation(e_m, e_v, w, rows)
        return events.epoch_mean(q, e_ep, n_ep)[0]

    posterior = np.isin(region, ("parietal", "occipital"))
    sleep = np.flatnonzero(np.isin(stage, (1, 2, 3, 4)))
    onset = int(sleep[0]) if sleep.size else 0
    periph = np.load(os.path.join(stored_dir(p), "periph.npz"))
    eog = spectral.band_power(periph["eog"].astype(float), meta["fs"], [EOG_BAND], common.EPOCH_S, n_ep)[0]
    out = {
        "participant": np.array([p] * n_ep), "epoch": np.arange(n_ep), "t": common.EPOCH_S * np.arange(n_ep),
        "stage": stage, "elapsed_h": (np.arange(n_ep) - onset) * common.EPOCH_S / 3600.0,
        "valid_weight": tab["valid_weight"], "n_valid": valid.sum(1), "artifact_burden": 1.0 - valid.mean(1),
        "n_events": tab["n_events"], "q_w": tab["q_w"], "q_odd": tab["q_odd"], "q_even": tab["q_even"],
        "q_half0": q_subset(half == 0), "q_half1": q_subset(half == 1), "amplitude": tab["amplitude"],
        "log_power": np.where(eligible, region_log_power(m["slow"], valid, np.ones(n_ch, bool)), np.nan),
        "q_frontal": q_subset(region == "frontal"), "q_posterior": q_subset(posterior),
        "eog_slow": np.log10(eog), "chin_fast": np.log10(periph["chin_fast"][:n_ep]),
    }
    for r in REGIONS:
        out[f"log_power_{r}"] = np.where(eligible, region_log_power(m["slow"], valid, region == r), np.nan)
    out["ap_power"] = out["log_power_frontal"] - np.where(eligible, region_log_power(m["slow"], valid, posterior),
                                                          np.nan)
    out["ap_q"] = out["q_frontal"] - out["q_posterior"]
    out["dataset_flagged"] = dataset_flagged(p, n_ep)
    return out, {"time": tab["event_time"], "epoch": e_ep, "q": tab["event_q"], "amplitude": tab["event_amplitude"],
                 "member": e_m, "valid": valid, "bad": bad, "names": np.array([e["name"] for e in cmap]),
                 "q_frontal": events.participation(e_m, e_v, w, region == "frontal"),
                 "q_posterior": events.participation(e_m, e_v, w, posterior)}


def dataset_flagged(p, n_ep):
    """Share of the dataset's 83 columns marked as artifact in each epoch (NaN outside the matrix)."""
    good, _ = anphy.read_artifact_matrix(os.path.join(common.ANPHY, "Artifact matrix.zip"), p)
    out = np.full(n_ep, np.nan)
    k = min(n_ep, len(good))
    out[:k] = 1.0 - good[:k].mean(1)
    return out


def summary(p, tab, ev):
    row = {"participant": p, "bad_channels": ";".join(ev["names"][ev["bad"]])}
    for code, name in ((2, "n2"), (3, "n3")):
        s = tab["stage"] == code
        el = s & (tab["n_events"] >= 0)
        has = s & (tab["n_events"] >= 1)
        row[f"{name}_epochs"] = int(s.sum())
        row[f"{name}_eligible_share"] = round(float(el.sum() / max(s.sum(), 1)), 4)
        row[f"{name}_with_event_share"] = round(float(has.sum() / max(el.sum(), 1)), 4)
        row[f"{name}_events_per_min"] = round(float(2 * tab["n_events"][el].mean()), 3) if el.any() else ""
        row[f"{name}_q_w_median"] = round(float(np.nanmedian(tab["q_w"][has])), 4) if has.any() else ""
        row[f"{name}_amplitude_median"] = round(float(np.nanmedian(tab["amplitude"][has])), 1) if has.any() else ""
        row[f"{name}_channel_epochs_flagged"] = round(float(1 - ev["valid"][s][:, ~ev["bad"]].mean()), 4)
    nrem = np.isin(tab["stage"], NREM)
    both = nrem & np.isfinite(tab["dataset_flagged"])
    row["nrem_eligible"] = int((nrem & (tab["n_events"] >= 1)).sum())
    row["dataset_flagged_nrem"] = round(float(tab["dataset_flagged"][both].mean()), 4)
    row["own_flagged_nrem"] = round(float(tab["artifact_burden"][both].mean()), 4)
    a, b = tab["artifact_burden"][both], tab["dataset_flagged"][both]
    row["r_flag_share_per_epoch"] = round(float(np.corrcoef(a, b)[0, 1]), 3) if a.std() > 0 and b.std() > 0 else ""
    return row


def write(p, tab, ev, ref):
    folder = common.branch_b_dir(p, ref)
    with open(os.path.join(folder, "epochs.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(COLUMNS)
        for i in range(len(tab["epoch"])):
            wr.writerow([_cell(tab[k][i]) for k in COLUMNS])
    np.savez(os.path.join(folder, "events.npz"), **ev)


def _cell(v):
    if isinstance(v, (str, np.str_)):
        return str(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    return "" if not np.isfinite(v) else repr(round(float(v), 6))


def main(requested):
    ref = os.environ.get("BRANCH_B_REFERENCE", "tp")
    if os.path.exists(common.DETECTOR_LOCK):
        sys.exit("refused: the detector specification is locked; the epoch tables are not rebuilt")
    rows = []
    for p in common.participants(requested):
        tab, ev = build(p, ref)
        write(p, tab, ev, ref)
        rows.append(summary(p, tab, ev))
        print(json.dumps(rows[-1]), flush=True)
    os.makedirs(common.GATE1, exist_ok=True)
    with open(os.path.join(common.GATE1, "branch_b_dev.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
