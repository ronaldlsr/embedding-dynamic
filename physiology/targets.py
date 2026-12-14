"""The targets fixed by the investigator's decision of 14 December 2026, per epoch. Branch B only.

    python targets.py [ID ...]

Writes $PHYSIO_CACHE/branch_b/tp/<id>/targets.csv with, for each 30 s epoch:

  ap_power_s     primary: log10 frontal minus log10 posterior 0.5-4 Hz power, pooled over the valid
                 electrode-epochs of the eligible N2 and N3 epochs among e - 5 .. e + 5
  density_s      secondary: square root of the sum of Q_e over the events of the same epochs
  q_w            secondary: empirical logit of the epoch's mean participation (missing without an event)
  ap_sparse      the same contrast as the primary from F3, F4 against O1, O2, the epoch alone
  ap_sparse_s    and over the same epochs as the primary

Cells are empty where the epoch is not an eligible N2 or N3 epoch. No learned quantity is read.
"""
import csv
import os
import sys

import numpy as np

import analysis
import build_table as bt
import common
import secondary_targets as st

HALF = analysis.HALF_WINDOW
FRONT_SPARSE = ("F3", "F4")
BACK_SPARSE = ("O1", "O2")
COLUMNS = ("epoch", "ap_power_s", "density_s", "q_w", "ap_sparse", "ap_sparse_s")


def pooled_log_power(power, valid, rows, half):
    """log10 of the mean power over the valid cells of ``rows`` within e - half .. e + half.

    power: (electrodes, epochs); valid: (epochs, electrodes), already False outside the epochs that
    may contribute.
    """
    v = valid[:, rows]
    total = np.apply_along_axis(st.window_sum, 0, np.where(v, power.T[:, rows], 0.0), half).sum(1)
    count = np.apply_along_axis(st.window_sum, 0, v.astype(float), half).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log10(total / count)


def compute(p, reference="tp", min_window=1):
    """Targets of one participant. ``min_window``: epochs that must contribute to a window."""
    tab, ev = bt.build(p, reference)
    n_ep = len(tab["epoch"])
    cmap = common.channel_map()["branch_b"]["electrodes"]
    names = [e["name"] for e in cmap]
    region = np.array([e["region"] for e in cmap])
    frontal, posterior = region == "frontal", np.isin(region, ("parietal", "occipital"))
    fs, bs = np.isin(names, FRONT_SPARSE), np.isin(names, BACK_SPARSE)
    use = np.isin(tab["stage"], bt.NREM) & (tab["n_events"] >= 0)
    power = st.bin_power(p, reference).mean(-1)
    valid = ev["valid"] & use[:, None]
    q, ep = ev["q"], ev["epoch"]
    keep = use[ep]
    out = {"epoch": np.arange(n_ep),
           "ap_power_s": pooled_log_power(power, valid, frontal, HALF) - pooled_log_power(power, valid, posterior, HALF),
           "density_s": np.sqrt(st.window_sum(np.bincount(ep[keep], weights=q[keep], minlength=n_ep), HALF)),
           "q_w": analysis.logit(tab["q_w"], tab["n_valid"]),
           "ap_sparse": pooled_log_power(power, valid, fs, 0) - pooled_log_power(power, valid, bs, 0),
           "ap_sparse_s": pooled_log_power(power, valid, fs, HALF) - pooled_log_power(power, valid, bs, HALF)}
    enough = st.window_sum(use.astype(float), HALF) >= min_window
    for k in COLUMNS[1:]:
        wide = k.endswith("_s")
        out[k] = np.where(use & np.isfinite(out[k]) & (enough | (not wide)), out[k], np.nan)
    return out


def write(p, out, reference="tp"):
    path = os.path.join(common.branch_b_dir(p, reference), "targets.csv")
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(COLUMNS)
        for i in range(len(out["epoch"])):
            wr.writerow([int(out["epoch"][i])] + ["" if not np.isfinite(out[k][i]) else f"{out[k][i]:.6f}"
                                                  for k in COLUMNS[1:]])
    return path


def read(p, reference="tp"):
    with open(os.path.join(common.branch_b_dir(p, reference), "targets.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in COLUMNS}


def main(requested):
    if os.path.exists(common.DETECTOR_LOCK):
        sys.exit("refused: the detector specification is locked; the target tables are part of the lock")
    for p in common.participants(requested):
        out = compute(p)
        # the primary and the density must be the quantities whose reliability Gate 1 reported
        gate1 = st.wide_halves(p, HALF)[2]
        for mine, theirs in (("ap_power_s", "ap_power"), ("density_s", "density")):
            both = np.isfinite(out[mine]) & np.isfinite(gate1[theirs])
            assert (np.isfinite(out[mine]) == np.isfinite(gate1[theirs])).all(), (p, mine)
            assert np.allclose(out[mine][both], gate1[theirs][both], atol=1e-6), (p, mine)
        write(p, out)
        ok = np.isfinite(out["ap_power_s"])
        r = np.corrcoef(out["ap_power_s"][ok & np.isfinite(out["ap_sparse_s"])],
                        out["ap_sparse_s"][ok & np.isfinite(out["ap_sparse_s"])])[0, 1]
        print(f"{p}  epochs with the primary target {int(ok.sum())}  mean {np.nanmean(out['ap_power_s']):.3f}  "
              f"SD within night {np.nanstd(out['ap_power_s']):.3f}  r with the four-site contrast {r:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
