"""Gate 1: reliability of the participation target and the variation left for a learned readout.
Branch B quantities only; no learned quantity is read.

    python reliability.py

Reliability of Q_w (criterion b), per development participant, on N2 and N3 epochs:
  odd/even  Q_w from every second event of the epoch against Q_w from the others; epochs with at
            least two events. The value compared with the threshold is the Spearman-Brown corrected
            correlation of the empirical logits after subtracting each stage's mean within the night.
  halves    Q_w from two spatially interleaved electrode halves. Shares events and reference, so it
            is optimistic and is reported only.
Variation (criterion c): held-out R2 of M0 and of M1 (leave one development participant out), and
the reliable share of within-night variance that M1 leaves: reliability about the night mean minus
R2 of M1.

Writes results/gate1/reliability.csv and results/gate1/variation.csv.
"""
import csv
import os

import numpy as np

import analysis
import common
from src.stats import models

THRESHOLD = 0.6
SESOI = 0.02


def centred(x, groups):
    x = np.array(x, float)
    for g in np.unique(groups):
        x[groups == g] -= x[groups == g].mean()
    return x


def spearman_brown(r):
    return 2 * r / (1 + r)


def split_half(a, b, stage, rows):
    """Correlation of two half-measures over ``rows``: (within stage, about the night mean)."""
    a, b, s = a[rows], b[rows], stage[rows]
    r_stage = np.corrcoef(centred(a, s), centred(b, s))[0, 1]
    r_night = np.corrcoef(a, b)[0, 1]
    return float(r_stage), float(r_night)


def main():
    rel, var = [], []
    nights = [analysis.night(p) for p in common.development()]
    for n in nights:
        t, st = n["table"], n["stage"]
        nrem = np.isin(st, (2, 3))
        two = nrem & (t["n_events"] >= 2) & np.isfinite(t["q_odd"]) & np.isfinite(t["q_even"])
        one = nrem & (t["n_events"] >= 1) & np.isfinite(t["q_half0"]) & np.isfinite(t["q_half1"])
        k = t["n_valid"]
        row = {"participant": n["participant"], "epochs_with_event": int((nrem & (t["n_events"] >= 1)).sum()),
               "epochs_with_two_events": int(two.sum())}
        for name, a, b, rows in (("odd_even", "q_odd", "q_even", two), ("halves", "q_half0", "q_half1", one)):
            for scale, f in (("logit", lambda q: analysis.logit(q, k)), ("raw", lambda q: q)):
                r_stage, r_night = split_half(f(t[a]), f(t[b]), st, rows)
                row[f"{name}_{scale}_r"] = round(r_stage, 4)
                row[f"{name}_{scale}_sb"] = round(spearman_brown(r_stage), 4)
                row[f"{name}_{scale}_sb_night"] = round(spearman_brown(r_night), 4)
        for code, label in ((2, "n2"), (3, "n3")):
            rows = two & (st == code)
            r = np.corrcoef(analysis.logit(t["q_odd"], k)[rows], analysis.logit(t["q_even"], k)[rows])[0, 1]
            row[f"odd_even_logit_sb_{label}"] = round(float(spearman_brown(r)), 4)
        rel.append(row)

    data = analysis.assemble(nights)
    losses = models.evaluate(data, [analysis.M0, analysis.M1, analysis.M1FLEX], grid=analysis.GRID)
    for n, r in zip(nights, rel):
        p = n["participant"]
        rows = n["eligible"]
        yc = n["y"][rows] - n["y"][rows].mean()
        s = n["stage"][rows]
        row = {"participant": p, "eligible_epochs": int(rows.sum()),
               "sd_logit_within_night": round(float(yc.std()), 4),
               "sd_logit_within_stage": round(float(centred(n["y"][rows], s).std()), 4),
               "share_of_variance_between_stages": round(float(1 - centred(n["y"][rows], s).var() / yc.var()), 4)}
        for m in ("M0", "M1", "M1flex"):
            row[f"r2_{m}"] = round(1 - losses[p][m] / losses[p]["null"], 4)
        row["reliability_about_night_mean"] = r["odd_even_logit_sb_night"]
        row["reliable_share_left_after_M1"] = round(r["odd_even_logit_sb_night"] - row["r2_M1"], 4)
        var.append(row)

    os.makedirs(common.GATE1, exist_ok=True)
    for name, rows in (("reliability.csv", rel), ("variation.csv", var)):
        with open(os.path.join(common.GATE1, name), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    med = lambda rows, k: float(np.median([r[k] for r in rows]))  # noqa: E731
    print("odd/even reliability (logit, Spearman-Brown, within stage): per participant",
          [r["odd_even_logit_sb"] for r in rel], "median", round(med(rel, "odd_even_logit_sb"), 3),
          "threshold", THRESHOLD)
    print("  raw scale", [r["odd_even_raw_sb"] for r in rel], "| N2", [r["odd_even_logit_sb_n2"] for r in rel],
          "| N3", [r["odd_even_logit_sb_n3"] for r in rel])
    print("interleaved halves (logit, SB)", [r["halves_logit_sb"] for r in rel])
    print("R2 M0", [v["r2_M0"] for v in var], "R2 M1", [v["r2_M1"] for v in var], "R2 M1flex",
          [v["r2_M1flex"] for v in var])
    print("reliable share left after M1", [v["reliable_share_left_after_M1"] for v in var], "median",
          round(med(var, "reliable_share_left_after_M1"), 3), "needed", 2 * SESOI)
    print("eligible epochs", [v["eligible_epochs"] for v in var], "epochs with two events",
          [r["epochs_with_two_events"] for r in rel])


if __name__ == "__main__":
    main()
