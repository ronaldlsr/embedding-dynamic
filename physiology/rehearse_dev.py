"""Development rehearsal (T17): the model ladder and both nulls on the six development participants,
for the primary target fixed on 14 December 2026 and the two secondary targets.

    python rehearse_dev.py [DRAWS]

Needs the detector lock: this is the first script that puts a learned readout beside an ANPHY
slow-wave quantity. Leave-one-participant-out among the six. Six participants are a rehearsal, not
a test: the smallest two-sided sign-flip p-value possible is 2/64.

Writes results/gate1/rehearsal_dev_participants.csv, rehearsal_dev_comparisons.csv and
rehearsal_dev_nulls.csv.
"""
import csv
import os
import sys

import numpy as np

import analysis
import common
import targets
from src.stats import inference, models
from src.stats.models import Model

CONVENTIONAL = ("log_power", "n_events", "log_power_s", "n_events_s", "amplitude_s")
SPARSE = ("ap_sparse", "ap_sparse_s")
COMPARISONS = (("M0", "M1"), ("M0", "M0psi"), ("M1", "M2"), ("M1", "M3"), ("M2", "M3psi"))
THIN = 2 * analysis.HALF_WINDOW + 1


def ladder(conventional, suffix=""):
    base = analysis.M0_COLUMNS + tuple(conventional)
    return [Model("M0" + suffix, columns=analysis.M0_COLUMNS, spline=analysis.TIME),
            Model("M1" + suffix, columns=base, spline=analysis.TIME),
            Model("M0psi" + suffix, columns=analysis.M0_COLUMNS + ("psi",), spline=analysis.TIME),
            Model("M2" + suffix, columns=base + ("psi",), spline=analysis.TIME),
            Model("M3" + suffix, columns=base, ridge=("scores",), spline=analysis.TIME),
            Model("M3psi" + suffix, columns=base + ("psi",), ridge=("scores",), spline=analysis.TIME)]


def nights(target, variant="p_raw", ruler="psi", sparse=False, thin=False):
    out = []
    for p in common.development():
        tg = targets.read(p)
        event = target == "q_w"
        n = analysis.night(p, y=tg[target], need_event=event, unit_weights=not event)
        if sparse:
            n["x"].update({k: tg[k] for k in SPARSE})
        if thin:
            n["eligible"] &= np.arange(len(n["y"])) % THIN == 0
        out.append(analysis.attach_learned(n, variant, ruler))
    return out


def compare(label, ns, ms, pairs, rng, rows, per_participant=None):
    losses = models.evaluate(analysis.assemble(ns), ms, grid=analysis.GRID)
    for a, b in pairs:
        _, d = models.delta_r2(losses, a, b)
        s = inference.summarise(d, rng=rng)
        rows.append({"analysis": label, "comparison": f"{a} -> {b}",
                     **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()},
                     "per_participant": ";".join(f"{v:.4f}" for v in d)})
        print(f"{label:34s} {a:>6s} -> {b:6s} mean {s['mean']:8.4f}  [{s['ci_low']:8.4f}, {s['ci_high']:8.4f}]  "
              f"positive {s['n_positive']}/{s['n']}  p {s['p_sign_flip']:.3f}", flush=True)
    if per_participant is not None:
        for p in common.development():
            per_participant.append([label, p, losses[p]["n"], round(losses[p]["null"], 6)]
                                   + [round(1 - losses[p][m.name] / losses[p]["null"], 5) for m in ms])
    return losses


def main(draws):
    lock = common.require_detector_lock()
    print("detector lock of", lock["written_utc"], flush=True)
    rng = np.random.default_rng(20261214)
    rows, people, null_rows = [], [], []
    full = ladder(CONVENTIONAL)

    primary = nights("ap_power_s")
    losses = compare("primary", primary, full, COMPARISONS, rng, rows, people)
    for kind in ("shift", "swap"):
        res = analysis.null_draws(primary, None, [full[3], full[4]], full[1], kind, draws, rng)
        for name, v in res.items():
            obs = float(models.delta_r2(losses, "M1", name)[1].mean())
            rows.append({"analysis": f"null {kind}", "comparison": f"M1 -> {name}", "n": draws,
                         "mean": round(float(v.mean()), 5), "median": round(float(np.median(v)), 5),
                         "ci_low": round(float(np.quantile(v, 0.025)), 5),
                         "ci_high": round(float(np.quantile(v, 0.975)), 5), "p_sign_flip": "",
                         "n_positive": int((v >= obs).sum()), "per_participant": ""})
            print(f"null {kind:5s} M1 -> {name:3s} mean {v.mean():8.4f}  95% of draws [{np.quantile(v, 0.025):8.4f}, "
                  f"{np.quantile(v, 0.975):8.4f}]  observed {obs:8.4f}  draws at or above {int((v >= obs).sum())}/{draws}",
                  flush=True)
            null_rows += [(kind, name, i, round(float(x), 6)) for i, x in enumerate(v)]

    strict = ladder(CONVENTIONAL + SPARSE, "s")
    compare("with the four-site contrast in M1", nights("ap_power_s", sparse=True), strict,
            (("M1s", "M2s"), ("M1s", "M3s")), rng, rows, people)
    short = (("M1", "M2"), ("M1", "M3"))
    compare("every eleventh epoch", nights("ap_power_s", thin=True), full, short, rng, rows)
    compare("robustness front end (tp_notch)", nights("ap_power_s", variant="tp_notch"), full, short, rng, rows)
    compare("uncentred ruler", nights("ap_power_s", ruler="uncentred"), full, short, rng, rows)
    compare("secondary: participation density", nights("density_s"), full, COMPARISONS, rng, rows, people)
    compare("secondary: Q_w per epoch", nights("q_w"), ladder(CONVENTIONAL + ("amplitude",)), COMPARISONS, rng, rows,
            people)

    with open(os.path.join(common.GATE1, "rehearsal_dev_comparisons.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(common.GATE1, "rehearsal_dev_participants.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["analysis", "participant", "epochs", "null_loss", "r2_M0", "r2_M1", "r2_M0psi", "r2_M2", "r2_M3",
                     "r2_M3psi"])
        wr.writerows(people)
    with open(os.path.join(common.GATE1, "rehearsal_dev_nulls.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["null", "model", "draw", "mean_delta_r2"])
        wr.writerows(null_rows)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
