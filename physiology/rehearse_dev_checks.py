"""Plumbing checks added after the development rehearsal was seen (post hoc, labelled as such).

    python rehearse_dev_checks.py

They ask whether the join of the learned readouts to the Branch B tables is aligned, by looking at
associations that are expected whatever the answer to the study's question:
  1. psi per epoch against the scored stage of the Branch B table (share of variance between stages);
  2. within-night correlation of psi with global slow-wave power over N2 and N3 epochs;
  3. positive control: do the 16 scores add to stage and time (M0) for global slow-wave power per epoch?
     On telemetry they did (rehearsal_edfx). Leave-one-participant-out among the six;
  4. the same for the primary target without any conventional feature (M0 against M0 + scores);
  5. held-out R2 for the primary target of psi alone, of the stage terms alone and of both, to see
     whether psi follows the target at all and whether stage accounts for it.

Writes results/gate1/rehearsal_dev_checks.csv.
"""
import csv
import os

import numpy as np

import analysis
import common
import targets
from src.stats import inference, models
from src.stats.models import Model

M0 = Model("M0", columns=analysis.M0_COLUMNS, spline=analysis.TIME)
M0S = Model("M0scores", columns=analysis.M0_COLUMNS, ridge=("scores",), spline=analysis.TIME)
M0P = Model("M0psi", columns=analysis.M0_COLUMNS + ("psi",), spline=analysis.TIME)
STAGE = ("stage_n3", "frac_w", "frac_n1", "frac_n3", "frac_r")
SIMPLE = [Model("psi", columns=("psi",)), Model("stage", columns=STAGE), Model("stage+psi", columns=STAGE + ("psi",))]


def main():
    common.require_detector_lock()
    rng = np.random.default_rng(20261214)
    rows = []
    power_nights, primary_nights = [], []
    for p in common.development():
        t = analysis.read_epochs(p)
        n = analysis.attach_learned(analysis.night(p, y=t["log_power"], need_event=False, unit_weights=True), "p_raw")
        for k in ("log_power", "log_power_s", "n_events", "n_events_s", "amplitude_s"):
            n["x"].pop(k, None)
        power_nights.append(n)
        m = analysis.attach_learned(analysis.night(p, y=targets.read(p)["ap_power_s"], need_event=False,
                                                   unit_weights=True), "p_raw")
        for k in ("log_power", "log_power_s", "n_events", "n_events_s", "amplitude_s"):
            m["x"].pop(k, None)
        primary_nights.append(m)
        psi, stage = n["x"]["psi"], t["stage"]
        ok = np.isfinite(psi) & (stage >= 0)
        grand = psi[ok].mean()
        between = sum((stage[ok] == s).sum() * (psi[ok & (stage == s)].mean() - grand) ** 2 for s in np.unique(stage[ok]))
        eta2 = between / ((psi[ok] - grand) ** 2).sum()
        nrem = ok & np.isin(stage, (2, 3)) & np.isfinite(t["log_power"])
        r_power = np.corrcoef(psi[nrem], t["log_power"][nrem])[0, 1]
        y = targets.read(p)["ap_power_s"]
        both = nrem & np.isfinite(y)
        r_primary = np.corrcoef(psi[both], y[both])[0, 1]
        rows.append({"check": "alignment", "participant": p, "eta2_stage_psi": round(float(eta2), 3),
                     "r_psi_global_power_nrem": round(float(r_power), 3),
                     "r_psi_primary_target_nrem": round(float(r_primary), 3)})
        print(rows[-1], flush=True)
    for label, ns in (("global slow-wave power per epoch", power_nights), ("primary target", primary_nights)):
        losses = models.evaluate(analysis.assemble(ns), [M0, M0P, M0S], grid=analysis.GRID)
        for b in ("M0psi", "M0scores"):
            _, d = models.delta_r2(losses, "M0", b)
            s = inference.summarise(d, rng=rng)
            r2 = np.mean([1 - losses[p]["M0"] / losses[p]["null"] for p in common.development()])
            rows.append({"check": f"{label}: M0 -> {b}", "participant": "all", "mean_delta_r2": round(s["mean"], 4),
                         "ci_low": round(s["ci_low"], 4), "ci_high": round(s["ci_high"], 4),
                         "n_positive": s["n_positive"], "r2_M0": round(float(r2), 3),
                         "per_participant": ";".join(f"{v:.4f}" for v in d)})
            print(rows[-1], flush=True)
    losses = models.evaluate(analysis.assemble(primary_nights), SIMPLE, grid=analysis.GRID)
    for m in SIMPLE:
        r2 = np.array([1 - losses[p][m.name] / losses[p]["null"] for p in sorted(losses)])
        rows.append({"check": f"primary target: held-out R2 of {m.name} alone", "participant": "all",
                     "mean_delta_r2": round(float(r2.mean()), 4), "n_positive": int((r2 > 0).sum()),
                     "per_participant": ";".join(f"{v:.4f}" for v in r2)})
        print(rows[-1], flush=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(os.path.join(common.GATE1, "rehearsal_dev_checks.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
