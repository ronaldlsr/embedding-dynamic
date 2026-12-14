"""Epoch tables as model inputs: outcome, weights, covariates over the readout's support, models.

The learned readouts are attached only through ``attach_learned``, which stops unless the detector
specification is locked (common.require_detector_lock).
"""
import csv
import os

import numpy as np

import common
from src.learned.epochs import epoch_means
from src.stats.models import Data, Model

HALF_WINDOW = 5                 # epochs either side: the 11 epochs that cover the 325 s support
WEIGHT_CAP = 10
GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
STAGE_FRACTIONS = ((0, "frac_w"), (1, "frac_n1"), (3, "frac_n3"), (4, "frac_r"))
M0_COLUMNS = ("stage_n3", "frac_w", "frac_n1", "frac_n3", "frac_r", "valid_weight", "artifact_burden",
              "valid_weight_s", "artifact_burden_s")
CONVENTIONAL = ("log_power", "n_events", "amplitude", "log_power_s", "n_events_s", "amplitude_s")
TIME = (("elapsed_h", 3),)

M0 = Model("M0", columns=M0_COLUMNS, spline=TIME)
M1 = Model("M1", columns=M0_COLUMNS + CONVENTIONAL, spline=TIME)
M2 = Model("M2", columns=M0_COLUMNS + CONVENTIONAL + ("psi",), spline=TIME)
M3 = Model("M3", columns=M0_COLUMNS + CONVENTIONAL, ridge=("scores",), spline=TIME)
M0PSI = Model("M0psi", columns=M0_COLUMNS + ("psi",), spline=TIME)
M3PSI = Model("M3psi", columns=M0_COLUMNS + CONVENTIONAL + ("psi",), ridge=("scores",), spline=TIME)
M1FLEX = Model("M1flex", columns=M0_COLUMNS, spline=TIME + tuple((c, 4) for c in CONVENTIONAL))
M2FLEX = Model("M2flex", columns=M0_COLUMNS + ("psi",), spline=TIME + tuple((c, 4) for c in CONVENTIONAL))
BASELINES = [M0, M1, M1FLEX]
LEARNED = [M0PSI, M2, M3, M3PSI, M2FLEX]


def read_epochs(p, reference="tp"):
    """epochs.csv of one participant as a dict of float arrays (empty cells are NaN)."""
    with open(os.path.join(common.branch_b_dir(p, reference), "epochs.csv")) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for k in rows[0]:
        if k == "participant":
            continue
        out[k] = np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])
    return out


def window_mean(x, half=HALF_WINDOW):
    """Mean of the finite values among the epochs e - half .. e + half (NaN if there is none)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    filled = np.where(ok, x, 0.0)
    kernel = np.ones(2 * half + 1)
    total = np.convolve(filled, kernel, mode="same")
    count = np.convolve(ok.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def logit(q, n_valid):
    """Empirical logit of a participation value, eps = 0.5 / number of valid electrodes."""
    eps = 0.5 / np.maximum(n_valid, 1)
    return np.log((q + eps) / (1.0 - q + eps))


def night(p, target="q_w", reference="tp", table=None, y=None, need_event=True, unit_weights=False):
    """Whole-night arrays for one participant: outcome, weight, covariates, base eligibility.

    ``y`` replaces the outcome (an array per epoch). With ``need_event`` False, epochs without an
    event stay eligible and the epoch's own amplitude is left out of the covariates.
    """
    t = read_epochs(p, reference) if table is None else table
    stage = t["stage"]
    counted = np.where(t["n_events"] >= 0, t["n_events"], np.nan)
    x = {
        "stage_n3": (stage == 3).astype(float), "elapsed_h": t["elapsed_h"],
        "valid_weight": t["valid_weight"], "artifact_burden": t["artifact_burden"],
        "valid_weight_s": window_mean(t["valid_weight"]), "artifact_burden_s": window_mean(t["artifact_burden"]),
        "log_power": t["log_power"], "n_events": counted, "amplitude": t["amplitude"],
        "log_power_s": window_mean(t["log_power"]), "n_events_s": window_mean(counted),
        "amplitude_s": window_mean(t["amplitude"]),
    }
    for code, name in STAGE_FRACTIONS:
        x[name] = window_mean((stage == code).astype(float))
    if y is None:
        y = logit(t[target], t["n_valid"]) if target.startswith("q_") else t[target]
    if not need_event:
        del x["amplitude"]
    eligible = np.isin(stage, (2, 3)) & (t["n_events"] >= (1 if need_event else 0)) & np.isfinite(y)
    for v in x.values():
        eligible &= np.isfinite(v)
    sleep = np.flatnonzero(np.isin(stage, (1, 2, 3, 4)))
    w = np.ones(len(y)) if unit_weights else np.minimum(np.where(t["n_events"] > 0, t["n_events"], 0), WEIGHT_CAP)
    return {"participant": p, "y": y, "w": w,
            "x": x, "eligible": eligible, "stage": stage, "onset": int(sleep[0]) if sleep.size else 0,
            "table": t}


def attach_learned(n, variant, ruler="psi"):
    """Add the epoch means of psi and of the 16 PCA scores to a night. Needs the detector lock."""
    common.require_detector_lock()
    d = np.load(os.path.join(common.CACHE, "anphy", variant, "tokens", f"{n['participant']}.npz"))
    suffix = "" if ruler == "psi" else "_uncentred"
    n_ep = len(n["y"])
    psi, s0, s1, valid = epoch_means(d["psi" + suffix], float(d["t"][0]), n_ep)
    scores, *_ = epoch_means(d["scores" + suffix], float(d["t"][0]), n_ep)
    n["x"]["psi"], n["x"]["scores"] = psi, scores
    n["support"] = (s0, s1, valid)
    return n


def assemble(nights, group=None, override=None):
    """Stack the eligible epochs of several nights into a Data object.

    ``override`` maps participant to replacement arrays for some columns (used by the nulls); rows
    where any column is not finite are dropped. ``group`` maps participant to its grouping unit.
    """
    y, w, nid, gid, cols = [], [], [], [], {}
    for i, n in enumerate(nights):
        x = dict(n["x"])
        if override:
            x.update(override.get(n["participant"], {}))
        rows = n["eligible"].copy()
        for v in x.values():
            rows &= np.isfinite(np.asarray(v, float).reshape(len(rows), -1)).all(1)
        y.append(n["y"][rows]), w.append(n["w"][rows].astype(float))
        nid.append(np.full(rows.sum(), i))
        gid.append(np.full(rows.sum(), n["participant"] if group is None else group[n["participant"]]))
        for k, v in x.items():
            cols.setdefault(k, []).append(np.asarray(v, float)[rows])
    return Data(np.concatenate(y), np.concatenate(w), np.concatenate(nid), np.concatenate(gid),
                {k: np.concatenate(v) for k, v in cols.items()})


LEARNED_COLUMNS = ("psi", "scores")
MIN_SHIFT = 60                  # epochs: the circular shift is at least 30 min


def null_draws(nights, group, models_, baseline, kind, draws, rng, grid=GRID):
    """Mean delta-R2 of each model over ``baseline`` when the learned series are misaligned.

    kind "shift": each night's learned series are shifted circularly by a random offset of at
    least MIN_SHIFT epochs. kind "swap": each night receives the series of a night from another
    group, aligned at sleep onset. Returns {model name: array of ``draws`` means}.
    """
    from src.stats import models as sm
    from src.stats import nulls

    out = {m.name: np.zeros(draws) for m in models_}
    groups = [n["participant"] if group is None else group[n["participant"]] for n in nights]
    for d in range(draws):
        override = {}
        if kind == "shift":
            for n in nights:
                k = int(rng.integers(MIN_SHIFT, max(MIN_SHIFT + 1, len(n["y"]) - MIN_SHIFT + 1)))
                override[n["participant"]] = {c: np.roll(n["x"][c], k, axis=0) for c in LEARNED_COLUMNS}
        elif kind == "swap":
            while True:
                perm = nulls.derangement(len(nights), rng)
                if all(groups[i] != groups[j] for i, j in enumerate(perm)):
                    break
            for i, n in enumerate(nights):
                donor = nights[perm[i]]
                override[n["participant"]] = {c: nulls.swap(n["x"][c], n["onset"], donor["x"][c], donor["onset"])
                                              for c in LEARNED_COLUMNS}
        else:
            raise ValueError(kind)
        data = assemble(nights, group, override)
        losses = sm.evaluate(data, [baseline] + list(models_), grid=grid)
        for m in models_:
            out[m.name][d] = sm.delta_r2(losses, baseline.name, m.name)[1].mean()
    return out
