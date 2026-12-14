"""Regression test of the learned measurement on the 44 Sleep-EDFx telemetry nights.

Embeddings re-extracted from the local files (embed_local.py) are passed through each frozen CAP
ruler and compared, token by token, with the series committed under real-data/<ruler>/psi/.
This is the only available check that the local checkpoint, code and library versions reproduce
the committed readouts. The telemetry nights were used while the rulers were developed, so nothing
here is a finding about sleep.

    python regress_telemetry.py

Writes results/gate0/psi_regression.csv (one row per ruler and night) and prints a summary.
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from src.learned.ruler import KINDS, load_ruler  # noqa: E402

CACHE = os.environ.get("PHYSIO_CACHE", "/home/ronald/research/cache/physiology")
OUT = os.path.join(HERE, "results", "gate0")
TOLERANCE = 1e-3
EMB_KEY = {"psi": "centre", "pc1": "centre", "psi_chunk": "chunk"}


def compare(ours, theirs):
    """Largest absolute difference, correlation and agreement of the missing pattern."""
    a, b = np.isfinite(ours), np.isfinite(theirs)
    both = a & b
    diff = np.abs(ours[both] - theirs[both])
    return {"n": int(both.sum()), "nan_pattern_equal": bool(np.array_equal(a, b)),
            "max_abs_diff": float(diff.max()) if both.any() else float("nan"),
            "median_abs_diff": float(np.median(diff)) if both.any() else float("nan"),
            "r": float(np.corrcoef(ours[both], theirs[both])[0, 1]) if both.sum() > 2 else float("nan")}


def main():
    records = sorted(f[:-4] for f in os.listdir(os.path.join(CACHE, "emb")) if f.startswith("ST7"))
    rows = []
    for name in ("cap_uncentred", "cap_nightcentred"):
        ruler = load_ruler(os.path.join(HERE, "rulers", f"{name}.json"), REPO)
        with open(os.path.join(HERE, "rulers", f"{name}.json")) as f:
            folder = json.load(f)["ruler_dir"]
        for rec in records:
            emb = np.load(os.path.join(CACHE, "emb", f"{rec}.npz"))
            ref = np.load(os.path.join(REPO, folder, "psi", f"{rec}.npz"))
            row = {"ruler": name, "record": rec, "n_tok": len(emb["stage"]),
                   "n_tok_equal": len(emb["stage"]) == len(ref["stage"])}
            if not row["n_tok_equal"]:
                rows.append(row)
                continue
            row["stage_equal"] = bool(np.array_equal(emb["stage"], ref["stage"]))
            for kind in KINDS:
                ours, _ = ruler.apply(emb[EMB_KEY[kind]], kind)
                row.update({f"{kind}_{k}": v for k, v in compare(ours, ref[kind].astype(np.float64)).items()})
            rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(OUT, "psi_regression.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(records)} records")
    ok = True
    for name in ("cap_uncentred", "cap_nightcentred"):
        sub = [r for r in rows if r["ruler"] == name]
        full = [r for r in sub if r["n_tok_equal"]]
        line = [f"{name}: {len(full)}/{len(sub)} with equal length",
                f"stage equal {sum(r['stage_equal'] for r in full)}"]
        for kind in KINDS:
            worst = max((r[f"{kind}_max_abs_diff"] for r in full), default=float("nan"))
            line.append(f"{kind} max|diff| {worst:.2e}")
            ok &= bool(worst < TOLERANCE) and all(r[f"{kind}_nan_pattern_equal"] for r in full)
        ok &= len(full) == len(sub) and all(r["stage_equal"] for r in full)
        print("; ".join(line))
    print("PASS" if ok and records else "FAIL", f"(tolerance {TOLERANCE:g})")
    return 0 if ok and records else 1


if __name__ == "__main__":
    sys.exit(main())
