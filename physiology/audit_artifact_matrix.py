"""Gate 0 audit of the dataset's artifact matrices, development participants only.

Compares each matrix with the participant's staging file. No signal and no embedding quantity is
read. Writes results/gate0/artifact_matrix.csv.

    python audit_artifact_matrix.py
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src.data import anphy  # noqa: E402

GATE0 = os.path.join(HERE, "results", "gate0")
ROOT = os.environ.get("ANPHY_ROOT", os.path.abspath(os.path.join(HERE, "..", "..", "data", "osf.io", "r26fh")))
STAGES = ["L", "W", "N1", "N2", "N3", "R"]


def audit_one(participant):
    good, code = anphy.read_artifact_matrix(os.path.join(ROOT, "Artifact matrix.zip"), participant)
    labels, _ = anphy.read_staging(anphy.participant_paths(ROOT, participant)[1])
    row = {"participant": participant, "matrix_epochs": good.shape[0], "matrix_channels": good.shape[1],
           "stage_vector_epochs": len(code), "staging_epochs": len(labels)}
    n = min(len(code), len(labels))
    lab = np.array(labels[:n])
    # the matrix file's stage code against the staging file, epoch by epoch
    pairs = sorted({(a, int(b)) for a, b in zip(lab, code[:n])})
    row["code_by_label"] = " ".join(f"{a}={b}" for a, b in pairs)
    row["one_code_per_label"] = len(pairs) == len(set(lab))
    fixed = all(anphy.ARTIFACT_STAGE.get(b, a) == a for a, b in pairs)
    row["L_N1_N2_N3_codes_as_expected"] = fixed
    row["code_of_W"] = next((b for a, b in pairs if a == "W"), "")
    row["code_of_R"] = next((b for a, b in pairs if a == "R"), "")
    m = min(good.shape[0], len(labels))
    g, lab = good[:m], np.array(labels[:m])
    for s in STAGES:
        sel = lab == s
        row[f"clean_fraction_{s}"] = round(float(g[sel].mean()), 4) if sel.any() else ""
    scored = lab != "L"
    row["L_epochs_all_marked_zero"] = bool((~g[~scored]).all())
    row["scored_epochs_all_channels_zero"] = int((~g[scored]).all(1).sum())
    sleep = np.isin(lab, ["N1", "N2", "N3", "R"])
    row["sleep_epochs"] = int(sleep.sum())
    row["sleep_epochs_with_a_flagged_channel"] = round(float((~g[sleep]).any(1).mean()), 4)
    per_channel = g[sleep].mean(0)
    row["columns_below_97pct_clean_sleep_epochs"] = " ".join(str(i) for i in np.flatnonzero(per_channel < 0.97))
    row["min_column_clean_fraction_sleep"] = round(float(per_channel.min()), 4)
    for s in ("N2", "N3"):
        sel = lab == s
        row[f"{s}_epochs_all_channels_clean"] = round(float(g[sel].all(1).mean()), 4)
    return row


def main():
    with open(os.path.join(GATE0, "split.json")) as f:
        development = json.load(f)["development"]
    rows = [audit_one(p) for p in development]
    with open(os.path.join(GATE0, "artifact_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
