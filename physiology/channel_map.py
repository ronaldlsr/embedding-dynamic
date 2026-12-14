"""Write physiology/channel_map.json: the fixed channel lists, references and spatial weights.

Uses the electrode positions file and the decisions record only. No signal is read.

    python channel_map.py
"""
import datetime
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)

from src.data.anphy import canonical, read_positions  # noqa: E402
from src.physiology.weights import interleaved_halves, regions, spherical_weights  # noqa: E402

ANPHY = os.environ.get("ANPHY_ROOT", os.path.join(REPO, "..", "data", "osf.io", "r26fh"))
POSITIONS = os.path.join(ANPHY, "Co-registered average positions.pos")
REFERENCE_B = ["TP9", "TP10"]
CLIP = 2.0

BRANCH_A = {
    "primary": {
        "variant": "p_raw", "notch_60hz": False,
        "BAS": [["F3", "P10"], ["F4", "P9"], ["C3", "P10"], ["C4", "P9"], ["O1", "P10"], ["O2", "P9"],
                ["EOG1", "P10"], ["EOG2", "P10"]],
    },
    "robustness": {
        "variant": "tp_notch", "notch_60hz": True,
        "BAS": [["F3", "TP10"], ["F4", "TP9"], ["C3", "TP10"], ["C4", "TP9"], ["O1", "TP10"], ["O2", "TP9"],
                ["EOG1", "TP10"], ["EOG2", "TP10"]],
    },
    "RESP": [], "EKG": [["ECG1", "ECG2"]],
    "EMG": [["ChEMG1", "ChEMG2"], ["LLEG+", "LLEG-"], ["RLEG+", "RLEG-"]],
    "preprocessing": "real-data/prepare.py::resample, unchanged",
    "ruler_primary": "physiology/rulers/cap_nightcentred.json",
    "ruler_secondary": "physiology/rulers/cap_uncentred.json",
}


def main():
    names, xyz = read_positions(POSITIONS)
    keep = [i for i, n in enumerate(names) if canonical(n) not in REFERENCE_B]
    eligible = [names[i] for i in keep]
    w = spherical_weights(xyz[keep], clip=CLIP)
    half = interleaved_halves(xyz[keep])
    region = regions(eligible, xyz[keep])
    with open(POSITIONS, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    out = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "decisions": "docs/physiology-plan/paper2_physiology_decisions.md",
        "branch_a": BRANCH_A,
        "branch_b": {
            "reference": REFERENCE_B,
            "reference_alternative": "average of eligible electrodes",
            "positions_file": os.path.basename(POSITIONS), "positions_sha256": digest,
            "weights_rule": f"spherical Voronoi cell area on a fitted sphere, clipped at {CLIP} x median, sum 1",
            "electrodes": [{"name": n, "weight": round(float(a), 6), "half": int(h), "region": r}
                           for n, a, h, r in zip(eligible, w, half, region)],
        },
    }
    path = os.path.join(HERE, "channel_map.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(path, len(eligible), "electrodes; weight min/median/max",
          round(float(w.min()), 5), round(float(sorted(w)[len(w) // 2]), 5), round(float(w.max()), 5))
    for r in sorted(set(region)):
        print(" ", r, sum(x == r for x in region), round(float(sum(a for a, x in zip(w, region) if x == r)), 3))


if __name__ == "__main__":
    main()
