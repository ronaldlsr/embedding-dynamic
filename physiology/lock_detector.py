"""Lock the Branch B specification and tables (Gate 1 criterion e). Run once, by decision.

    python lock_detector.py

Writes results/gate1/detector_spec.lock.json: the parameters, the SHA-256 of the code that produces
the Branch B tables and of every development table. From then on common.require_detector_lock lets
the learned readouts be joined, and stops if any of those files has changed. Refuses to overwrite.
"""
import dataclasses
import datetime
import json
import os
import sys

import build_table as bt
import common
import targets
from detect import CANDIDATE, FS, LOWPASS

CODE = ["src/physiology/spectral.py", "src/physiology/slow_waves.py", "src/physiology/events.py",
        "src/physiology/weights.py", "src/physiology/reference.py", "src/physiology/artifacts.py",
        "src/physiology/reliability.py", "src/data/anphy.py", "src/data/edf_segments.py",
        "physiology/channel_map.json", "physiology/detect.py", "physiology/build_table.py",
        "physiology/secondary_targets.py", "physiology/targets.py", "physiology/analysis.py"]


def main():
    if os.path.exists(common.DETECTOR_LOCK):
        sys.exit("refused: the lock exists")
    dev = common.development()
    lock = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "decision": "docs/physiology-plan/paper2_physiology_decisions.md, entries of 14 December 2026",
        "specification": "physiology/results/gate1/detector_spec.md",
        "reference": "tp",
        "primary_target": "ap_power_s in targets.csv",
        "secondary_targets": ["density_s", "q_w"],
        "sample_rate_hz": FS, "lowpass_hz": LOWPASS,
        "detector": dataclasses.asdict(bt.SPEC), "candidate_detector": dataclasses.asdict(CANDIDATE),
        "artifact_rule": dataclasses.asdict(bt.RULE),
        "min_valid_weight": bt.MIN_VALID_WEIGHT, "min_members": bt.MIN_MEMBERS,
        "half_window_epochs": targets.HALF,
        "code_sha256": {rel: common.sha256(os.path.join(common.REPO, rel)) for rel in CODE},
        "epoch_table_sha256": {p: common.sha256(os.path.join(common.branch_b_dir(p), "epochs.csv")) for p in dev},
        "targets_sha256": {p: common.sha256(os.path.join(common.branch_b_dir(p), "targets.csv")) for p in dev},
    }
    with open(common.DETECTOR_LOCK, "w") as f:
        json.dump(lock, f, indent=1)
    print(common.DETECTOR_LOCK, lock["written_utc"])


if __name__ == "__main__":
    main()
