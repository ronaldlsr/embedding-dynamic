"""Paths, the development list and the guards shared by the physiology scripts."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CACHE = os.environ.get("PHYSIO_CACHE", "/home/ronald/research/cache/physiology")
ANPHY = os.environ.get("ANPHY_ROOT", os.path.join(REPO, "..", "data", "osf.io", "r26fh"))
GATE0 = os.path.join(HERE, "results", "gate0")
GATE1 = os.path.join(HERE, "results", "gate1")
FIGURES = os.path.join(HERE, "figures")
DETECTOR_LOCK = os.path.join(GATE1, "detector_spec.lock.json")
EVALUATION_LOCK = os.path.join(GATE1, "evaluation_release.lock.json")
EPOCH_S = 30.0


def split():
    with open(os.path.join(GATE0, "split.json")) as f:
        return json.load(f)


def development():
    return list(split()["development"])


def participants(requested):
    """The participants a script may process: development only, until the evaluation is released.

    The release file is written by the investigator's decision after the analysis plan is locked
    (Gate 1). No script in this folder creates it.
    """
    dev = development()
    asked = list(requested) or dev
    outside = [p for p in asked if p not in dev]
    if outside and not os.path.exists(EVALUATION_LOCK):
        sys.exit(f"refused: {outside} are not development participants and {os.path.basename(EVALUATION_LOCK)} "
                 "does not exist")
    return asked


def channel_map():
    with open(os.path.join(HERE, "channel_map.json")) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def branch_b_dir(participant, reference="tp"):
    return os.path.join(CACHE, "branch_b", reference, participant)


def require_detector_lock():
    """Stop unless the detector specification is locked and the Branch B tables are the locked ones.

    Called by every script that puts a learned readout next to a slow-wave quantity.
    """
    if not os.path.exists(DETECTOR_LOCK):
        sys.exit("refused: the detector specification is not locked (results/gate1/detector_spec.lock.json)")
    with open(DETECTOR_LOCK) as f:
        lock = json.load(f)
    for rel, digest in lock["code_sha256"].items():
        if sha256(os.path.join(REPO, rel)) != digest:
            sys.exit(f"refused: {rel} changed after the detector specification was locked")
    for p, digest in lock["epoch_table_sha256"].items():
        if sha256(os.path.join(branch_b_dir(p, lock["reference"]), "epochs.csv")) != digest:
            sys.exit(f"refused: the epoch table of {p} is not the locked one")
    for p, digest in lock.get("targets_sha256", {}).items():
        if sha256(os.path.join(branch_b_dir(p, lock["reference"]), "targets.csv")) != digest:
            sys.exit(f"refused: the target table of {p} is not the locked one")
    return lock
