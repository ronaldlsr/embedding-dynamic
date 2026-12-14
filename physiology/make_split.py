"""Fix the participant order for ANPHY-Sleep before any signal or annotation is opened.

Input: results/gate0/osf_listing.csv (archive names only).
Rule: sort participant identifiers; order them by SHA-256 of "<SEED>:<identifier>". The first
N_DEV identifiers in that order are development participants; the rest are evaluation participants.
The rule uses no property of the data. The script refuses to overwrite an existing split.
"""
import csv
import datetime as dt
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "gate0")
SEED = "anphy-physiology-2026-12-14"
N_DEV = 6


def order(ids, seed=SEED):
    return sorted(sorted(ids), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())


if __name__ == "__main__":
    path = os.path.join(OUT, "split.json")
    if os.path.exists(path):
        sys.exit(f"{path} exists; the split is fixed and is not regenerated")
    with open(os.path.join(OUT, "osf_listing.csv")) as f:
        ids = sorted({r["participant"] for r in csv.DictReader(f) if r["participant"]})
    o = order(ids)
    split = {
        "written_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": "results/gate0/osf_listing.csv (archive names only; no signal or annotation opened)",
        "rule": "sort identifiers; order by sha256('<seed>:<identifier>'); first n_development are development",
        "seed": SEED,
        "n_participants": len(ids),
        "n_development": N_DEV,
        "status": "order fixed; n_development = 6 is the recommended default and awaits investigator confirmation "
                  "(open question Q9). It may be raised, never lowered below the number of participants already opened.",
        "order": o,
        "development": o[:N_DEV],
        "evaluation": o[N_DEV:],
    }
    with open(path, "w") as f:
        json.dump(split, f, indent=1)
    print(json.dumps(split, indent=1))
