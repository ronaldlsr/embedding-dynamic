"""Download ANPHY-Sleep files from OSF into $ANPHY_ROOT and verify them against the OSF SHA-256.

Usage:  python fetch.py shared            the five small shared files
        python fetch.py development       archives of the development participants in results/gate0/split.json
        python fetch.py EPCTL14 ...       named participants (refused if not in the development list)

Evaluation participants are never downloaded by this script. Verified files are made read-only.
Interrupted downloads resume from the .part file.
"""
import csv
import hashlib
import http.client
import json
import os
import stat
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
GATE0 = os.path.join(HERE, "results", "gate0")
ROOT = os.environ.get("ANPHY_ROOT", os.path.abspath(os.path.join(HERE, "..", "..", "data", "osf.io", "r26fh")))
STALL_S = 45   # a read with no data for this long is treated as a stall
RETRIES = 50


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download(row):
    dst = os.path.join(ROOT, row["name"])
    if os.path.exists(dst):
        ok = sha256(dst) == row["sha256"]
        print(f"{row['name']}: present, sha256 {'matches' if ok else 'DOES NOT MATCH'}", flush=True)
        return ok
    part, size = dst + ".part", int(row["bytes"])
    t0, got = time.time(), 0
    for attempt in range(1, RETRIES + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have >= size:
            break
        try:
            req = urllib.request.Request(row["download"], headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=STALL_S) as r:
                with open(part, "ab" if have and r.status == 206 else "wb") as f:
                    for b in iter(lambda: r.read(1 << 20), b""):
                        f.write(b)
                        got += len(b)
        except (OSError, http.client.HTTPException) as exc:  # stalls, resets, HTTP errors: resume from the .part file
            print(f"{row['name']}: attempt {attempt} interrupted at {os.path.getsize(part) / 1e6:.0f} MB "
                  f"({type(exc).__name__}: {exc}); resuming", flush=True)
            time.sleep(5)
    dt_ = max(time.time() - t0, 1e-9)
    print(f"{row['name']}: {got / 1e6:.0f} MB in {dt_:.0f} s ({got / 1e6 / dt_:.1f} MB/s)", flush=True)
    if not os.path.exists(part) or os.path.getsize(part) != size or sha256(part) != row["sha256"]:
        print(f"{row['name']}: size or sha256 mismatch; kept as {part}", flush=True)
        return False
    os.rename(part, dst)
    os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"{row['name']}: verified", flush=True)
    return True


if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    with open(os.path.join(GATE0, "osf_listing.csv")) as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(GATE0, "split.json")) as f:
        dev = json.load(f)["development"]
    args = sys.argv[1:]
    if args == ["shared"]:
        todo = [r for r in rows if not r["participant"]]
    else:
        want = dev if args == ["development"] else args
        bad = [p for p in want if p not in dev]
        if bad:
            sys.exit(f"not development participants, refused: {bad}")
        todo = [r for p in want for r in rows if r["participant"] == p]
    results = [download(r) for r in todo]
    sys.exit(0 if all(results) else 1)
