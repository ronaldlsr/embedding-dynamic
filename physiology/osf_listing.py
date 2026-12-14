"""List the ANPHY-Sleep OSF storage (names, sizes, hashes) without downloading any file.

Writes results/gate0/osf_listing.csv. Nothing is read from the dataset itself.
"""
import csv
import datetime as dt
import json
import os
import re
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "gate0")
API = "https://api.osf.io/v2/nodes/r26fh/files/osfstorage/?page%5Bsize%5D=100"
PARTICIPANT = re.compile(r"^(EPCTL\d{2})(?:-\d{4})?\.zip$")


def fetch():
    rows, url = [], API
    while url:
        with urllib.request.urlopen(url, timeout=60) as r:
            page = json.load(r)
        for x in page["data"]:
            a = x["attributes"]
            m = PARTICIPANT.match(a["name"])
            h = (a.get("extra") or {}).get("hashes", {})
            rows.append({"name": a["name"], "participant": m.group(1) if m else "", "kind": a["kind"],
                         "bytes": a.get("size") or 0, "sha256": h.get("sha256", ""), "md5": h.get("md5", ""),
                         "date_modified": a.get("date_modified", ""), "download": x["links"].get("download", "")})
        url = page["links"].get("next")
    return sorted(rows, key=lambda r: (r["participant"] == "", r["participant"], r["name"]))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = fetch()
    path = os.path.join(OUT, "osf_listing.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = sum(1 for r in rows if r["participant"])
    gb = sum(r["bytes"] for r in rows) / 1e9
    print(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}: {len(rows)} files, "
          f"{n} participant archives, {gb:.1f} GB -> {path}")
