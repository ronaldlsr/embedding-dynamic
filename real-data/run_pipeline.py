"""Stream Sleep-EDFx and CAP SleepDB from PhysioNet and save SleepFM embeddings per night.

One record at a time: download EDF + scoring, preprocess, embed, save, delete the EDF.
Resumable: records with an existing output file are skipped.

    python run_pipeline.py list                 # build records.csv from the PhysioNet indexes
    python run_pipeline.py run [worker] [n_workers] [dataset ...]
    python run_pipeline.py manifest             # merge per-record logs into manifest.csv

Outputs in $RD_OUT (default /tmp/rd): emb/<record>.npz with
  centre, chunk (n_tok x 512, float16), stage, aphase (per 5-s token), t_start
"""
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

import numpy as np

S3 = "https://physionet-open.s3.amazonaws.com"
OUT = os.environ.get("RD_OUT", "/tmp/rd")
HERE = os.path.dirname(os.path.abspath(__file__))
INDEX = {"edfx_sc": "sleep-edfx/1.0.0/sleep-cassette/",
         "edfx_st": "sleep-edfx/1.0.0/sleep-telemetry/",
         "cap": "capslpdb/1.0.0/"}


def get(url, path, tries=6):
    for k in range(tries):
        r = subprocess.run(["curl", "-sSL", "--retry", "5", "--retry-all-errors", "-o", path, url])
        if r.returncode == 0 and os.path.getsize(path) > 0:
            return
        time.sleep(2 + 3 * k)
    raise RuntimeError(f"download failed: {url}")


def listing(ds):
    for k in range(6):
        try:
            html = urllib.request.urlopen("https://physionet.org/files/" + INDEX[ds], timeout=60).read().decode()
            if len(html) > 1000:
                return html
        except Exception:
            pass
        time.sleep(3 + 3 * k)
    raise RuntimeError("index failed " + ds)


def build_list():
    rows = []
    for ds in ["edfx_sc", "edfx_st"]:
        html = listing(ds)
        psg = sorted(set(re.findall(r'href="((S[CT]\d{4})[A-Z]0-PSG\.edf)"', html)))
        hyp = dict((m[1], m[0]) for m in re.findall(r'href="((S[CT]\d{4})[A-Z]{2}-Hypnogram\.edf)"', html))
        for f, rec in psg:  # telemetry first, then CAP, then cassette (sorted below)
            if rec in hyp:
                rows.append({"record": rec, "dataset": ds, "edf": INDEX[ds] + f, "hyp": INDEX[ds] + hyp[rec]})
    html = listing("cap")
    txt = set(re.findall(r'href="([a-z]+\d+)\.txt"', html))
    for rec in sorted(set(re.findall(r'href="([a-z]+\d+)\.edf"', html))):
        if rec in txt:
            rows.append({"record": rec, "dataset": "cap", "edf": INDEX["cap"] + rec + ".edf",
                         "hyp": INDEX["cap"] + rec + ".txt"})
    order = {"edfx_st": 0, "cap": 1, "edfx_sc": 2}
    rows.sort(key=lambda r: order[r["dataset"]])
    with open(os.path.join(HERE, "records.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "records")


def run(worker=0, n_workers=1, datasets=None):
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    from prepare import load_record
    from embed import load_model, embed_record
    os.makedirs(f"{OUT}/emb", exist_ok=True)
    os.makedirs(f"{OUT}/log", exist_ok=True)
    tmp = f"{OUT}/raw{worker}"
    os.makedirs(tmp, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(HERE, "records.csv"))))
    if datasets:
        rows = [r for r in rows if r["dataset"] in datasets]
    rows = rows[worker::n_workers]
    model = load_model()
    for r in rows:
        rec = r["record"]
        out = f"{OUT}/emb/{rec}.npz"
        if os.path.exists(out):
            continue
        t = time.time()
        try:
            edf = f"{tmp}/{rec}.edf"
            hyp = f"{tmp}/{rec}-hyp" + (".txt" if r["dataset"] == "cap" else ".edf")
            get(f"{S3}/{r['edf']}", edf)
            get(f"{S3}/{r['hyp']}", hyp)
            d = load_record(edf, r["dataset"], hyp)
            centre, chunk = embed_record(model, d["sig"], d["n_tok"])
            np.savez(out + ".part.npz", centre=centre, chunk=chunk, stage=d["stage"].astype(np.int8),
                     aphase=d["aphase"], t_start=d["t_start"])
            os.replace(out + ".part.npz", out)
            log = {"record": rec, "dataset": r["dataset"], "n_tok": d["n_tok"], "hours": d["n_tok"] * 5 / 3600,
                   "start_time": d["start_time"], "t_start": d["t_start"], "seconds": round(time.time() - t, 1),
                   **{f"ch_{m}": ";".join(v) for m, v in d["used"].items()}}
            del d, centre, chunk
        except Exception as ex:
            log = {"record": rec, "dataset": r["dataset"], "error": repr(ex)[:300]}
        for p in (f"{tmp}/{rec}.edf", f"{tmp}/{rec}-hyp.txt", f"{tmp}/{rec}-hyp.edf"):
            if os.path.exists(p):
                os.remove(p)
        json.dump(log, open(f"{OUT}/log/{rec}.json", "w"))
        print(json.dumps(log), flush=True)


def manifest():
    logs = [json.load(open(f"{OUT}/log/{f}")) for f in sorted(os.listdir(f"{OUT}/log"))]
    keys = sorted({k for l in logs for k in l}, key=lambda k: (k not in ("record", "dataset"), k))
    with open(os.path.join(HERE, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(logs)
    print(len(logs), "logged;", sum("error" in l for l in logs), "errors")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        build_list()
    elif cmd == "run":
        a = sys.argv[2:]
        run(int(a[0]) if a else 0, int(a[1]) if len(a) > 1 else 1, a[2:] or None)
    elif cmd == "manifest":
        manifest()
