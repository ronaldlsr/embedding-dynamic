"""Level 2: compose cross-modality ablation records without re-encoding.

SleepFM-Clinical encodes BAS (dims 0:128) and EMG (dims 384:512) independently,
so swapping the 128-d embedding blocks between already-encoded records with the
same source night is exact.

Groups created for xx = 00..07 where the required source embeddings exist:
  - ONEBAS_xx:   BAS from S1_xx, EMG from CONST_{xx%4} (same source night)
  - ONEEMG_xx:   BAS from CONST_{xx%4}, EMG from S1_xx (same source night)
  - NOSHARED_xx: BAS from S1_xx, EMG from a different S1 record with the same
                 source night (stores x from BAS and x_emg from EMG)

Writes:
  - $L2_OUT/emb/<record>.npz
  - level2/manifest_composed.csv (and a copy at $L2_OUT/emb/manifest_composed.csv)
"""
import csv
import os
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("L2_OUT", "/tmp/l2")
EMB = os.path.join(OUT, "emb")
SYS_COLS = ["kind", "seed", "level_name", "level", "dt", "a", "b", "d0", "d1", "d2", "lam", "s"]


def load_manifest():
    with open(os.path.join(HERE, "manifest.csv"), newline="") as f:
        return {r["record"]: r for r in csv.DictReader(f)}


def emb_path(rec):
    return os.path.join(EMB, f"{rec}.npz")


def write_npz(name, centre, x, jumps, x_emg=None):
    out = emb_path(name)
    tmp = out + ".part.npz"
    payload = dict(
        centre=centre.astype(np.float16),
        x=x.astype(np.float32),
        jumps=jumps.astype(np.int32),
    )
    if x_emg is not None:
        payload["x_emg"] = x_emg.astype(np.float32)
    np.savez(tmp, **payload)
    os.replace(tmp, out)


def compose():
    man = load_manifest()
    avail_s1 = [f"S1_{i:02d}" for i in range(12) if os.path.exists(emb_path(f"S1_{i:02d}"))]
    avail_const = [f"CONST_{i:02d}" for i in range(4) if os.path.exists(emb_path(f"CONST_{i:02d}"))]
    const_by_src = {man[r]["source"]: r for r in avail_const}
    s1_by_src = {}
    for r in avail_s1:
        s1_by_src.setdefault(man[r]["source"], []).append(r)

    rows = []
    created = 0

    for i in range(8):
        s1_rec = f"S1_{i:02d}"
        if not os.path.exists(emb_path(s1_rec)):
            continue
        src = man[s1_rec]["source"]
        d_s1 = np.load(emb_path(s1_rec))

        # ONEBAS_xx and ONEEMG_xx
        if src in const_by_src:
            c_rec = const_by_src[src]
            d_c = np.load(emb_path(c_rec))

            # ONEBAS_xx: BAS from S1_xx, EMG from CONST_yy
            c_ob = d_s1["centre"].copy()
            c_ob[:, 384:512] = d_c["centre"][:, 384:512]
            name_ob = f"ONEBAS_{i:02d}"
            write_npz(name_ob, c_ob, d_s1["x"], d_s1["jumps"])
            rows.append(dict(
                record=name_ob, group="ONEBAS", bas_record=s1_rec, emg_record=c_rec, source=src,
                **{k: man[s1_rec][k] for k in SYS_COLS},
            ))
            created += 1

            # ONEEMG_xx: BAS from CONST_yy, EMG from S1_xx (x is the active S1_xx hidden state)
            c_oe = d_c["centre"].copy()
            c_oe[:, 384:512] = d_s1["centre"][:, 384:512]
            name_oe = f"ONEEMG_{i:02d}"
            write_npz(name_oe, c_oe, d_s1["x"], d_s1["jumps"])
            rows.append(dict(
                record=name_oe, group="ONEEMG", bas_record=c_rec, emg_record=s1_rec, source=src,
                **{k: man[c_rec][k] for k in SYS_COLS},
            ))
            created += 1

        # NOSHARED_xx: BAS from S1_xx, EMG from a different S1 record with same source night
        others = [r for r in s1_by_src.get(src, []) if r != s1_rec]
        if others:
            pref = f"S1_{(i + 4) % 8:02d}"
            other = pref if pref in others else others[0]
            d_other = np.load(emb_path(other))
            c_ns = d_s1["centre"].copy()
            c_ns[:, 384:512] = d_other["centre"][:, 384:512]
            name_ns = f"NOSHARED_{i:02d}"
            write_npz(name_ns, c_ns, d_s1["x"], d_s1["jumps"], x_emg=d_other["x"])
            rows.append(dict(
                record=name_ns, group="NOSHARED", bas_record=s1_rec, emg_record=other, source=src,
                **{k: man[s1_rec][k] for k in SYS_COLS},
            ))
            created += 1

    out_csv = os.path.join(HERE, "manifest_composed.csv")
    fieldnames = ["record", "group", "bas_record", "emg_record", "source"] + SYS_COLS
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    if os.path.isdir(EMB):
        shutil.copyfile(out_csv, os.path.join(EMB, "manifest_composed.csv"))
    print(f"Composed {created} records -> {out_csv} (avail S1: {len(avail_s1)}, CONST: {len(avail_const)})")


if __name__ == "__main__":
    compose()
