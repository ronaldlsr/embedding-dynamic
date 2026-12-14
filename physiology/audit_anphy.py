"""Gate 0 file audit of the ANPHY-Sleep development participants.

Reads only participants listed under "development" in results/gate0/split.json. No embedding
quantity is involved. Outputs (results/gate0/):

  manifest.csv            every local file: bytes, SHA-256, and the OSF SHA-256 where OSF lists one
  recordings.csv          one row per participant: format, timeline, staging checks, reference check
  header_audit.csv        one row per signal
  annotations.csv         annotations stored in the EDF (time-keeping entries removed)
  staging_runs.csv        the staging file as runs of equal labels
  channel_spot_check.csv  per-signal statistics on 20 windows of 30 s spread over the scored night
  stage_alignment.csv     separation of slow-wave power by stage as the staging is shifted against the signal

Usage: python audit_anphy.py [manifest] [audit]     (default: both)
"""
import csv
import hashlib
import itertools
import json
import os
import re
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "real-data"))
from prepare import resample  # noqa: E402  (existing Branch A filter: low-pass 64 Hz, 128 Hz, z-score)
from src.data.edf_segments import (contiguous_segments, read_annotations, read_record_onsets,  # noqa: E402
                                   read_signal_digital, to_physical)
from src.data.sleep_edf import read_edf_header  # noqa: E402

GATE0 = os.path.join(HERE, "results", "gate0")
ROOT = os.environ.get("ANPHY_ROOT", os.path.abspath(os.path.join(HERE, "..", "..", "data", "osf.io", "r26fh")))
EPOCH_S = 30
STAGES = ["W", "N1", "N2", "N3", "R"]
N_WINDOWS, WINDOW_S = 20, 30
SHIFTS = np.arange(-300, 301, 5)          # seconds; staging zero placed at this EDF time
BANDS = {"0.5-4": (0.5, 4), "8-12": (8, 12), "20-40": (20, 40), "59-61": (59, 61),
         "55-58+62-65": None, "100-200": (100, 200), "300-450": (300, 450)}


def write_csv(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(GATE0, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {name}: {len(rows)} rows", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    with open(os.path.join(GATE0, "osf_listing.csv")) as f:
        osf = {r["name"]: r for r in csv.DictReader(f)}
    rows = []
    for d, _, files in sorted(os.walk(ROOT)):
        for name in sorted(files):
            if name.endswith(".part"):
                continue
            path = os.path.join(d, name)
            rel = os.path.relpath(path, ROOT)
            digest = sha256(path)
            o = osf.get(rel)
            rows.append({"path": rel, "participant": rel[:7] if rel.startswith("EPCTL") else "",
                         "bytes": os.path.getsize(path), "sha256": digest,
                         "osf_sha256_match": "" if o is None else str(digest == o["sha256"])})
            print(f"hashed {rel}", flush=True)
    write_csv("manifest.csv", rows)


def read_staging(path):
    with open(path, encoding="latin-1") as f:
        rows = [line.split("\t") for line in f.read().splitlines() if line.strip()]
    return [r[0].strip() for r in rows], np.array([float(r[1]) for r in rows]), np.array([float(r[2]) for r in rows])


def participant_table():
    with open(os.path.join(ROOT, "Details information for healthy subjects.csv"), encoding="utf-8-sig") as f:
        return {r["Subjects ID"].strip(): {k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)}


def positions():
    with open(os.path.join(ROOT, "Co-registered average positions.pos")) as f:
        return [line.split()[1] for line in f.read().splitlines()[1:] if line.strip()]


PAIRS = [("CHEMG1", "CHEMG2"), ("RLEG+", "RLEG-"), ("LLEG+", "LLEG-"), ("ECG1", "ECG2"), ("EOG1", "EOG2")]


def line_fraction(x, fs=1000):
    """Share of the variance of x that lies within 59-61 Hz (0.25 Hz resolution)."""
    f, p = welch(x - x.mean(), fs=fs, nperseg=4 * fs)
    return float(2.0 * p[(f >= 59) & (f <= 61)].mean() / max(x.var(), 1e-12))


def canon(label):
    """Canonical signal name: upper case, without the '-Ref' suffix that some exports append."""
    return re.sub(r"-REF$", "", label.strip().upper())


def eta2(values, labels):
    ok = np.isfinite(values) & (labels >= 0)
    v, g = values[ok], labels[ok]
    total = ((v - v.mean()) ** 2).sum()
    between = sum((g == k).sum() * (v[g == k].mean() - v.mean()) ** 2 for k in np.unique(g))
    return between / total if total > 0 else np.nan


def audit_one(pid, table, pos_labels):
    edf = os.path.join(ROOT, pid, f"{pid}.edf")
    h = read_edf_header(edf)
    idx = {canon(s.label): s.index for s in h.signals}
    onsets = read_record_onsets(edf, h)
    segs = contiguous_segments(onsets, h.record_duration)
    duration = h.n_records * h.record_duration
    eeg = [s for s in h.signals if canon(s.label) in {p.upper() for p in pos_labels}]
    other = [s.label for s in h.signals if s not in eeg and s.label != "EDF Annotations"]
    rec = {"participant": pid, "edf_bytes": h.file_size, "bytes_match_header": h.file_size == h.expected_file_size,
           "format_field": h.reserved, "exporter": h.recording_field.split()[-1], "start_date": h.start_date_field,
           "start_time": h.start_time_field, "n_records": h.n_records, "record_s": h.record_duration,
           "duration_s": duration, "n_segments": len(segs), "first_onset_s": onsets[0],
           "n_signals": h.n_signals, "n_eeg_with_position": len(eeg),
           "labels_with_ref_suffix": sum(s.label.upper().endswith("-REF") for s in h.signals),
           "canonical_labels_sha1": hashlib.sha1(" ".join(canon(s.label) for s in h.signals).encode()).hexdigest()[:10],
           "positions_missing_in_edf": " ".join(p for p in pos_labels if p.upper() not in idx),
           "other_signals": " ".join(other),
           "rates_hz": " ".join(sorted({f"{s.samples_per_record / h.record_duration:g}" for s in h.signals[:-1]})),
           "prefilter_fields_filled": sum(bool(s.prefiltering) for s in h.signals)}
    header_rows = [{"participant": pid, "index": s.index, "label": s.label, "canonical": canon(s.label), "unit": s.physical_dimension,
                    "physical_min": s.physical_min, "physical_max": s.physical_max, "digital_min": s.digital_min,
                    "digital_max": s.digital_max, "prefilter": s.prefiltering, "transducer": s.transducer,
                    "rate_hz": s.samples_per_record / h.record_duration,
                    "has_position": s in eeg} for s in h.signals]
    seg_note = "; ".join(f"[{s.onset:g}, {s.end:g})" for s in segs[:20])
    rec["segments"] = seg_note

    # annotations stored in the EDF; the exporter repeats each onset as a text entry "+<seconds>"
    ann = [a for a in read_annotations(edf, h) if not a[2].startswith("+")]
    ann_rows = [{"participant": pid, "onset_s": round(a[0], 3), "duration_s": a[1], "text": a[2]} for a in ann]
    lights = {t.lower(): o for o, _, t in ann if t.lower() in ("light off", "light on", "lights off", "lights on")}
    rec["ann_light_off_s"] = next((round(o, 1) for t, o in lights.items() if "off" in t), "")
    rec["ann_light_on_s"] = next((round(o, 1) for t, o in lights.items() if "on" in t and "off" not in t), "")

    # staging file
    lab, on, du = read_staging(os.path.join(ROOT, pid, f"{pid}.txt"))
    runs, t = [], 0
    for k, g in itertools.groupby(lab):
        n = len(list(g))
        runs.append({"participant": pid, "label": k, "onset_s": on[t], "epochs": n})
        t += n
    scored = [i for i, k in enumerate(lab) if k != "L"]
    rec.update({"staging_epochs": len(lab), "staging_labels": " ".join(sorted(set(lab))),
                "staging_on_30s_grid": bool(np.all(du == EPOCH_S) and np.all(np.diff(on) == EPOCH_S) and on[0] == 0),
                "staging_end_s": on[-1] + du[-1], "staging_end_minus_edf_s": on[-1] + du[-1] - duration,
                "first_scored_s": on[scored[0]], "last_scored_end_s": on[scored[-1]] + EPOCH_S,
                "epochs_beyond_edf": int(np.sum(on + du > duration))})
    row = table.get(pid, {})
    for k, col in (("N1", "N1 (min)"), ("N2", "N2 (min)"), ("N3", "N3(min)"), ("R", "R(min)")):
        rec[f"{k}_min_file"] = lab.count(k) / 2
        rec[f"{k}_min_table"] = row.get(col, "")
    rec["W_min_file"] = lab.count("W") / 2
    rec["trt_min_file"] = len(scored) / 2
    rec["trt_min_table"] = row.get("TRT", "")
    rec["minutes_match_table"] = all(abs(rec[f"{k}_min_file"] - float(rec[f"{k}_min_table"])) < 0.26
                                     for k in ("N1", "N2", "N3", "R")) if row else ""

    # spot check: 20 windows of 30 s between first and last scored epoch, all signals
    t0, t1 = rec["first_scored_s"], min(rec["last_scored_end_s"], duration) - WINDOW_S
    starts = np.linspace(t0, t1, N_WINDOWS).astype(int)
    n_sig = h.n_signals - 1
    sd = np.empty((N_WINDOWS, n_sig)); rail = np.empty((N_WINDOWS, n_sig)); mean = np.empty((N_WINDOWS, n_sig))
    psd = {b: np.empty((N_WINDOWS, n_sig)) for b in BANDS}
    c34, pair_r, chin_line, after = [], {p: [] for p in PAIRS}, [], []
    for w, s in enumerate(starts):
        block = {}
        for i in range(n_sig):
            d = read_signal_digital(edf, h, i, int(s), int(s) + WINDOW_S)
            x = to_physical(d, h, i)
            block[i] = x
            sd[w, i], mean[w, i] = x.std(), x.mean()
            rail[w, i] = np.mean((d <= h.signals[i].digital_min) | (d >= h.signals[i].digital_max))
            f, p = welch(x - x.mean(), fs=1000, nperseg=4000)
            for b, lim in BANDS.items():
                if lim is None:
                    m = ((f >= 55) & (f <= 58)) | ((f >= 62) & (f <= 65))
                else:
                    m = (f >= lim[0]) & (f <= lim[1])
                psd[b][w, i] = p[m].mean()
        if "C3" in idx and "C4" in idx:
            a, b = block[idx["C3"]], block[idx["C4"]]
            c34.append(((a + b).std() / max(a.std(), 1e-12), np.corrcoef(a, b)[0, 1]))
        for p in PAIRS:
            if p[0] in idx and p[1] in idx:
                pair_r[p].append(np.corrcoef(block[idx[p[0]]], block[idx[p[1]]])[0, 1])
        if "CHEMG1" in idx and "CHEMG2" in idx:
            chin = block[idx["CHEMG1"]] - block[idx["CHEMG2"]]
            chin_line.append((line_fraction(chin), line_fraction(resample(chin, 1000).astype(float), fs=128)))
        after.append([line_fraction(resample(block[s_.index], 1000).astype(float), fs=128) for s_ in eeg])
    line_frac = 2.0 * psd["59-61"] / np.maximum(sd ** 2, 1e-12)     # share of window variance within 59-61 Hz
    spot = []
    for i in range(n_sig):
        s = h.signals[i]
        spot.append({"participant": pid, "label": s.label, "unit": s.physical_dimension,
                     "median_sd": round(float(np.median(sd[:, i])), 2), "max_sd": round(float(sd[:, i].max()), 1),
                     "median_abs_mean": round(float(np.median(np.abs(mean[:, i]))), 1),
                     "windows_flat": int((sd[:, i] < 0.5).sum()), "windows_railed": int((rail[:, i] > 0.001).sum()),
                     "line_ratio_60hz": round(float(np.median(psd["59-61"][:, i] / psd["55-58+62-65"][:, i])), 1),
                     "line_share_of_variance": round(float(np.median(line_frac[:, i])), 4),
                     **{f"psd_{b}": float(f"{np.median(psd[b][:, i]):.3g}") for b in BANDS if b != "55-58+62-65"}})
    eeg_i = [s.index for s in eeg]
    rec.update({"c3_plus_c4_sd_over_c3_sd": round(float(np.median([c[0] for c in c34])), 4) if c34 else "",
                "c3_c4_correlation": round(float(np.median([c[1] for c in c34])), 4) if c34 else "",
                "eeg_median_sd_uv": round(float(np.median(sd[:, eeg_i])), 1),
                "eeg_channels_flat_in_any_window": int(((sd[:, eeg_i] < 0.5).sum(0) > 0).sum()),
                "eeg_channels_railed_in_any_window": int(((rail[:, eeg_i] > 0.001).sum(0) > 0).sum()),
                "eeg_channels_sd_over_3x_night_median": int((np.median(sd[:, eeg_i], 0)
                                                             > 3 * np.median(sd[:, eeg_i])).sum()),
                "eeg_line_ratio_60hz_median": round(float(np.median(psd["59-61"][:, eeg_i] / psd["55-58+62-65"][:, eeg_i])), 1),
                "eeg_psd_300_450_over_100_200": float(f"{np.median(psd['300-450'][:, eeg_i] / psd['100-200'][:, eeg_i]):.3g}"),
                "eeg_line_share_of_variance_median": round(float(np.median(line_frac[:, eeg_i])), 4),
                "eeg_line_share_of_variance_p90": round(float(np.quantile(np.median(line_frac[:, eeg_i], 0), 0.9)), 4),
                "eeg_line_share_after_prepare_resample_median": round(float(np.median(after)), 4),
                "eeg_line_share_after_prepare_resample_p90": round(float(np.quantile(np.median(after, 0), 0.9)), 4),
                "chin_bipolar_line_share_of_variance": round(float(np.median([c[0] for c in chin_line])), 4) if chin_line else "",
                "chin_bipolar_line_share_after_prepare_resample": round(float(np.median([c[1] for c in chin_line])), 4) if chin_line else "",
                **{f"r_{a}_{b}": round(float(np.median(v)), 4) if v else "" for (a, b), v in pair_r.items()}})

    # reader cross-check against MNE on one 30 s stretch, five EEG signals
    import mne
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="ERROR")
    s0 = int(starts[N_WINDOWS // 2])
    names = [h.signals[i].label for i in eeg_i[:5]]
    theirs = raw.get_data(picks=names, start=s0 * 1000, stop=(s0 + WINDOW_S) * 1000) * 1e6
    ours = np.stack([to_physical(read_signal_digital(edf, h, i, s0, s0 + WINDOW_S), h, i) for i in eeg_i[:5]])
    rec["mne_crosscheck_max_abs_diff_uv"] = float(f"{np.abs(theirs - ours).max():.3g}")
    rec["mne_n_times_equals_ours"] = bool(raw.n_times == int(duration * 1000))
    del raw

    # stage alignment: 0.5-4 Hz power of Fz - Pz (the stored reference cancels) in 5 s bins against the staging
    x = np.zeros(int(duration * 1000))
    for name, sign in (("FZ", 1.0), ("PZ", -1.0)):
        x += sign * to_physical(read_signal_digital(edf, h, idx[name], 0, h.n_records), h, idx[name])
    x = x.reshape(-1, 10).mean(1)                                    # 100 Hz
    code = np.array([STAGES.index(k) if k in STAGES else -1 for k in lab])
    align, summary = alignment_scan(x, code)
    for r in align:
        r["participant"] = pid
    rec.update(summary)
    return rec, header_rows, ann_rows, runs, spot, align


def alignment_scan(x100, code):
    """Separation (eta squared) of log 0.5-4 Hz power by stage, in 5 s bins, as the staging is shifted.

    x100: one EEG derivation at 100 Hz from the file start. code: stage index per 30 s epoch from the
    staging start (-1 = not scored). shift_s is the signal time at which the staging is assumed to start.
    """
    x = sosfiltfilt(butter(4, [0.5, 4], btype="band", fs=100, output="sos"), x100)
    nb = len(x) // 500
    logp = np.log10(np.maximum((x[: nb * 500].reshape(nb, 500) ** 2).mean(1), 1e-12))
    tb = np.arange(nb) * 5.0

    def labels(shift):
        e = np.floor((tb - shift) / EPOCH_S).astype(int)
        return np.where((e >= 0) & (e < len(code)), code[np.clip(e, 0, len(code) - 1)], -1)

    align = [{"shift_s": int(s), "eta2": round(float(eta2(logp, labels(s))), 5)} for s in SHIFTS]
    best = max(align, key=lambda r: r["eta2"])
    g = labels(0)
    summary = {f"log10_swa_median_{name}": round(float(np.median(logp[g == k])), 3) if np.any(g == k) else ""
               for k, name in enumerate(STAGES)}
    summary.update({"align_eta2_at_0": next(r["eta2"] for r in align if r["shift_s"] == 0),
                    "align_best_shift_s": best["shift_s"], "align_eta2_best": best["eta2"],
                    "align_shifts_within_1pct_of_best": " ".join(
                        str(r["shift_s"]) for r in align if r["eta2"] >= 0.99 * best["eta2"])})
    return align, summary


def audit():
    with open(os.path.join(GATE0, "split.json")) as f:
        dev = json.load(f)["development"]
    table, pos_labels = participant_table(), positions()
    out = [[] for _ in range(6)]
    for pid in dev:
        if not os.path.exists(os.path.join(ROOT, pid, f"{pid}.edf")):
            print(f"{pid}: not extracted, skipped", flush=True)
            continue
        for acc, part in zip(out, audit_one(pid, table, pos_labels)):
            acc.extend(part if isinstance(part, list) else [part])
        print(f"{pid}: audited", flush=True)
    for name, rows in zip(["recordings.csv", "header_audit.csv", "annotations.csv", "staging_runs.csv",
                           "channel_spot_check.csv", "stage_alignment.csv"], out):
        write_csv(name, rows)


if __name__ == "__main__":
    what = sys.argv[1:] or ["manifest", "audit"]
    os.makedirs(GATE0, exist_ok=True)
    if "audit" in what:
        audit()
    if "manifest" in what:
        manifest()
