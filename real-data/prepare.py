"""Read one PSG record, crop it to the scored night and resample it as SleepFM expects.

Preprocessing follows sleepfm/preprocessing/preprocessing.py:
4th-order Butterworth low-pass at 64 Hz when the native rate is above 128 Hz,
linear interpolation to 128 Hz, z-score per channel over the cropped record,
storage as float16. Stages are expanded to one label per 5-s token.
"""
import datetime as dt
import numpy as np
import pyedflib
from scipy.signal import butter, filtfilt

from channel_map import MODALITIES, select_channels

FS = 128
TOKEN_S = 5
EPOCH_S = 30
STAGE_CODE = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "MT": 5, "?": -1}

EDFX_STAGE = {"Sleep stage W": "W", "Sleep stage 1": "N1", "Sleep stage 2": "N2",
              "Sleep stage 3": "N3", "Sleep stage 4": "N3", "Sleep stage R": "R",
              "Movement time": "MT", "Sleep stage ?": "?"}
CAP_STAGE = {"SLEEP-S0": "W", "SLEEP-S1": "N1", "SLEEP-S2": "N2", "SLEEP-S3": "N3",
             "SLEEP-S4": "N3", "SLEEP-REM": "R", "SLEEP-MT": "MT", "SLEEP-UNSCORED": "?"}


def epochs_edfx(hyp_path):
    """Return (stage per 30-s epoch from t = 0, as codes)."""
    import mne
    a = mne.read_annotations(hyp_path)
    n = int(round((a.onset[-1] + a.duration[-1]) / EPOCH_S))
    st = np.full(n, -1, int)
    for on, du, de in zip(a.onset, a.duration, a.description):
        i0, i1 = int(round(on / EPOCH_S)), int(round((on + du) / EPOCH_S))
        st[i0:i1] = STAGE_CODE[EDFX_STAGE.get(de, "?")]
    return st, 0.0


def epochs_cap(txt_path, edf_start):
    """Return (stage per 30-s epoch from the first scored epoch, offset of that epoch in s, A-phase list)."""
    rows = []
    with open(txt_path, encoding="latin1") as f:
        lines = f.read().splitlines()
    head = next(i for i, l in enumerate(lines) if l.startswith("Sleep Stage"))
    cols = lines[head].split("\t")
    it, ie, idu = cols.index("Time [hh:mm:ss]"), cols.index("Event"), cols.index("Duration [s]")
    for l in lines[head + 1:]:
        p = l.split("\t")
        if len(p) <= max(it, ie, idu) or not p[it].strip():
            continue
        t = dt.datetime.strptime(p[it].strip().replace(".", ":"), "%H:%M:%S").time()
        sec = (dt.datetime.combine(edf_start.date(), t) - edf_start).total_seconds()
        if sec < -6 * 3600:
            sec += 86400
        rows.append((sec, p[ie].strip(), float(p[idu])))
    stages = [(s, CAP_STAGE[e]) for s, e, d in rows if e in CAP_STAGE]
    aph = [(s, d, e) for s, e, d in rows if e.startswith("MCAP-A")]
    t0 = stages[0][0]
    n = int(round((stages[-1][0] - t0) / EPOCH_S)) + 1
    st = np.full(n, -1, int)
    for s, lab in stages:
        st[int(round((s - t0) / EPOCH_S))] = STAGE_CODE[lab]
    return st, t0, aph


def crop_edfx_cassette(st):
    """Sleep-EDFx cassette records span about 22 h; keep 30 min before first sleep to 30 min after last."""
    sleep = np.where(np.isin(st, [1, 2, 3, 4]))[0]
    return max(sleep[0] - 60, 0), min(sleep[-1] + 61, len(st))


def resample(x, fs_in):
    if fs_in > FS:
        b, a = butter(4, (FS / 2) / (fs_in / 2), btype="low")
        x = filtfilt(b, a, x)
    dur = len(x) / fs_in
    t_in = np.linspace(0, dur, len(x), endpoint=False)
    t_out = np.linspace(0, dur, int(dur * FS), endpoint=False)
    y = np.interp(t_out, t_in, x)
    s = y.std()
    y = (y - y.mean()) / s if s > 0 else y - y.mean()
    return y.astype(np.float16)


def load_record(edf_path, dataset, hyp_path):
    """Return dict with per-modality arrays (C, n_tokens*640), stages per token, labels used."""
    e = pyedflib.EdfReader(edf_path)
    labels = [e.getLabel(i) for i in range(e.signals_in_file)]
    rates = [e.getSampleFrequency(i) for i in range(e.signals_in_file)]
    start = e.getStartdatetime()
    aph = []
    if dataset == "cap":
        st, t0, aph = epochs_cap(hyp_path, start)
        e0, e1 = 0, len(st)
    else:
        st, t0 = epochs_edfx(hyp_path)
        e0, e1 = crop_edfx_cassette(st) if dataset == "edfx_sc" else (0, len(st))
    rec_end = e.file_duration
    e1 = min(e1, int((rec_end - t0) // EPOCH_S))
    tA, tB = t0 + e0 * EPOCH_S, t0 + e1 * EPOCH_S
    n_tok = int((tB - tA) // TOKEN_S)
    sel = select_channels(labels)
    sig, used = {}, {}
    for m in MODALITIES:
        rows = []
        for i in sel[m]:
            fs = rates[i]
            x = e.readSignal(i, start=int(round(tA * fs)), n=int(round((tB - tA) * fs)))
            y = resample(x, fs)[: n_tok * TOKEN_S * FS]
            if len(y) < n_tok * TOKEN_S * FS:
                y = np.pad(y, (0, n_tok * TOKEN_S * FS - len(y)))
            rows.append(y)
        sig[m] = np.stack(rows) if rows else None
        used[m] = [f"{labels[i]}@{rates[i]:g}Hz" for i in sel[m]]
    e.close()
    tok_stage = np.repeat(st[e0:e1], EPOCH_S // TOKEN_S)[:n_tok]
    tok_aph = np.zeros(n_tok, np.int8)
    for s, d, ev in aph:
        a, b = int((s - tA) // TOKEN_S), int((s + d - tA) // TOKEN_S) + 1
        tok_aph[max(a, 0):max(min(b, n_tok), 0)] = int(ev[-1])
    return {"sig": sig, "stage": tok_stage, "aphase": tok_aph, "used": used,
            "t_start": tA, "n_tok": n_tok, "start_time": str(start)}
