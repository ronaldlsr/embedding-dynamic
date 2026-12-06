"""Map raw EDF channel labels to the four SleepFM modalities.

SleepFM groups channels by exact label (configs/channel_groups.json). Sleep-EDFx
and CAP labels are mostly absent from those lists, so we map them by rule here.
BAS = EEG + EOG, RESP = airflow, effort, snore, SpO2, HR, EKG = ECG, EMG = chin and legs.
"""
import re

MODALITIES = ["BAS", "RESP", "EKG", "EMG"]
MAX_CHANNELS = {"BAS": 10, "RESP": 7, "EKG": 2, "EMG": 4}  # model_base/config.json

# Explicit labels for Sleep-EDFx
SLEEP_EDFX = {
    "EEG Fpz-Cz": "BAS",
    "EEG Pz-Oz": "BAS",
    "EOG horizontal": "BAS",
    "Resp oro-nasal": "RESP",
    "EMG submental": "EMG",
}

RULES = [
    ("EKG", r"ECG|EKG"),
    ("RESP", r"TORACE|TORACICO|ADD+OME|FLUSSO|TERMIST|^THE$|MIC|SOUND|SAO2|SPO2|^HR$|THOR|ABD|NASAL|FLOW|CANN?ULA"),
    ("EMG", r"EMG|CHIN|MILO|DELTOIDE|^DX1|^SX1|TIB"),
    ("BAS", r"LOC|ROC|EOG"),
    ("BAS", r"^(FP|F|C|P|O|T)\d|^(FZ|CZ|PZ|OZ)"),
]
EXCLUDE = r"^A[12]$|PLETH|STAT|POSI|TAG|OX STATUS|FLATTEN|VARIA|MARKER|TEMP|EVENT|ANNOTATION"


def modality(label):
    if label in SLEEP_EDFX:
        return SLEEP_EDFX[label]
    u = label.upper().strip()
    if re.search(EXCLUDE, u):
        return None
    for m, pat in RULES:
        if re.search(pat, u):
            return m
    return None


def bas_priority(label):
    """Referential EEG first, then EOG, then bipolar EEG (to fill at most 10 BAS slots)."""
    u = label.upper()
    if re.search(r"A[12]$|M[12]$|-A[12]|-M[12]|CZ", u) and not re.search(r"LOC|ROC|EOG", u):
        return 0
    if re.search(r"LOC|ROC|EOG", u):
        return 1
    return 2


def select_channels(labels):
    """Return {modality: [channel index, ...]} with at most MAX_CHANNELS per modality."""
    out = {m: [] for m in MODALITIES}
    seen = set()
    for i, lab in enumerate(labels):
        m = modality(lab)
        if m is None or lab in seen:
            continue
        seen.add(lab)
        out[m].append(i)
    out["BAS"].sort(key=lambda i: (bas_priority(labels[i]), i))
    return {m: idx[: MAX_CHANNELS[m]] for m, idx in out.items()}
