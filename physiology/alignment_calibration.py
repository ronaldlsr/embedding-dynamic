"""Calibrate the stage-alignment scan of audit_anphy.py on recordings whose alignment is known.

Sleep-EDFx telemetry hypnograms share their header start time with the PSG, so the true offset
is 0 s. Running the same scan there shows where its maximum falls when nothing is misaligned.
Reads one EEG derivation (Fpz-Cz, 100 Hz) per night. Writes
results/gate0/alignment_calibration_sleep_edfx.csv.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from audit_anphy import STAGES, alignment_scan, write_csv  # noqa: E402
from prepare import EDF, STAGE_CODE, epochs_edfx  # noqa: E402  (real-data/, put on the path by audit_anphy)

EDFX = os.environ.get("EDFX_ROOT", os.path.abspath(os.path.join(
    HERE, "..", "..", "data", "physionet.org", "files", "sleep-edfx", "1.0.0")))
CODE = {STAGE_CODE[k]: STAGES.index(k) for k in STAGES}     # prepare.py codes -> audit order; MT and ? -> -1

if __name__ == "__main__":
    rows = []
    for psg in sorted(glob.glob(os.path.join(EDFX, "sleep-telemetry", "*-PSG.edf"))):
        rec = os.path.basename(psg)[:6]
        hyp = glob.glob(os.path.join(os.path.dirname(psg), rec + "*-Hypnogram.edf"))[0]
        st, _ = epochs_edfx(hyp)
        e = EDF(psg)
        i = e.labels.index("EEG Fpz-Cz")
        assert e.rates[i] == 100
        x = e.read(i, 0, e.duration)
        _, summary = alignment_scan(x, np.array([CODE.get(int(s), -1) for s in st]))
        rows.append({"record": rec, **{k: summary[k] for k in summary if k.startswith("align")}})
        print(rows[-1], flush=True)
    write_csv("alignment_calibration_sleep_edfx.csv", rows)
    b = np.array([r["align_best_shift_s"] for r in rows])
    print(f"best shift over {len(b)} nights: median {np.median(b):g} s, quartiles {np.percentile(b, [25, 75])}, "
          f"range {b.min()} to {b.max()}; share > 0: {np.mean(b > 0):.2f}")
