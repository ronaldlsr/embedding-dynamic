"""ANPHY-Sleep files: labels, staging, derived channels and the dataset's artifact matrices.

Facts this module relies on were checked on the development participants and are recorded in
physiology/results/gate0/gate0_partial_report.md. Files are opened read-only.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.edf_segments import (Segment, contiguous_segments, read_record_onsets, read_signal_digital,
                                   to_physical)
from src.data.sleep_edf import EdfHeader, read_edf_header

EPOCH_S = 30.0
STAGE_CODE = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 4, "L": -1}  # L: unscored stretch at either end
ARTIFACT_STAGE = {-4: "L", -3: "N3", -2: "N2", -1: "N1"}           # 0 and 1 are W and R, in either order


class AnphyError(ValueError):
    pass


def canonical(label: str) -> str:
    """Upper case, without the '-Ref' suffix that some exports append to EEG labels."""
    return re.sub(r"-REF$", "", label.strip().upper())


def participant_paths(root: str | Path, participant: str) -> tuple[Path, Path]:
    folder = Path(root) / participant
    return folder / f"{participant}.edf", folder / f"{participant}.txt"


def read_staging(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Labels and onsets (seconds from the staging file's zero) of the 30 s epochs."""
    labels, onsets = [], []
    with open(path, encoding="latin-1") as f:
        for line in f.read().splitlines():
            if not line.strip():
                continue
            label, onset, duration = line.split("\t")[:3]
            if float(duration) != EPOCH_S:
                raise AnphyError(f"{Path(path).name}: epoch of {duration} s")
            labels.append(label.strip())
            onsets.append(float(onset))
    onsets = np.array(onsets)
    if not np.array_equal(onsets, EPOCH_S * np.arange(len(onsets))):
        raise AnphyError(f"{Path(path).name}: epochs are not on a 30 s grid from 0")
    unknown = set(labels) - set(STAGE_CODE)
    if unknown:
        raise AnphyError(f"{Path(path).name}: unknown stage labels {sorted(unknown)}")
    return labels, onsets


def stage_codes(labels: list[str]) -> np.ndarray:
    return np.array([STAGE_CODE[x] for x in labels], dtype=np.int8)


def scored_span(labels: list[str]) -> tuple[int, int]:
    """Epoch indices [first, stop) from the first to the last scored epoch."""
    scored = np.flatnonzero(stage_codes(labels) >= 0)
    if scored.size == 0:
        raise AnphyError("no scored epoch")
    return int(scored[0]), int(scored[-1]) + 1


@dataclass(frozen=True)
class Recording:
    """One EDF with its header, its label index and its contiguous segments."""

    path: Path
    header: EdfHeader
    index: dict
    segments: tuple

    @property
    def duration(self) -> float:
        return self.header.n_records * self.header.record_duration

    def rate(self, name: str) -> float:
        s = self.header.signals[self._lookup(name)]
        return s.samples_per_record / self.header.record_duration

    def _lookup(self, name: str) -> int:
        key = canonical(name)
        if key not in self.index:
            raise AnphyError(f"{self.path.name}: no signal named {name!r}")
        return self.index[key]

    def signal(self, name: str, t0: float, t1: float) -> np.ndarray:
        """Stored signal in physical units for [t0, t1) seconds from the file start.

        The stretch must lie inside one contiguous segment and on data-record boundaries.
        """
        seg = next((s for s in self.segments if s.onset <= t0 and t1 <= s.end + 1e-9), None)
        if seg is None:
            raise AnphyError(f"{self.path.name}: [{t0}, {t1}) is not inside one contiguous segment")
        rd = self.header.record_duration
        a, b = (t0 - seg.onset) / rd, (t1 - seg.onset) / rd
        if abs(a - round(a)) > 1e-9 or abs(b - round(b)) > 1e-9:
            raise AnphyError(f"{self.path.name}: [{t0}, {t1}) does not fall on data-record boundaries")
        i = self._lookup(name)
        raw = read_signal_digital(self.path, self.header, i, seg.first_record + int(round(a)),
                                  seg.first_record + int(round(b)))
        return to_physical(raw, self.header, i)

    def derive(self, plus: str, minus: str | tuple | None, t0: float, t1: float) -> np.ndarray:
        """``plus`` minus the mean of the ``minus`` signals (a name, several names, or None)."""
        x = self.signal(plus, t0, t1)
        if minus is None:
            return x
        names = (minus,) if isinstance(minus, str) else tuple(minus)
        rates = {self.rate(n) for n in names + (plus,)}
        if len(rates) != 1:
            raise AnphyError(f"{self.path.name}: {plus} and {names} have different sampling rates")
        return x - sum(self.signal(n, t0, t1) for n in names) / len(names)


def open_recording(path: str | Path) -> Recording:
    path = Path(path)
    header = read_edf_header(path)
    index: dict = {}
    for s in header.signals:
        key = canonical(s.label)
        if key in index:
            raise AnphyError(f"{path.name}: duplicate signal name {key}")
        index[key] = s.index
    segments = contiguous_segments(read_record_onsets(path, header), header.record_duration)
    return Recording(path, header, index, tuple(segments))


def read_positions(path: str | Path) -> tuple[list[str], np.ndarray]:
    """Electrode names and (n, 3) coordinates from the dataset's ``.pos`` file.

    Axes as found in the file: x towards the nose, y towards the left ear, z up; centimetres.
    """
    with open(path, encoding="latin-1") as f:
        lines = [x.split() for x in f.read().splitlines() if x.strip()]
    n = int(lines[0][0])
    rows = lines[1:]
    if len(rows) != n or any(len(r) != 5 for r in rows):
        raise AnphyError(f"{Path(path).name}: expected {n} rows of five fields")
    names = [r[1] for r in rows]
    if len({canonical(x) for x in names}) != n:
        raise AnphyError(f"{Path(path).name}: duplicate electrode names")
    return names, np.array([[float(v) for v in r[2:]] for r in rows])


def read_artifact_matrix(zip_path: str | Path, participant: str) -> tuple[np.ndarray, np.ndarray]:
    """The dataset's artifact matrix for one participant.

    Returns (good, stage): ``good`` is bool with shape (epochs, 83), True where the dataset marks the
    channel-epoch clean; ``stage`` is the matrix file's own stage code per epoch (see ARTIFACT_STAGE).
    The files are MATLAB v7.3 and carry no channel labels; member names vary in spelling, so the
    participant is matched on its number.
    """
    import h5py

    number = re.fullmatch(r"EPCTL(\d{2})", participant)
    if not number:
        raise AnphyError(f"not a participant identifier: {participant!r}")
    with zipfile.ZipFile(zip_path) as z:
        members = [n for n in z.namelist()
                   if n.lower().endswith(".mat") and re.search(rf"EPCTL{number.group(1)}_", n, re.I)]
        if len(members) != 1:
            raise AnphyError(f"{participant}: {len(members)} artifact files in {Path(zip_path).name}")
        blob = z.read(members[0])
    with h5py.File(io.BytesIO(blob), "r") as f:
        good = np.array(f["artndxn"]).astype(bool)      # MATLAB (channels, epochs) arrives transposed
        stage = np.array(f["visnum"]).reshape(-1).astype(int)
    if good.ndim != 2 or good.shape[1] != 83:
        raise AnphyError(f"{participant}: artifact matrix has shape {good.shape}")
    return good, stage
