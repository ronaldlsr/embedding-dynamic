"""Timeline of EDF+ files whose data records may not be contiguous (EDF+D).

In EDF+ every data record starts its ``EDF Annotations`` signal with a time-keeping
annotation ``+<onset>\\x14\\x14\\x00`` giving the record's onset in seconds from the
file start. In EDF+D consecutive onsets may differ by more than the record duration.
These helpers recover the onsets, group records into contiguous segments and read one
signal's stored samples. Files are opened read-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.data.sleep_edf import EdfHeader, EdfHeaderError

ANNOTATION_LABEL = "EDF Annotations"


@dataclass(frozen=True)
class Segment:
    """A run of data records with no gap between them."""

    first_record: int
    n_records: int
    onset: float  # seconds from file start
    duration: float  # seconds

    @property
    def end(self) -> float:
        return self.onset + self.duration


def annotation_signal_indices(header: EdfHeader) -> list[int]:
    return [s.index for s in header.signals if s.label == ANNOTATION_LABEL]


def _records(path: str | Path, header: EdfHeader) -> np.memmap:
    """Read-only view of the data records as bytes, shape (n_records, record_bytes)."""
    n_records = header.n_records
    available = (header.file_size - header.header_bytes) // header.record_bytes
    if n_records < 0:
        n_records = available
    if n_records > available:
        raise EdfHeaderError(
            f"{Path(path).name}: header declares {n_records} data records, file holds {available}"
        )
    return np.memmap(
        path, dtype=np.uint8, mode="r", offset=header.header_bytes,
        shape=(n_records, header.record_bytes),
    )


def _byte_offset(header: EdfHeader, signal_index: int) -> int:
    return 2 * sum(s.samples_per_record for s in header.signals[:signal_index])


def parse_tals(raw: bytes) -> list[tuple[float, float, list[str]]]:
    """Parse the time-stamped annotation lists of one data record.

    Returns ``(onset, duration, texts)`` per list; ``duration`` is 0.0 when absent.
    The first list of a record is the time-keeping one and has ``texts == ['']``.
    """
    out = []
    for tal in raw.split(b"\x14\x00"):
        tal = tal.strip(b"\x00")
        if not tal:
            continue
        parts = tal.split(b"\x14")
        timing = parts[0].split(b"\x15")
        try:
            onset = float(timing[0])
            duration = float(timing[1]) if len(timing) > 1 and timing[1] else 0.0
        except ValueError as exc:
            raise EdfHeaderError(f"malformed annotation timing {parts[0]!r}") from exc
        out.append((onset, duration, [p.decode("utf-8", "replace") for p in parts[1:]]))
    return out


def read_record_onsets(path: str | Path, header: EdfHeader) -> np.ndarray:
    """Onset of every data record in seconds from the file start.

    Without an annotation signal (plain EDF) records are contiguous by definition and
    the onsets are ``arange(n_records) * record_duration``.
    """
    indices = annotation_signal_indices(header)
    records = _records(path, header)
    if not indices:
        return np.arange(records.shape[0]) * header.record_duration
    start = _byte_offset(header, indices[0])
    width = 2 * header.signals[indices[0]].samples_per_record
    block = np.ascontiguousarray(records[:, start : start + width])
    onsets = np.empty(block.shape[0])
    for i, row in enumerate(block):
        raw = row.tobytes()
        end = raw.find(b"\x14")
        if end <= 0:
            raise EdfHeaderError(f"{Path(path).name}: data record {i} has no time-keeping annotation")
        onsets[i] = float(raw[:end])
    return onsets


def read_annotations(path: str | Path, header: EdfHeader) -> list[tuple[float, float, str]]:
    """All annotations except the time-keeping ones, as ``(onset, duration, text)``."""
    out = []
    records = _records(path, header)
    for index in annotation_signal_indices(header):
        start = _byte_offset(header, index)
        width = 2 * header.signals[index].samples_per_record
        block = np.ascontiguousarray(records[:, start : start + width])
        for row in block:
            for onset, duration, texts in parse_tals(row.tobytes()):
                out.extend((onset, duration, t) for t in texts if t)
    return out


def contiguous_segments(
    onsets: np.ndarray, record_duration: float, tolerance: float = 1e-6
) -> list[Segment]:
    """Group data records into segments; a new segment starts wherever the step between
    onsets differs from ``record_duration`` by more than ``tolerance`` seconds."""
    onsets = np.asarray(onsets, dtype=float)
    if onsets.size == 0:
        return []
    breaks = np.flatnonzero(np.abs(np.diff(onsets) - record_duration) > tolerance) + 1
    edges = np.concatenate([[0], breaks, [onsets.size]])
    return [
        Segment(int(a), int(b - a), float(onsets[a]), float((b - a) * record_duration))
        for a, b in zip(edges[:-1], edges[1:])
    ]


def read_signal_digital(
    path: str | Path, header: EdfHeader, signal_index: int, start_record: int, stop_record: int
) -> np.ndarray:
    """Stored int16 samples of one signal for data records ``[start, stop)``, concatenated
    in file order. Gaps between records are not represented; use the segment table."""
    if not 0 <= signal_index < header.n_signals:
        raise IndexError(f"signal_index {signal_index} out of range")
    records = _records(path, header)
    if not 0 <= start_record < stop_record <= records.shape[0]:
        raise ValueError(f"record range [{start_record}, {stop_record}) outside [0, {records.shape[0]}]")
    start = _byte_offset(header, signal_index)
    width = 2 * header.signals[signal_index].samples_per_record
    block = np.ascontiguousarray(records[start_record:stop_record, start : start + width])
    return block.view("<i2").reshape(-1)


def to_physical(digital: np.ndarray, header: EdfHeader, signal_index: int) -> np.ndarray:
    """Map stored values to the header's physical unit."""
    s = header.signals[signal_index]
    span = s.digital_max - s.digital_min
    if span == 0:
        raise EdfHeaderError(f"signal {s.label!r} has digital_min == digital_max")
    gain = (s.physical_max - s.physical_min) / span
    return (digital.astype(np.float64) - s.digital_min) * gain + s.physical_min
