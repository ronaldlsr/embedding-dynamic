"""Tests for src/data/edf_segments.py on small synthetic EDF and EDF+D files."""

import numpy as np
import pytest

from src.data.edf_segments import (
    contiguous_segments,
    parse_tals,
    read_annotations,
    read_record_onsets,
    read_signal_digital,
    to_physical,
)
from src.data.sleep_edf import read_edf_header

RATE = 10  # samples per 1 s record, both data signals
ANN_SAMPLES = 20  # 40 bytes of annotation per record


def _field(text, width):
    return str(text).ljust(width)[:width].encode("ascii")


def write_edf(path, onsets, annotations=(), plus=True, reserved="EDF+D"):
    """Two int16 signals; signal 0 holds 100*record + sample index, signal 1 holds minus that."""
    labels = ["EEG C3", "EEG C4"] + (["EDF Annotations"] if plus else [])
    nsamp = [RATE, RATE] + ([ANN_SAMPLES] if plus else [])
    ns = len(labels)
    head = b"".join([
        _field("0", 8), _field("X X X X", 80), _field("Startdate 01-JAN-2024 X X X", 80),
        _field("01.01.24", 8), _field("22.00.00", 8), _field(256 * (ns + 1), 8),
        _field(reserved if plus else "", 44), _field(len(onsets), 8), _field("1", 8), _field(ns, 4),
    ])
    cols = [
        (labels, 16), ([""] * ns, 80), (["uV", "uV", ""][:ns], 8), (["-3276.8", "-3276.8", "-1"][:ns], 8),
        (["3276.7", "3276.7", "1"][:ns], 8), (["-32768"] * ns, 8), (["32767"] * ns, 8), ([""] * ns, 80),
        (nsamp, 8), ([""] * ns, 32),
    ]
    head += b"".join(_field(v, w) for values, w in cols for v in values)
    body = b""
    for r, onset in enumerate(onsets):
        x = (100 * r + np.arange(RATE)).astype("<i2")
        body += x.tobytes() + (-x).tobytes()
        if plus:
            tal = f"+{onset:g}".encode() + b"\x14\x14\x00"
            for a_on, a_dur, text in annotations:
                if onset <= a_on < onset + 1:
                    tal += f"+{a_on:g}".encode() + b"\x15" + f"{a_dur:g}".encode() + b"\x14" + text.encode() + b"\x14\x00"
            body += tal.ljust(2 * ANN_SAMPLES, b"\x00")
    path.write_bytes(head + body)
    return path


def test_gap_is_recovered(tmp_path):
    path = write_edf(tmp_path / "gap.edf", onsets=[0, 1, 2, 10, 11])
    header = read_edf_header(path)
    assert header.reserved.startswith("EDF+D")
    onsets = read_record_onsets(path, header)
    assert onsets.tolist() == [0, 1, 2, 10, 11]
    segs = contiguous_segments(onsets, header.record_duration)
    assert [(s.first_record, s.n_records, s.onset, s.end) for s in segs] == [(0, 3, 0.0, 3.0), (3, 2, 10.0, 12.0)]


def test_contiguous_edf_plus_is_one_segment(tmp_path):
    path = write_edf(tmp_path / "c.edf", onsets=[0, 1, 2, 3], reserved="EDF+C")
    header = read_edf_header(path)
    segs = contiguous_segments(read_record_onsets(path, header), header.record_duration)
    assert len(segs) == 1 and segs[0].n_records == 4 and segs[0].duration == 4.0


def test_plain_edf_has_implicit_onsets(tmp_path):
    path = write_edf(tmp_path / "plain.edf", onsets=[0, 1, 2], plus=False)
    header = read_edf_header(path)
    assert read_record_onsets(path, header).tolist() == [0.0, 1.0, 2.0]


def test_signal_samples_and_scaling(tmp_path):
    path = write_edf(tmp_path / "gap.edf", onsets=[0, 1, 2, 10, 11])
    header = read_edf_header(path)
    x = read_signal_digital(path, header, 0, 1, 4)
    assert x.tolist() == [100 * r + k for r in (1, 2, 3) for k in range(RATE)]
    y = read_signal_digital(path, header, 1, 0, 5)
    assert y[:3].tolist() == [0, -1, -2] and y.size == 5 * RATE
    assert np.allclose(to_physical(x, header, 0), x * 0.1)
    with pytest.raises(ValueError):
        read_signal_digital(path, header, 0, 3, 9)


def test_annotations_are_read_without_timekeeping_entries(tmp_path):
    path = write_edf(tmp_path / "a.edf", onsets=[0, 1, 2, 10], annotations=[(1.5, 30, "N2"), (10.25, 0, "Lights off")])
    header = read_edf_header(path)
    assert read_annotations(path, header) == [(1.5, 30.0, "N2"), (10.25, 0.0, "Lights off")]


def test_parse_tals_first_entry_is_timekeeping():
    raw = b"+12.5\x14\x14\x00+13\x152\x14a\x14b\x14\x00\x00\x00"
    assert parse_tals(raw) == [(12.5, 0.0, [""]), (13.0, 2.0, ["a", "b"])]


def test_tolerance_and_empty():
    assert contiguous_segments(np.array([]), 1.0) == []
    segs = contiguous_segments(np.array([0.0, 1.0000001, 2.0, 3.5]), 1.0)
    assert [s.n_records for s in segs] == [3, 1]
