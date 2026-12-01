"""Tests for Sleep-EDF inspection helpers.

No Sleep-EDF data is needed: pure functions are tested directly, and file
handling is tested on small synthetic EDF / EDF+ files written to ``tmp_path``.
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from src.data import sleep_edf as se

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "inspect_sleep_edf.py"
PATIENT_FIELD = "X F X SYNTHETICPATIENT"


# ---------------------------------------------------------------------------
# Synthetic EDF fixtures
# ---------------------------------------------------------------------------


def _field(value, width: int) -> bytes:
    text = str(value)
    assert len(text) <= width, (text, width)
    return text.ljust(width).encode("ascii")


def write_edf(
    path: Path,
    signals: list[dict],
    n_records: int,
    record_duration,
    payload: bytes,
    reserved: str = "",
    start_date: str = "24.04.89",
    start_time: str = "16.13.00",
    recording: str = "Startdate 24-APR-1989 X X X",
) -> Path:
    n = len(signals)
    header = b"".join(
        [
            _field("0", 8),
            _field(PATIENT_FIELD, 80),
            _field(recording, 80),
            _field(start_date, 8),
            _field(start_time, 8),
            _field(256 * (n + 1), 8),
            _field(reserved, 44),
            _field(n_records, 8),
            _field(record_duration, 8),
            _field(n, 4),
        ]
    )
    for key, width in [
        ("label", 16),
        ("transducer", 80),
        ("physical_dimension", 8),
        ("physical_min", 8),
        ("physical_max", 8),
        ("digital_min", 8),
        ("digital_max", 8),
        ("prefiltering", 80),
        ("samples_per_record", 8),
    ]:
        header += b"".join(_field(sig.get(key, ""), width) for sig in signals)
    header += b"".join(_field("", 32) for _ in signals)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + payload)
    return path


def make_psg(path: Path, n_records: int = 20, record_duration: int = 30) -> tuple[Path, dict[str, np.ndarray]]:
    """Mixed-rate PSG: three 100 Hz channels and one 1 Hz channel."""
    rng = np.random.default_rng(0)
    fast, slow = 100 * record_duration, 1 * record_duration
    signals = [
        dict(label="EEG Fpz-Cz", transducer="Ag-AgCl electrodes", physical_dimension="uV",
             physical_min=-192, physical_max=192, digital_min=-2048, digital_max=2047,
             prefiltering="HP:0.5Hz LP:100Hz", samples_per_record=fast),
        dict(label="EEG Pz-Oz", transducer="Ag-AgCl electrodes", physical_dimension="uV",
             physical_min=-197, physical_max=196, digital_min=-2048, digital_max=2047,
             prefiltering="HP:0.5Hz LP:100Hz", samples_per_record=fast),
        dict(label="EOG horizontal", transducer="Ag-AgCl electrodes", physical_dimension="uV",
             physical_min=-1009, physical_max=1009, digital_min=-2048, digital_max=2047,
             prefiltering="HP:0.5Hz LP:100Hz", samples_per_record=fast),
        dict(label="EMG submental", transducer="Ag-AgCl electrodes", physical_dimension="uV",
             physical_min=-5, physical_max=5, digital_min=-2500, digital_max=2500,
             prefiltering="HP:16Hz Rectification LP:0.7Hz", samples_per_record=slow),
    ]
    values = {
        sig["label"]: rng.integers(-2000, 2000, size=n_records * sig["samples_per_record"]).astype("<i2")
        for sig in signals
    }
    payload = b"".join(
        values[sig["label"]][r * sig["samples_per_record"] : (r + 1) * sig["samples_per_record"]].tobytes()
        for r in range(n_records)
        for sig in signals
    )
    return write_edf(path, signals, n_records, record_duration, payload), values


def make_hypnogram(path: Path, intervals: list[tuple[int, int, str]]) -> Path:
    """EDF+C annotation-only file laid out like Sleep-EDF hypnograms."""
    tal = b"+0\x14\x14\x00" + b"".join(
        f"+{onset}\x15{duration}\x14{description}\x14\x00".encode("ascii")
        for onset, duration, description in intervals
    )
    tal += b"\x00" * (len(tal) % 2)
    signals = [
        dict(label="EDF Annotations", physical_min=0, physical_max=1, digital_min=-32768,
             digital_max=32767, samples_per_record=len(tal) // 2)
    ]
    return write_edf(path, signals, 1, 0, tal, reserved="EDF+C")


DEFAULT_STAGES = [
    (0, 300, "Sleep stage W"),
    (300, 150, "Sleep stage 1"),
    (450, 150, "Sleep stage 2"),
    (600, 300, "Sleep stage ?"),  # entirely after the 600 s of signal
]


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    root = tmp_path / "sleep-edfx"
    make_psg(root / "sleep-cassette" / "SC4991E0-PSG.edf")
    make_hypnogram(root / "sleep-cassette" / "SC4991EC-Hypnogram.edf", DEFAULT_STAGES)
    return root


def run_cli(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "SLEEP_EDF_ROOT"}
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env, cwd=REPO_ROOT
    )


def table(*rows: tuple[float, float, str]) -> list[se.AnnotationInterval]:
    return se.build_annotation_table([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])


# ---------------------------------------------------------------------------
# Pairing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("psg", "hypnogram", "recording_id", "scorer"),
    [
        ("SC4001E0-PSG.edf", "SC4001EC-Hypnogram.edf", "SC4001", "C"),
        ("SC4011E0-PSG.edf", "SC4011EH-Hypnogram.edf", "SC4011", "H"),
        ("SC4261F0-PSG.edf", "SC4261FM-Hypnogram.edf", "SC4261", "M"),
        ("ST7011J0-PSG.edf", "ST7011JP-Hypnogram.edf", "ST7011", "P"),
    ],
)
def test_representative_filenames_pair_by_recording_id(psg, hypnogram, recording_id, scorer):
    result = se.pair_recordings([f"d/{hypnogram}", f"d/{psg}"])
    assert [(p.recording_id, p.psg.name, p.hypnogram.name, p.scorer) for p in result.pairs] == [
        (recording_id, psg, hypnogram, scorer)
    ]
    assert not (result.ambiguous or result.psg_without_hypnogram or result.hypnogram_without_psg)
    # The hypnogram name is not obtainable by swapping the suffix.
    assert psg.replace("-PSG.edf", "-Hypnogram.edf") != hypnogram


def test_filename_fields_are_parsed():
    name = se.parse_sleep_edf_filename("/some/dir/SC4012E0-PSG.edf")
    assert (name.kind, name.study, name.subject, name.night, name.letter, name.scorer) == (
        "psg", "SC", "01", "2", "E", None,
    )
    assert se.parse_sleep_edf_filename("SC4012EC-Hypnogram.edf").scorer == "C"
    assert se.parse_sleep_edf_filename("SC4012E0-Hypnogram.edf") is None  # '0' is not a scorer code
    assert se.parse_sleep_edf_filename("recording-PSG.edf") is None


def test_pairs_are_not_formed_across_nights_or_directories():
    result = se.pair_recordings(
        ["a/SC4001E0-PSG.edf", "a/SC4002EC-Hypnogram.edf", "b/SC4001EC-Hypnogram.edf"]
    )
    assert result.pairs == []
    assert [p.name for p in result.psg_without_hypnogram] == ["SC4001E0-PSG.edf"]
    assert sorted(p.as_posix() for p in result.hypnogram_without_psg) == [
        "a/SC4002EC-Hypnogram.edf",
        "b/SC4001EC-Hypnogram.edf",
    ]


def test_missing_counterparts_are_reported():
    result = se.pair_recordings(["d/SC4001E0-PSG.edf", "d/SC4011EH-Hypnogram.edf", "d/notes-PSG.edf"])
    assert result.pairs == []
    assert [p.name for p in result.psg_without_hypnogram] == ["SC4001E0-PSG.edf"]
    assert [p.name for p in result.hypnogram_without_psg] == ["SC4011EH-Hypnogram.edf"]
    assert [p.name for p in result.unrecognized] == ["notes-PSG.edf"]


def test_multiple_hypnograms_are_ambiguous_not_chosen_arbitrarily():
    result = se.pair_recordings(
        ["d/SC4001E0-PSG.edf", "d/SC4001EC-Hypnogram.edf", "d/SC4001EH-Hypnogram.edf"]
    )
    assert result.pairs == []
    assert len(result.ambiguous) == 1
    assert "multiple hypnogram" in result.ambiguous[0].reason
    assert len(result.ambiguous[0].files) == 3


def test_seventh_character_mismatch_is_ambiguous():
    result = se.pair_recordings(["d/SC4001E0-PSG.edf", "d/SC4001FC-Hypnogram.edf"])
    assert result.pairs == []
    assert "seventh" in result.ambiguous[0].reason


def test_selection_is_deterministic_and_cassette_only():
    names = [
        "st/ST7011J0-PSG.edf", "st/ST7011JP-Hypnogram.edf",
        "sc/SC4011E0-PSG.edf", "sc/SC4011EH-Hypnogram.edf",
        "sc/SC4002E0-PSG.edf", "sc/SC4002EC-Hypnogram.edf",
    ]
    forward = se.select_pair(se.pair_recordings(names))
    backward = se.select_pair(se.pair_recordings(reversed(names)))
    assert forward == backward
    assert forward.psg.name == "SC4002E0-PSG.edf"


def test_selection_without_valid_cassette_pair_explains_what_is_needed():
    pairing = se.pair_recordings(
        ["st/ST7011J0-PSG.edf", "st/ST7011JP-Hypnogram.edf", "sc/SC4001E0-PSG.edf"]
    )
    with pytest.raises(se.DataNotFoundError) as excinfo:
        se.select_pair(pairing)
    message = str(excinfo.value)
    assert "No valid SC" in message and "1 PSG file(s) without a hypnogram" in message
    assert "Hypnogram.edf" in message


def test_override_finds_unique_counterpart_and_rejects_mismatch(tmp_path):
    psg, _ = make_psg(tmp_path / "SC4991E0-PSG.edf", n_records=2)
    hyp = make_hypnogram(tmp_path / "SC4991EC-Hypnogram.edf", DEFAULT_STAGES)
    other = make_hypnogram(tmp_path / "SC4981EC-Hypnogram.edf", DEFAULT_STAGES)

    assert se.resolve_override(psg, None).hypnogram == hyp
    assert se.resolve_override(None, hyp).psg == psg
    assert se.resolve_override(psg, hyp).filename_validated is True
    with pytest.raises(se.PairingError, match="do not belong to the same recording"):
        se.resolve_override(psg, other)
    with pytest.raises(se.PairingError, match="No matching PSG"):
        se.resolve_override(None, other)

    make_hypnogram(tmp_path / "SC4991EH-Hypnogram.edf", DEFAULT_STAGES)
    with pytest.raises(se.PairingError, match="Ambiguous"):
        se.resolve_override(psg, None)


# ---------------------------------------------------------------------------
# Missing files
# ---------------------------------------------------------------------------


def test_missing_files_give_clear_errors(tmp_path):
    missing = tmp_path / "SC4001E0-PSG.edf"
    with pytest.raises(FileNotFoundError, match="EDF file not found: .*SC4001E0-PSG.edf"):
        se.read_edf_header(missing)
    with pytest.raises(FileNotFoundError, match="PSG file not found"):
        se.resolve_override(missing, None)
    hyp = make_hypnogram(tmp_path / "SC4001EC-Hypnogram.edf", DEFAULT_STAGES)
    with pytest.raises(FileNotFoundError, match="PSG file not found"):
        se.resolve_override(missing, hyp)
    with pytest.raises(se.DataNotFoundError, match="does not exist"):
        se.discover_candidate_files(tmp_path / "nowhere")
    with pytest.raises(se.DataNotFoundError, match="not a directory"):
        se.discover_candidate_files(hyp)


def test_cli_without_data_location_asks_for_one():
    result = run_cli()
    assert result.returncode == 2
    assert "SLEEP_EDF_ROOT" in result.stderr and "--data-root" in result.stderr
    assert "Nothing is downloaded automatically" in result.stderr


def test_cli_with_empty_root_reports_what_is_needed(tmp_path):
    result = run_cli("--data-root", str(tmp_path), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 2
    assert "No valid SC PSG/hypnogram pair" in result.stderr
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------------------
# EDF header and native samples
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("samples", "duration", "expected"),
    [(3000, 30, 100.0), (30, 30, 1.0), (256, 1, 256.0), (1, 2, 0.5), (125, 0.5, 250.0)],
)
def test_native_rate_is_samples_per_record_over_record_duration(samples, duration, expected):
    assert se.native_sampling_rate(samples, duration) == pytest.approx(expected)


@pytest.mark.parametrize(("samples", "duration"), [(0, 30), (-1, 30), (30, 0), (30, -1), (30, float("nan"))])
def test_native_rate_rejects_unusable_header_values(samples, duration):
    with pytest.raises(ValueError):
        se.native_sampling_rate(samples, duration)


def test_header_reader_reports_mixed_native_rates(tmp_path):
    psg, _ = make_psg(tmp_path / "SC4991E0-PSG.edf", n_records=4)
    header = se.read_edf_header(psg)
    assert header.n_signals == 4 and header.n_records == 4 and header.record_duration == 30
    rates = {s.label: se.native_sampling_rate(s.samples_per_record, header.record_duration) for s in header.signals}
    assert rates == {"EEG Fpz-Cz": 100.0, "EEG Pz-Oz": 100.0, "EOG horizontal": 100.0, "EMG submental": 1.0}
    assert header.signals[3].physical_dimension == "uV"
    assert header.signals[3].prefiltering == "HP:16Hz Rectification LP:0.7Hz"
    assert header.duration_seconds == 120
    assert header.expected_file_size == header.file_size == psg.stat().st_size
    assert PATIENT_FIELD not in repr(header)  # identification fields stay out of repr


def test_header_reader_detects_truncated_file_and_bad_header(tmp_path):
    psg, _ = make_psg(tmp_path / "SC4991E0-PSG.edf", n_records=4)
    truncated = tmp_path / "SC4981E0-PSG.edf"
    truncated.write_bytes(psg.read_bytes()[:-1000])
    header = se.read_edf_header(truncated)
    assert header.expected_file_size != header.file_size

    garbage = tmp_path / "garbage.edf"
    garbage.write_bytes(b"not an edf file")
    with pytest.raises(se.EdfHeaderError, match="too short"):
        se.read_edf_header(garbage)


def test_hypnogram_header_has_no_usable_duration(tmp_path):
    header = se.read_edf_header(make_hypnogram(tmp_path / "SC4991EC-Hypnogram.edf", DEFAULT_STAGES))
    assert header.reserved == "EDF+C"
    assert [s.label for s in header.signals] == ["EDF Annotations"]
    assert header.duration_seconds is None


def test_native_samples_are_returned_as_stored(tmp_path):
    psg, values = make_psg(tmp_path / "SC4991E0-PSG.edf", n_records=4)
    header = se.read_edf_header(psg)
    emg = se.read_native_samples(psg, header, 3, 1, 3)
    assert emg.sampling_rate == 1.0
    np.testing.assert_array_equal(emg.digital, values["EMG submental"][30:90])
    np.testing.assert_allclose(emg.times, np.arange(30, 90))
    np.testing.assert_allclose(emg.physical, values["EMG submental"][30:90] * (10 / 5000))
    eeg = se.read_native_samples(psg, header, 0, 0, 1)
    assert eeg.digital.size == 3000 and eeg.times[1] == pytest.approx(0.01)
    with pytest.raises(ValueError):
        se.read_native_samples(psg, header, 0, 3, 5)


def test_start_time_parsing():
    parsed, note = se.parse_edf_start("24.04.89", "16.13.00", "Startdate 24-APR-1989 X X X")
    assert parsed == datetime(1989, 4, 24, 16, 13, 0) and parsed.tzinfo is None
    assert "EDF+" in note
    assert se.parse_edf_start("01.02.03", "04.05.06")[0] == datetime(2003, 2, 1, 4, 5, 6)
    assert se.parse_edf_start("01.02.85", "00.00.00")[0].year == 1985
    assert "disagrees" in se.parse_edf_start("24.04.89", "16.13.00", "Startdate 25-APR-1989 X")[1]
    assert se.parse_edf_start("garbage", "16.13.00")[0] is None
    assert se.parse_edf_start("31.02.89", "16.13.00")[0] is None


# ---------------------------------------------------------------------------
# Annotation timing
# ---------------------------------------------------------------------------


def test_annotation_end_is_onset_plus_duration():
    assert se.annotation_end(30630.0, 120.0) == 30750.0
    rows = table((0, 30630, "Sleep stage W"), (30630, 120, "Sleep stage 1"), (79500, 6900, "Sleep stage ?"))
    assert [r.end_seconds for r in rows] == [30630.0, 30750.0, 86400.0]
    assert [r.description for r in rows] == ["Sleep stage W", "Sleep stage 1", "Sleep stage ?"]
    assert [r.index for r in rows] == [0, 1, 2]


def test_origin_offset_shifts_onsets_and_ends_only():
    rows = se.build_annotation_table([0, 30], [30, 30], ["a", "b"], origin_offset_seconds=5.0)
    assert [(r.onset_seconds, r.duration_seconds, r.end_seconds) for r in rows] == [(5, 30, 35), (35, 30, 65)]


def test_invalid_durations_are_detected_not_dropped():
    rows = table((0, 30, "a"), (30, -30, "b"), (60, float("nan"), "c"), (90, float("inf"), "d"), (120, 0, "e"))
    assert len(rows) == 5
    problems = se.find_invalid_durations(rows)
    assert [(p["index"], p["reason"]) for p in problems] == [
        (1, "negative duration"), (2, "nonfinite duration"), (3, "nonfinite duration"),
    ]
    assert se.find_zero_durations(rows) == [4]
    assert math.isnan(rows[2].end_seconds)


def test_contiguous_intervals_have_no_gaps_or_overlaps():
    assert se.find_gaps_and_overlaps(table((0, 30, "a"), (30, 30, "b"), (60, 60, "c"))) == ([], [])


def test_gaps_and_overlaps_are_detected():
    rows = table(
        (0, 30, "a"),
        (60, 30, "b"),   # gap 30-60
        (80, 40, "c"),   # overlaps b over 80-90
        (150, 30, "d"),  # gap 120-150
    )
    gaps, overlaps = se.find_gaps_and_overlaps(rows)
    assert [(g["start_seconds"], g["end_seconds"], g["after_index"], g["before_index"]) for g in gaps] == [
        (30, 60, 0, 1), (120, 150, 2, 3),
    ]
    assert [(o["start_seconds"], o["end_seconds"], o["first_index"], o["second_index"]) for o in overlaps] == [
        (80, 90, 1, 2)
    ]


def test_nested_interval_is_an_overlap_and_does_not_hide_coverage():
    gaps, overlaps = se.find_gaps_and_overlaps(table((0, 100, "long"), (10, 20, "inner"), (100, 10, "next")))
    assert gaps == []
    assert [(o["start_seconds"], o["end_seconds"]) for o in overlaps] == [(10, 30)]


def test_gap_detection_does_not_depend_on_input_order():
    rows = table((60, 30, "b"), (0, 30, "a"))
    gaps, _ = se.find_gaps_and_overlaps(rows)
    assert [(g["start_seconds"], g["end_seconds"]) for g in gaps] == [(30, 60)]


def test_out_of_range_intervals_are_detected():
    rows = table(
        (-60, 30, "before"),     # entirely before
        (-10, 30, "straddle0"),  # 10 s before the start
        (30, 30, "inside"),
        (90, 30, "straddle1"),   # 20 s after the end
        (100, 50, "after"),      # starts exactly at the end
    )
    found = {o["index"]: o for o in se.find_out_of_range(rows, 0.0, 100.0)}
    assert sorted(found) == [0, 1, 3, 4]
    assert found[0]["relation"] == "entirely_outside" and found[0]["seconds_before_start"] == 30
    assert found[1]["relation"] == "partially_outside" and found[1]["seconds_before_start"] == 10
    assert found[3]["relation"] == "partially_outside" and found[3]["seconds_after_end"] == 20
    assert found[4]["relation"] == "entirely_outside" and found[4]["seconds_after_end"] == 50
    assert len(rows) == 5  # nothing was removed or clipped


def test_interval_ending_exactly_at_recording_end_is_in_range():
    assert se.find_out_of_range(table((0, 100, "all")), 0.0, 100.0) == []


def test_union_coverage_counts_overlaps_once():
    rows = table((0, 60, "a"), (30, 60, "b"))  # durations sum to 120, union is 90
    coverage = se.union_coverage(rows, 0.0, 100.0)
    assert coverage["covered_seconds"] == 90
    assert coverage["fraction"] == pytest.approx(0.9)
    assert coverage["uncovered_trailing_seconds"] == 10


def test_union_coverage_ignores_out_of_range_and_invalid_parts():
    rows = table(
        (-50, 60, "straddles start"),  # contributes 0-10
        (20, 30, "inside"),            # 20-50
        (40, float("nan"), "invalid"),
        (45, -5, "negative"),
        (90, 500, "runs past end"),    # contributes 90-100
        (100, 50, "entirely after"),
    )
    coverage = se.union_coverage(rows, 0.0, 100.0)
    assert coverage["covered_seconds"] == 50
    assert coverage["fraction"] == pytest.approx(0.5)
    assert coverage["merged_segments"] == [(0.0, 10.0), (20.0, 50.0), (90.0, 100.0)]
    assert coverage["uncovered_leading_seconds"] == 0
    assert sum(r.duration_seconds for r in rows if r.is_valid) == 640  # naive sum would mislead


def test_union_coverage_with_no_usable_intervals():
    coverage = se.union_coverage(table((200, 30, "after")), 0.0, 100.0)
    assert coverage["covered_seconds"] == 0 and coverage["fraction"] == 0


def test_summary_preserves_original_descriptions():
    rows = table((0, 30, "Sleep stage W"), (30, 30, "Movement time"), (60, 60, "Sleep stage W"), (120, 30, "Sleep stage ?"))
    summary = {s["description"]: (s["count"], s["total_duration_seconds"]) for s in se.summarize_by_description(rows)}
    assert summary == {"Sleep stage W": (2, 90.0), "Movement time": (1, 30.0), "Sleep stage ?": (1, 30.0)}


def test_description_categories():
    assert {d: se.classify_description(d) for d in
            ["Sleep stage W", "Sleep stage 4", "Sleep stage R", "Sleep stage ?", "Movement time", "Lights off"]} == {
        "Sleep stage W": "scored_stage", "Sleep stage 4": "scored_stage", "Sleep stage R": "scored_stage",
        "Sleep stage ?": "unscored", "Movement time": "movement", "Lights off": "other",
    }


def test_multiples_of():
    assert se.multiples_of([0, 30, 30630, 120], 30)
    assert not se.multiples_of([0, 45], 30)
    assert not se.multiples_of([30], 0)


# ---------------------------------------------------------------------------
# Window selection
# ---------------------------------------------------------------------------


def test_window_is_centred_on_first_clean_transition():
    rows = table((0, 30630, "Sleep stage W"), (30630, 120, "Sleep stage 1"), (30750, 390, "Sleep stage 2"))
    window = se.select_transition_window(rows, 79500.0, 240.0)
    assert (window.kind, window.start_seconds, window.stop_seconds) == ("transition", 30510.0, 30750.0)
    assert (window.transition_seconds, window.from_index, window.to_index) == (30630.0, 0, 1)
    assert window.n_transitions_in_window == 1


def test_window_avoids_movement_and_unscored_periods():
    rows = table(
        (0, 200, "Sleep stage W"),
        (200, 30, "Movement time"),      # W|movement and movement|1 are not stage-to-stage boundaries
        (230, 200, "Sleep stage 1"),
        (430, 60, "Sleep stage ?"),      # 1|unscored and unscored|2 are not either
        (490, 300, "Sleep stage 2"),
        (790, 300, "Sleep stage 3"),     # 2|3 at 790 s is the first boundary with a fully scored window
    )
    window = se.select_transition_window(rows, 1090.0, 240.0)
    assert window.kind == "transition" and window.transition_seconds == 790.0
    assert (window.start_seconds, window.stop_seconds) == (670.0, 910.0)


def test_window_rejects_transition_separated_by_a_gap_or_outside_recording():
    rows = table((0, 300, "Sleep stage W"), (330, 300, "Sleep stage 1"))  # 30 s unannotated gap
    assert se.select_transition_window(rows, 630.0, 240.0).kind == "scored_interval"
    rows = table((0, 60, "Sleep stage W"), (60, 500, "Sleep stage 1"))  # window would start before 0
    window = se.select_transition_window(rows, 560.0, 240.0)
    assert window.kind == "scored_interval" and window.from_index == 1
    assert (window.start_seconds, window.stop_seconds) == (190.0, 430.0)


def test_window_prefers_single_change_but_accepts_multiple_when_unavoidable():
    rows = table((0, 300, "Sleep stage 2"), (300, 30, "Sleep stage 3"), (330, 300, "Sleep stage 2"))
    window = se.select_transition_window(rows, 630.0, 240.0)
    assert window.kind == "transition" and window.n_transitions_in_window == 2
    assert "no window with exactly one stage change" in window.reason


def test_no_window_when_nothing_scored_is_long_enough():
    rows = table((0, 60, "Sleep stage W"), (60, 600, "Sleep stage ?"))
    window = se.select_transition_window(rows, 660.0, 240.0)
    assert window.kind == "none" and window.start_seconds is None


# ---------------------------------------------------------------------------
# Attached-annotation comparison
# ---------------------------------------------------------------------------


def test_compare_attached_reports_reader_side_changes():
    rows = table((0, 300, "Sleep stage W"), (300, 300, "Sleep stage ?"))
    same = [{"onset_seconds": 0.0, "duration_seconds": 300.0, "description": "Sleep stage W"},
            {"onset_seconds": 300.0, "duration_seconds": 300.0, "description": "Sleep stage ?"}]
    assert se.compare_attached(rows, same)["preserved_exactly"] is True
    clipped = [same[0], {**same[1], "duration_seconds": 0.0}]
    result = se.compare_attached(rows, clipped)
    assert result["preserved_exactly"] is False
    assert [(m["index"], m["source_duration_seconds"], m["attached_duration_seconds"]) for m in result["modified"]] == [
        (1, 300.0, 0.0)
    ]
    assert se.compare_attached(rows, same[:1])["preserved_exactly"] is False


# ---------------------------------------------------------------------------
# End-to-end on synthetic files (exercises MNE and the CLI)
# ---------------------------------------------------------------------------


def test_cli_end_to_end_on_synthetic_recording(synthetic_root, tmp_path):
    sources = sorted((synthetic_root / "sleep-cassette").iterdir())
    before = {p.name: se.sha256_of_file(p) for p in sources}
    out = tmp_path / "out"

    result = run_cli("--data-root", str(synthetic_root), "--output-dir", str(out))
    assert result.returncode == 0, result.stderr

    assert sorted(p.name for p in out.iterdir()) == [
        "annotations.csv", "channels.csv", "inspection.png", "inspection_report.md", "recording_metadata.json",
    ]
    assert (out / "inspection.png").stat().st_size > 10_000
    assert {p.name: se.sha256_of_file(p) for p in sources} == before  # sources untouched

    with (out / "annotations.csv").open(newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["onset_seconds", "duration_seconds", "end_seconds", "description"]
    assert [(float(r[0]), float(r[1]), float(r[2]), r[3]) for r in rows[1:]] == [
        (0, 300, 300, "Sleep stage W"),
        (300, 150, 450, "Sleep stage 1"),
        (450, 150, 600, "Sleep stage 2"),
        (600, 300, 900, "Sleep stage ?"),  # out-of-range interval kept, unclipped
    ]

    meta = json.loads((out / "recording_metadata.json").read_text())
    assert meta["status"] == "completed"
    assert meta["selection"]["psg"] == "sleep-cassette/SC4991E0-PSG.edf"
    assert meta["selection"]["hypnogram"] == "sleep-cassette/SC4991EC-Hypnogram.edf"
    assert meta["recording"]["native_sampling_rates_hz"] == [1.0, 100.0]
    assert meta["recording"]["reader_sampling_frequency_hz"] == 100.0
    assert meta["recording"]["reader_sample_count"] == 60000
    assert meta["recording"]["duration_seconds"] == 600.0
    assert meta["recording"]["timezone_available"] is False
    assert meta["recording"]["start_datetime_header"] == "1989-04-24T16:13:00"
    assert meta["timing"]["annotation_origin_minus_recording_origin_seconds"] == 0.0
    assert meta["timing"]["clipping_applied_to_table"] is False
    assert [o["index"] for o in meta["annotations"]["outside_signal_timeline"]] == [3]
    assert meta["annotations"]["coverage"]["fraction_of_recording"] == 1.0
    assert meta["annotations"]["coverage"]["sum_of_durations_seconds_for_comparison"] == 900.0
    assert meta["plot_window"]["kind"] == "transition"
    assert (meta["plot_window"]["start_seconds"], meta["plot_window"]["stop_seconds"]) == (180.0, 420.0)
    assert meta["plot_window"]["transition_seconds"] == 300.0
    statuses = {c["name"]: c["status"] for c in meta["checks"]}
    assert statuses["pairing_by_filename"] == "passed"
    assert statuses["psg_file_size_matches_header"] == "passed"
    assert statuses["time_origins_from_headers"] == "passed"
    assert statuses["annotations_within_signal_timeline"] == "warning"
    assert statuses["plotted_reader_samples_equal_stored_samples"] == "passed"
    assert statuses["physiological_validity_of_stage_labels"] == "not_checked"

    with (out / "channels.csv").open(newline="") as handle:
        channels = {row["edf_label"]: row for row in csv.DictReader(handle)}
    assert float(channels["EEG Fpz-Cz"]["native_sampling_rate_hz"]) == 100.0
    assert float(channels["EMG submental"]["native_sampling_rate_hz"]) == 1.0
    assert float(channels["EMG submental"]["reader_sampling_rate_hz"]) == 100.0
    assert float(channels["EMG submental"]["reader_upsampling_factor"]) == 100.0
    assert channels["EEG Fpz-Cz"]["reader_interpolation"] == "none"
    assert channels["EMG submental"]["reader_interpolation"] != "none"
    assert channels["EEG Fpz-Cz"]["edf_physical_dimension"] == "uV"
    assert float(channels["EEG Fpz-Cz"]["reader_to_physical_scale_measured"]) == pytest.approx(1e-6)

    report = (out / "inspection_report.md").read_text()
    for text in (report, (out / "recording_metadata.json").read_text(), (out / "channels.csv").read_text()):
        assert str(tmp_path) not in text  # no absolute local paths
        assert "SYNTHETICPATIENT" not in text  # no patient-identification field
    assert "Not checked / unresolved" in report


def test_cli_stops_when_annotations_do_not_overlap_recording(tmp_path):
    root = tmp_path / "sleep-edfx"
    make_psg(root / "sleep-cassette" / "SC4991E0-PSG.edf")
    make_hypnogram(root / "sleep-cassette" / "SC4991EC-Hypnogram.edf", [(5000, 300, "Sleep stage W")])
    out = tmp_path / "out"

    result = run_cli("--data-root", str(root), "--output-dir", str(out))
    assert result.returncode == 2
    assert "STOPPED" in result.stderr and "appear mismatched" in result.stderr
    meta = json.loads((out / "recording_metadata.json").read_text())
    assert meta["status"] == "stopped" and meta["plot"] is None and meta["attach_to_raw"] is None
    assert not (out / "inspection.png").exists()
    assert (out / "annotations.csv").read_text().splitlines()[1] == "5000.0,300.0,5300.0,Sleep stage W"
    assert "**stopped**" in (out / "inspection_report.md").read_text()


def test_cli_rejects_explicit_pair_from_different_recordings(tmp_path):
    psg, _ = make_psg(tmp_path / "SC4991E0-PSG.edf", n_records=2)
    other = make_hypnogram(tmp_path / "SC4981EC-Hypnogram.edf", DEFAULT_STAGES)
    result = run_cli("--psg", str(psg), "--hypnogram", str(other), "--output-dir", str(tmp_path / "out"))
    assert result.returncode == 2
    assert "do not belong to the same recording" in result.stderr
