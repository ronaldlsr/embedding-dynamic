"""Inspection helpers for Sleep-EDF (expanded) recordings.

Scope: locating a PSG/hypnogram pair, reading EDF header metadata, checking
annotation timing against the signal timeline, and choosing a short window to
plot. Nothing here filters, resamples, normalises or otherwise preprocesses
signals, and source files are only ever opened read-only.

The module is organised in four layers:

1. Filename parsing and PSG/hypnogram pairing (pure functions).
2. A small EDF header reader plus native (un-interpolated) sample access.
3. Annotation timing checks and window selection (pure functions).
4. Thin MNE helpers. MNE is imported lazily so layers 1-3 work without it.
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
import warnings
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

# Tolerance (seconds) used when comparing annotation boundaries.
TIME_TOLERANCE_SECONDS = 1e-6


class SleepEdfError(Exception):
    """Base class for errors raised by this module."""


class DataNotFoundError(SleepEdfError):
    """The configured data location does not contain what is needed."""


class PairingError(SleepEdfError):
    """A PSG/hypnogram pair is missing, ambiguous or inconsistent."""


class EdfHeaderError(SleepEdfError, ValueError):
    """An EDF header could not be parsed."""


# ---------------------------------------------------------------------------
# 1. Filename parsing and pairing
# ---------------------------------------------------------------------------
#
# Sleep-EDF naming convention (PhysioNet sleep-edfx 1.0.0):
#
#   SC4ssNEO-PSG.edf / SC4ssNE?-Hypnogram.edf   (sleep-cassette)
#   ST7ssNJ0-PSG.edf / ST7ssNJ?-Hypnogram.edf   (sleep-telemetry)
#
# ``ss`` is the subject number and ``N`` the night. The first six characters
# identify the recording. The seventh character is shared by both files of a
# recording. The eighth character is ``0`` for the PSG and a scorer code letter
# for the hypnogram -- which is why the hypnogram name cannot be derived by
# swapping the ``-PSG.edf`` suffix.

PSG_SUFFIX = "-PSG.edf"
HYPNOGRAM_SUFFIX = "-Hypnogram.edf"

_PSG_RE = re.compile(
    r"^(?P<study>SC|ST)(?P<series>\d)(?P<subject>\d{2})(?P<night>\d)"
    r"(?P<letter>[A-Z])0-PSG\.edf$"
)
_HYPNOGRAM_RE = re.compile(
    r"^(?P<study>SC|ST)(?P<series>\d)(?P<subject>\d{2})(?P<night>\d)"
    r"(?P<letter>[A-Z])(?P<scorer>[A-Z])-Hypnogram\.edf$"
)


@dataclass(frozen=True)
class SleepEdfName:
    """Fields encoded in a Sleep-EDF filename."""

    filename: str
    kind: str  # "psg" or "hypnogram"
    study: str  # "SC" (cassette) or "ST" (telemetry)
    series: str
    subject: str
    night: str
    letter: str  # seventh character, shared by the PSG and its hypnogram
    scorer: str | None  # eighth character of a hypnogram filename

    @property
    def recording_id(self) -> str:
        """Study + series + subject + night, e.g. ``SC4001``."""
        return f"{self.study}{self.series}{self.subject}{self.night}"


def parse_sleep_edf_filename(filename: str | Path) -> SleepEdfName | None:
    """Parse a Sleep-EDF filename; return ``None`` if it does not conform."""
    name = Path(filename).name
    match = _PSG_RE.match(name)
    kind = "psg"
    if match is None:
        match = _HYPNOGRAM_RE.match(name)
        kind = "hypnogram"
    if match is None:
        return None
    groups = match.groupdict()
    return SleepEdfName(
        filename=name,
        kind=kind,
        study=groups["study"],
        series=groups["series"],
        subject=groups["subject"],
        night=groups["night"],
        letter=groups["letter"],
        scorer=groups.get("scorer"),
    )


@dataclass(frozen=True)
class RecordingPair:
    """A PSG file and the hypnogram judged to belong to it."""

    recording_id: str
    study: str | None
    psg: Path
    hypnogram: Path
    scorer: str | None
    # False when an explicitly supplied pair could not be checked against the
    # naming convention (e.g. renamed files).
    filename_validated: bool = True


@dataclass(frozen=True)
class PairingIssue:
    """A group of files that could not be paired."""

    recording_id: str
    reason: str
    files: tuple[Path, ...]


@dataclass
class PairingResult:
    pairs: list[RecordingPair] = field(default_factory=list)
    psg_without_hypnogram: list[Path] = field(default_factory=list)
    hypnogram_without_psg: list[Path] = field(default_factory=list)
    ambiguous: list[PairingIssue] = field(default_factory=list)
    unrecognized: list[Path] = field(default_factory=list)


def pair_recordings(paths: Iterable[str | Path]) -> PairingResult:
    """Pair PSG and hypnogram files by their Sleep-EDF recording identifiers.

    Files are only paired within the same directory. A pair is accepted when a
    recording identifier has exactly one PSG and exactly one hypnogram and both
    share the seventh filename character. Anything else is reported rather than
    resolved by guessing.
    """
    result = PairingResult()
    groups: dict[tuple[Path, str], dict[str, list[tuple[Path, SleepEdfName]]]] = (
        defaultdict(lambda: {"psg": [], "hypnogram": []})
    )
    for raw_path in sorted({Path(p) for p in paths}, key=lambda p: p.as_posix()):
        parsed = parse_sleep_edf_filename(raw_path)
        if parsed is None:
            result.unrecognized.append(raw_path)
            continue
        groups[(raw_path.parent, parsed.recording_id)][parsed.kind].append(
            (raw_path, parsed)
        )

    for (_, recording_id), members in sorted(
        groups.items(), key=lambda item: (item[0][0].as_posix(), item[0][1])
    ):
        psgs, hyps = members["psg"], members["hypnogram"]
        all_files = tuple(path for path, _ in psgs + hyps)
        if len(psgs) == 1 and not hyps:
            result.psg_without_hypnogram.append(psgs[0][0])
        elif not psgs:
            result.hypnogram_without_psg.extend(path for path, _ in hyps)
        elif len(psgs) > 1:
            result.ambiguous.append(
                PairingIssue(recording_id, "multiple PSG files share this recording id", all_files)
            )
        elif len(hyps) > 1:
            result.ambiguous.append(
                PairingIssue(
                    recording_id,
                    "multiple hypnogram files match this PSG; choose one explicitly",
                    all_files,
                )
            )
        else:
            (psg_path, psg_name), (hyp_path, hyp_name) = psgs[0], hyps[0]
            if psg_name.letter != hyp_name.letter:
                result.ambiguous.append(
                    PairingIssue(
                        recording_id,
                        "PSG and hypnogram differ in the seventh filename character "
                        f"({psg_name.letter!r} vs {hyp_name.letter!r})",
                        all_files,
                    )
                )
            else:
                result.pairs.append(
                    RecordingPair(
                        recording_id=recording_id,
                        study=psg_name.study,
                        psg=psg_path,
                        hypnogram=hyp_path,
                        scorer=hyp_name.scorer,
                    )
                )
    return result


def discover_candidate_files(root: str | Path) -> list[Path]:
    """List ``*-PSG.edf`` and ``*-Hypnogram.edf`` files beneath ``root`` only."""
    root = Path(root)
    if not root.exists():
        raise DataNotFoundError(f"Sleep-EDF data root does not exist: {root}")
    if not root.is_dir():
        raise DataNotFoundError(f"Sleep-EDF data root is not a directory: {root}")
    found = [p for p in root.rglob(f"*{PSG_SUFFIX}") if p.is_file()]
    found += [p for p in root.rglob(f"*{HYPNOGRAM_SUFFIX}") if p.is_file()]
    return sorted(found, key=lambda p: p.as_posix())


def select_pair(pairing: PairingResult, study: str = "SC") -> RecordingPair:
    """Deterministically select one valid pair of the requested study.

    Rule: the valid pair whose PSG path sorts first (POSIX string order).
    """
    candidates = sorted(
        (pair for pair in pairing.pairs if pair.study == study),
        key=lambda pair: pair.psg.as_posix(),
    )
    if candidates:
        return candidates[0]
    details = [
        f"{len(pairing.pairs)} valid pair(s) of other studies",
        f"{len(pairing.psg_without_hypnogram)} PSG file(s) without a hypnogram",
        f"{len(pairing.hypnogram_without_psg)} hypnogram file(s) without a PSG",
        f"{len(pairing.ambiguous)} ambiguous group(s)",
        f"{len(pairing.unrecognized)} file(s) with unrecognised names",
    ]
    raise DataNotFoundError(
        f"No valid {study} PSG/hypnogram pair was found ("
        + "; ".join(details)
        + "). Needed: one '<id>0-PSG.edf' file and its matching "
        "'<id>?-Hypnogram.edf' file in the same directory, e.g. "
        "sleep-cassette/SC4001E0-PSG.edf and sleep-cassette/SC4001EC-Hypnogram.edf."
    )


def _require_file(path: Path, role: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{role} file not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{role} path is not a regular file: {path}")
    return path


def resolve_override(
    psg: str | Path | None, hypnogram: str | Path | None
) -> RecordingPair:
    """Resolve an explicitly requested pair.

    With both paths given the pair is validated against the naming convention.
    With only one, the counterpart is looked up in the same directory and must
    be unique.
    """
    if psg is None and hypnogram is None:
        raise ValueError("resolve_override needs at least one of psg/hypnogram")

    if psg is not None and hypnogram is not None:
        psg_path = _require_file(Path(psg), "PSG")
        hyp_path = _require_file(Path(hypnogram), "Hypnogram")
        psg_name = parse_sleep_edf_filename(psg_path)
        hyp_name = parse_sleep_edf_filename(hyp_path)
        if psg_name is not None and psg_name.kind != "psg":
            raise PairingError(f"--psg does not name a PSG file: {psg_path.name}")
        if hyp_name is not None and hyp_name.kind != "hypnogram":
            raise PairingError(f"--hypnogram does not name a hypnogram file: {hyp_path.name}")
        if psg_name is None or hyp_name is None:
            return RecordingPair(
                recording_id=psg_path.name,
                study=psg_name.study if psg_name else None,
                psg=psg_path,
                hypnogram=hyp_path,
                scorer=hyp_name.scorer if hyp_name else None,
                filename_validated=False,
            )
        if (psg_name.recording_id, psg_name.letter) != (hyp_name.recording_id, hyp_name.letter):
            raise PairingError(
                "Explicit PSG and hypnogram do not belong to the same recording "
                f"according to their filenames: {psg_path.name} vs {hyp_path.name}"
            )
        return RecordingPair(
            recording_id=psg_name.recording_id,
            study=psg_name.study,
            psg=psg_path,
            hypnogram=hyp_path,
            scorer=hyp_name.scorer,
        )

    given_is_psg = psg is not None
    given = _require_file(Path(psg if given_is_psg else hypnogram), "PSG" if given_is_psg else "Hypnogram")
    other_suffix = HYPNOGRAM_SUFFIX if given_is_psg else PSG_SUFFIX
    siblings = [p for p in given.parent.glob(f"*{other_suffix}") if p.is_file()]
    pairing = pair_recordings([given, *siblings])
    for pair in pairing.pairs:
        if given in (pair.psg, pair.hypnogram):
            return pair
    for issue in pairing.ambiguous:
        if given in issue.files:
            raise PairingError(
                f"Ambiguous pairing for {given.name}: {issue.reason} "
                f"({', '.join(sorted(p.name for p in issue.files))})"
            )
    counterpart = "hypnogram" if given_is_psg else "PSG"
    raise PairingError(
        f"No matching {counterpart} file found next to {given.name}; "
        f"pass it explicitly with --{'hypnogram' if given_is_psg else 'psg'}."
    )


# ---------------------------------------------------------------------------
# 2. EDF header metadata and native sample access
# ---------------------------------------------------------------------------

_MONTHS = {
    name: number
    for number, name in enumerate(
        ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"],
        start=1,
    )
}
_EDFPLUS_STARTDATE_RE = re.compile(r"^Startdate (\d{2})-([A-Z]{3})-(\d{4})\b")
_EDF_DATE_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{2})$")
_EDF_TIME_RE = re.compile(r"^(\d{2})\.(\d{2})\.(\d{2})$")


@dataclass(frozen=True)
class EdfSignalHeader:
    index: int
    label: str
    transducer: str
    physical_dimension: str
    physical_min: float
    physical_max: float
    digital_min: int
    digital_max: int
    prefiltering: str
    samples_per_record: int


@dataclass(frozen=True)
class EdfHeader:
    """Fields of an EDF/EDF+ header.

    ``patient_field`` and ``recording_field`` are kept only so that two headers
    can be compared for equality. They are excluded from ``repr`` and must not
    be written to exported reports.
    """

    version: str
    start_date_field: str
    start_time_field: str
    header_bytes: int
    reserved: str
    n_records: int
    record_duration: float
    signals: tuple[EdfSignalHeader, ...]
    file_size: int
    patient_field: str = field(repr=False, compare=False)
    recording_field: str = field(repr=False, compare=False)

    @property
    def n_signals(self) -> int:
        return len(self.signals)

    @property
    def record_bytes(self) -> int:
        return 2 * sum(sig.samples_per_record for sig in self.signals)

    @property
    def expected_file_size(self) -> int | None:
        """File size implied by the header, or ``None`` if unknown (-1 records)."""
        if self.n_records < 0:
            return None
        return self.header_bytes + self.n_records * self.record_bytes

    @property
    def duration_seconds(self) -> float | None:
        """``n_records * record_duration``; ``None`` if either is unusable."""
        if self.n_records < 0 or not self.record_duration > 0:
            return None
        return self.n_records * self.record_duration


def parse_edf_start(
    date_field: str, time_field: str, recording_field: str = ""
) -> tuple[datetime | None, str]:
    """Parse the EDF start date/time into a timezone-naive ``datetime``.

    EDF stores a two-digit year. It is resolved with the four-digit year of the
    EDF+ ``Startdate`` subfield when that is present and consistent, otherwise
    with the EDF specification's 1985 clipping rule (85-99 -> 19xx, 00-84 ->
    20xx). EDF carries no timezone, so the result is a local clock time.

    Returns ``(datetime_or_None, note)``.
    """
    date_match = _EDF_DATE_RE.match(date_field.strip())
    time_match = _EDF_TIME_RE.match(time_field.strip())
    if date_match is None or time_match is None:
        return None, (
            f"could not parse EDF start fields date={date_field!r} time={time_field!r}"
        )
    day, month, yy = (int(g) for g in date_match.groups())
    hour, minute, second = (int(g) for g in time_match.groups())
    year = 1900 + yy if yy >= 85 else 2000 + yy
    note = "two-digit year resolved with the EDF 1985 clipping rule"

    plus_match = _EDFPLUS_STARTDATE_RE.match(recording_field.strip())
    if plus_match is not None:
        plus_day, plus_month, plus_year = (
            int(plus_match.group(1)),
            _MONTHS.get(plus_match.group(2)),
            int(plus_match.group(3)),
        )
        if (plus_day, plus_month, plus_year % 100) == (day, month, yy):
            year = plus_year
            note = "two-digit year resolved with the EDF+ 'Startdate' subfield"
        else:
            note += (
                "; the EDF+ 'Startdate' subfield is present but disagrees with the"
                " 8-character start-date field"
            )
    try:
        return datetime(year, month, day, hour, minute, second), note
    except ValueError as exc:
        return None, f"invalid EDF start date/time ({exc})"


def native_sampling_rate(samples_per_record: int, record_duration: float) -> float:
    """Native sampling rate (Hz) of one EDF signal.

    ``rate = samples_per_record / record_duration``.
    """
    if samples_per_record <= 0:
        raise ValueError(f"samples_per_record must be positive, got {samples_per_record}")
    if not math.isfinite(record_duration) or record_duration <= 0:
        raise ValueError(
            f"record_duration must be a positive finite number of seconds, got {record_duration}"
        )
    return samples_per_record / record_duration


def _ascii(raw: bytes) -> str:
    return raw.decode("latin-1").strip()


def read_edf_header(path: str | Path) -> EdfHeader:
    """Read the fixed and per-signal header of an EDF/EDF+ file (read-only)."""
    path = _require_file(Path(path), "EDF")
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        fixed = handle.read(256)
        if len(fixed) < 256:
            raise EdfHeaderError(f"{path.name}: file too short for an EDF header ({len(fixed)} bytes)")
        try:
            header_bytes = int(_ascii(fixed[184:192]))
            n_records = int(_ascii(fixed[236:244]))
            record_duration = float(_ascii(fixed[244:252]))
            n_signals = int(_ascii(fixed[252:256]))
        except ValueError as exc:
            raise EdfHeaderError(f"{path.name}: malformed numeric field in EDF header ({exc})") from exc
        if n_signals <= 0 or header_bytes != 256 * (n_signals + 1):
            raise EdfHeaderError(
                f"{path.name}: inconsistent EDF header (signals={n_signals}, header_bytes={header_bytes})"
            )
        block = handle.read(256 * n_signals)
        if len(block) < 256 * n_signals:
            raise EdfHeaderError(f"{path.name}: truncated EDF signal header")

    widths = [
        ("label", 16),
        ("transducer", 80),
        ("physical_dimension", 8),
        ("physical_min", 8),
        ("physical_max", 8),
        ("digital_min", 8),
        ("digital_max", 8),
        ("prefiltering", 80),
        ("samples_per_record", 8),
        ("reserved", 32),
    ]
    columns: dict[str, list[str]] = {}
    position = 0
    for name, width in widths:
        columns[name] = [
            _ascii(block[position + i * width : position + (i + 1) * width])
            for i in range(n_signals)
        ]
        position += width * n_signals

    signals = []
    for i in range(n_signals):
        try:
            signals.append(
                EdfSignalHeader(
                    index=i,
                    label=columns["label"][i],
                    transducer=columns["transducer"][i],
                    physical_dimension=columns["physical_dimension"][i],
                    physical_min=float(columns["physical_min"][i]),
                    physical_max=float(columns["physical_max"][i]),
                    digital_min=int(columns["digital_min"][i]),
                    digital_max=int(columns["digital_max"][i]),
                    prefiltering=columns["prefiltering"][i],
                    samples_per_record=int(columns["samples_per_record"][i]),
                )
            )
        except ValueError as exc:
            raise EdfHeaderError(f"{path.name}: malformed header for signal {i} ({exc})") from exc

    return EdfHeader(
        version=_ascii(fixed[0:8]),
        start_date_field=_ascii(fixed[168:176]),
        start_time_field=_ascii(fixed[176:184]),
        header_bytes=header_bytes,
        reserved=_ascii(fixed[192:236]),
        n_records=n_records,
        record_duration=record_duration,
        signals=tuple(signals),
        file_size=file_size,
        patient_field=_ascii(fixed[8:88]),
        recording_field=_ascii(fixed[88:168]),
    )


@dataclass(frozen=True)
class NativeSamples:
    """Samples of one EDF signal exactly as stored (no interpolation)."""

    digital: np.ndarray  # int16 values as stored
    physical: np.ndarray  # digital values mapped to the header's physical unit
    times: np.ndarray  # seconds from recording start
    sampling_rate: float


def read_native_samples(
    path: str | Path,
    header: EdfHeader,
    signal_index: int,
    start_record: int,
    stop_record: int,
) -> NativeSamples:
    """Read one signal's stored samples for data records ``[start, stop)``.

    Sample ``k`` of record ``r`` is placed at ``r * record_duration + k / rate``
    (EDF convention: samples are equally spaced within a data record).
    """
    if not 0 <= signal_index < header.n_signals:
        raise IndexError(f"signal_index {signal_index} out of range")
    if not 0 <= start_record < stop_record <= header.n_records:
        raise ValueError(
            f"record range [{start_record}, {stop_record}) outside [0, {header.n_records}]"
        )
    signal = header.signals[signal_index]
    rate = native_sampling_rate(signal.samples_per_record, header.record_duration)
    offset_in_record = 2 * sum(s.samples_per_record for s in header.signals[:signal_index])
    n_bytes = 2 * signal.samples_per_record
    chunks = []
    with Path(path).open("rb") as handle:
        for record in range(start_record, stop_record):
            handle.seek(header.header_bytes + record * header.record_bytes + offset_in_record)
            buffer = handle.read(n_bytes)
            if len(buffer) != n_bytes:
                raise EdfHeaderError(
                    f"{Path(path).name}: data record {record} is truncated for signal {signal.label!r}"
                )
            chunks.append(np.frombuffer(buffer, dtype="<i2"))
    digital = np.concatenate(chunks)
    digital_span = signal.digital_max - signal.digital_min
    if digital_span == 0:
        raise EdfHeaderError(f"signal {signal.label!r} has digital_min == digital_max")
    gain = (signal.physical_max - signal.physical_min) / digital_span
    physical = (digital.astype(np.float64) - signal.digital_min) * gain + signal.physical_min
    times = start_record * header.record_duration + np.arange(digital.size) / rate
    return NativeSamples(digital=digital, physical=physical, times=times, sampling_rate=rate)


def sha256_of_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lookup_manifest_sha256(manifest: str | Path, relative_posix_path: str) -> str | None:
    """Look up a file in a ``SHA256SUMS.txt``-style manifest (``<hash> <path>``)."""
    manifest = Path(manifest)
    if not manifest.is_file():
        return None
    for line in manifest.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) == 2 and parts[1].strip().lstrip("*") == relative_posix_path:
            return parts[0].lower()
    return None


# ---------------------------------------------------------------------------
# 3. Annotation timing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AnnotationInterval:
    index: int  # position in the source annotation list
    onset_seconds: float
    duration_seconds: float
    end_seconds: float
    description: str

    @property
    def is_valid(self) -> bool:
        """Finite onset and a finite, non-negative duration."""
        return (
            math.isfinite(self.onset_seconds)
            and math.isfinite(self.duration_seconds)
            and self.duration_seconds >= 0
        )


def annotation_end(onset_seconds: float, duration_seconds: float) -> float:
    """End time of an interval: ``onset + duration`` (no clipping, no rounding)."""
    return float(onset_seconds) + float(duration_seconds)


def build_annotation_table(
    onsets: Sequence[float],
    durations: Sequence[float],
    descriptions: Sequence[str],
    origin_offset_seconds: float = 0.0,
) -> list[AnnotationInterval]:
    """Build the interval table in source order, preserving descriptions.

    ``origin_offset_seconds`` is the annotation time origin minus the recording
    time origin; it is added to every onset so that ``onset_seconds`` is elapsed
    time from recording start. Pass 0 when both origins coincide.
    """
    if not len(onsets) == len(durations) == len(descriptions):
        raise ValueError("onsets, durations and descriptions must have equal length")
    table = []
    for index, (onset, duration, description) in enumerate(zip(onsets, durations, descriptions)):
        onset = float(onset) + float(origin_offset_seconds)
        duration = float(duration)
        table.append(
            AnnotationInterval(
                index=index,
                onset_seconds=onset,
                duration_seconds=duration,
                end_seconds=annotation_end(onset, duration),
                description=str(description),
            )
        )
    return table


def find_invalid_durations(intervals: Sequence[AnnotationInterval]) -> list[dict[str, Any]]:
    """Intervals with negative or non-finite duration, or non-finite onset."""
    problems = []
    for interval in intervals:
        if not math.isfinite(interval.onset_seconds):
            reason = "nonfinite onset"
        elif not math.isfinite(interval.duration_seconds):
            reason = "nonfinite duration"
        elif interval.duration_seconds < 0:
            reason = "negative duration"
        else:
            continue
        problems.append(
            {
                "index": interval.index,
                "description": interval.description,
                "onset_seconds": interval.onset_seconds,
                "duration_seconds": interval.duration_seconds,
                "reason": reason,
            }
        )
    return problems


def find_zero_durations(intervals: Sequence[AnnotationInterval]) -> list[int]:
    """Indices of valid intervals with exactly zero duration."""
    return [i.index for i in intervals if i.is_valid and i.duration_seconds == 0]


def _valid_sorted(intervals: Sequence[AnnotationInterval]) -> list[AnnotationInterval]:
    return sorted(
        (i for i in intervals if i.is_valid),
        key=lambda i: (i.onset_seconds, i.end_seconds, i.index),
    )


def find_gaps_and_overlaps(
    intervals: Sequence[AnnotationInterval],
    tolerance: float = TIME_TOLERANCE_SECONDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Find gaps between, and overlaps among, valid intervals.

    Intervals are scanned in onset order while tracking the furthest end seen
    so far, so an interval nested inside an earlier, longer one is reported as
    an overlap rather than hiding a later gap. Gaps before the first or after
    the last interval are not reported here (see ``union_coverage``).
    """
    gaps: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    ordered = _valid_sorted(intervals)
    if not ordered:
        return gaps, overlaps
    cover_end = ordered[0].end_seconds
    cover_index = ordered[0].index
    for interval in ordered[1:]:
        if interval.onset_seconds > cover_end + tolerance:
            gaps.append(
                {
                    "after_index": cover_index,
                    "before_index": interval.index,
                    "start_seconds": cover_end,
                    "end_seconds": interval.onset_seconds,
                    "duration_seconds": interval.onset_seconds - cover_end,
                }
            )
        elif interval.onset_seconds < cover_end - tolerance:
            overlap_end = min(interval.end_seconds, cover_end)
            if overlap_end - interval.onset_seconds > tolerance:
                overlaps.append(
                    {
                        "first_index": cover_index,
                        "second_index": interval.index,
                        "start_seconds": interval.onset_seconds,
                        "end_seconds": overlap_end,
                        "duration_seconds": overlap_end - interval.onset_seconds,
                    }
                )
        if interval.end_seconds > cover_end:
            cover_end = interval.end_seconds
            cover_index = interval.index
    return gaps, overlaps


def find_out_of_range(
    intervals: Sequence[AnnotationInterval],
    t_min: float,
    t_max: float,
    tolerance: float = TIME_TOLERANCE_SECONDS,
) -> list[dict[str, Any]]:
    """Valid intervals with any portion outside the half-open timeline ``[t_min, t_max)``."""
    outside = []
    for interval in intervals:
        if not interval.is_valid:
            continue
        onset, end = interval.onset_seconds, interval.end_seconds
        before = max(0.0, min(end, t_min) - onset)
        after = max(0.0, end - max(onset, t_max))
        is_point = interval.duration_seconds == 0
        point_outside = is_point and (onset < t_min - tolerance or onset > t_max + tolerance)
        if before <= tolerance and after <= tolerance and not point_outside:
            continue
        entirely = end <= t_min + tolerance or onset >= t_max - tolerance
        outside.append(
            {
                "index": interval.index,
                "description": interval.description,
                "onset_seconds": onset,
                "end_seconds": end,
                "seconds_before_start": before,
                "seconds_after_end": after,
                "relation": "entirely_outside" if entirely else "partially_outside",
            }
        )
    return outside


def union_coverage(
    intervals: Sequence[AnnotationInterval], t_min: float, t_max: float
) -> dict[str, Any]:
    """Coverage of ``[t_min, t_max)`` by the union of valid intervals.

    Intervals are intersected with the timeline and merged, so overlapping
    intervals are counted once and out-of-range portions not at all. The
    intersection is used for this calculation only; it does not alter the
    interval table.
    """
    if not t_max > t_min:
        raise ValueError("t_max must be greater than t_min")
    merged: list[list[float]] = []
    for interval in _valid_sorted(intervals):
        start = max(interval.onset_seconds, t_min)
        end = min(interval.end_seconds, t_max)
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    covered = sum(end - start for start, end in merged)
    return {
        "covered_seconds": covered,
        "timeline_seconds": t_max - t_min,
        "fraction": covered / (t_max - t_min),
        "merged_segments": [(start, end) for start, end in merged],
        "uncovered_leading_seconds": (merged[0][0] - t_min) if merged else t_max - t_min,
        "uncovered_trailing_seconds": (t_max - merged[-1][1]) if merged else t_max - t_min,
    }


def summarize_by_description(
    intervals: Sequence[AnnotationInterval],
) -> list[dict[str, Any]]:
    """Interval count and summed duration per description (valid durations only)."""
    summary: dict[str, dict[str, Any]] = {}
    for interval in intervals:
        entry = summary.setdefault(
            interval.description,
            {"description": interval.description, "count": 0, "total_duration_seconds": 0.0},
        )
        entry["count"] += 1
        if interval.is_valid:
            entry["total_duration_seconds"] += interval.duration_seconds
    return [summary[key] for key in sorted(summary)]


_SCORED_STAGE_RE = re.compile(r"^Sleep stage [W1234R]$")


def classify_description(description: str) -> str:
    """Coarse category used only for window selection and plot colours.

    Returns ``scored_stage``, ``unscored``, ``movement`` or ``other``. The
    original description is never rewritten.
    """
    if _SCORED_STAGE_RE.match(description):
        return "scored_stage"
    if description == "Sleep stage ?":
        return "unscored"
    if description == "Movement time":
        return "movement"
    return "other"


@dataclass(frozen=True)
class WindowSelection:
    kind: str  # "transition", "scored_interval" or "none"
    start_seconds: float | None
    stop_seconds: float | None
    reason: str
    transition_seconds: float | None = None
    from_index: int | None = None
    to_index: int | None = None
    n_transitions_in_window: int = 0


def select_transition_window(
    intervals: Sequence[AnnotationInterval],
    recording_duration: float,
    window_seconds: float = 240.0,
    tolerance: float = TIME_TOLERANCE_SECONDS,
) -> WindowSelection:
    """Choose a plot window from annotation timing alone.

    Candidates are boundaries between two contiguous scored-stage intervals
    with different descriptions. The window is centred on the boundary and is
    accepted only if it lies inside the recording and is completely covered by
    scored-stage intervals (no movement, unscored, other or missing spans).
    The chronologically first candidate whose window contains exactly one
    stage change is preferred; otherwise the first accepted candidate. If no
    transition qualifies, the first scored interval long enough to hold the
    window is used. Signal values are never consulted.
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    ordered = _valid_sorted(intervals)
    half = window_seconds / 2.0
    accepted: list[WindowSelection] = []

    for previous, current in zip(ordered, ordered[1:]):
        if classify_description(previous.description) != "scored_stage":
            continue
        if classify_description(current.description) != "scored_stage":
            continue
        if previous.description == current.description:
            continue
        if abs(current.onset_seconds - previous.end_seconds) > tolerance:
            continue
        boundary = current.onset_seconds
        start, stop = boundary - half, boundary + half
        if start < -tolerance or stop > recording_duration + tolerance:
            continue
        overlapping = [
            i for i in ordered if i.end_seconds > start + tolerance and i.onset_seconds < stop - tolerance
        ]
        if any(classify_description(i.description) != "scored_stage" for i in overlapping):
            continue
        covered = union_coverage(overlapping, start, stop)["covered_seconds"]
        if covered < window_seconds - tolerance:
            continue
        changes = sum(
            1
            for a, b in zip(overlapping, overlapping[1:])
            if a.description != b.description and start + tolerance < b.onset_seconds < stop - tolerance
        )
        accepted.append(
            WindowSelection(
                kind="transition",
                start_seconds=start,
                stop_seconds=stop,
                reason="",
                transition_seconds=boundary,
                from_index=previous.index,
                to_index=current.index,
                n_transitions_in_window=changes,
            )
        )

    def _with_reason(selection: WindowSelection, reason: str) -> WindowSelection:
        return replace(selection, reason=reason)

    for selection in accepted:
        if selection.n_transitions_in_window == 1:
            return _with_reason(
                selection,
                "chronologically first boundary between contiguous scored stages whose "
                f"centred {window_seconds:g} s window is fully scored and contains exactly one stage change",
            )
    if accepted:
        return _with_reason(
            accepted[0],
            "no window with exactly one stage change exists; using the chronologically first "
            f"fully scored {window_seconds:g} s window centred on a stage boundary",
        )

    for interval in ordered:
        if classify_description(interval.description) != "scored_stage":
            continue
        start = max(interval.onset_seconds, 0.0)
        stop = min(interval.end_seconds, recording_duration)
        if stop - start >= window_seconds - tolerance:
            centre = (start + stop) / 2.0
            return WindowSelection(
                kind="scored_interval",
                start_seconds=centre - half,
                stop_seconds=centre + half,
                reason=(
                    "no fully scored window centred on a stage transition was found; using the "
                    f"middle {window_seconds:g} s of the first sufficiently long scored interval"
                ),
                from_index=interval.index,
            )
    return WindowSelection(
        kind="none",
        start_seconds=None,
        stop_seconds=None,
        reason=f"no scored interval of at least {window_seconds:g} s lies inside the recording",
    )


def multiples_of(values: Iterable[float], step: float, tolerance: float = TIME_TOLERANCE_SECONDS) -> bool:
    """True if every finite value is an integer multiple of ``step``."""
    if not step > 0:
        return False
    for value in values:
        if not math.isfinite(value):
            continue
        remainder = abs(value / step - round(value / step)) * step
        if remainder > tolerance:
            return False
    return True


# ---------------------------------------------------------------------------
# 4. MNE helpers (lazy import)
# ---------------------------------------------------------------------------


class WarningLog:
    """Collect warnings emitted inside labelled blocks instead of losing them."""

    def __init__(self) -> None:
        self.records: list[dict[str, str]] = []

    @contextmanager
    def capture(self, context: str) -> Iterator[None]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                yield
            finally:
                for item in caught:
                    self.records.append(
                        {
                            "context": context,
                            "category": item.category.__name__,
                            "message": str(item.message),
                        }
                    )

    def deduplicated(self) -> list[dict[str, Any]]:
        counts: dict[tuple[str, str, str], int] = {}
        for record in self.records:
            key = (record["context"], record["category"], record["message"])
            counts[key] = counts.get(key, 0) + 1
        return [
            {"context": c, "category": k, "message": m, "count": n}
            for (c, k, m), n in counts.items()
        ]


def load_raw_lazy(psg_path: str | Path, log: WarningLog):
    """Open the PSG with MNE without preloading signal data."""
    import mne

    kwargs: dict[str, Any] = {"preload": False}
    if "verbose" in inspect.signature(mne.io.read_raw_edf).parameters:
        kwargs["verbose"] = "WARNING"
    with log.capture("mne.io.read_raw_edf(preload=False)"):
        return mne.io.read_raw_edf(str(psg_path), **kwargs)


def reader_inferred_types(psg_path: str | Path, log: WarningLog) -> dict[str, Any] | None:
    """Channel names/types MNE infers from EDF labels, if the option exists.

    Returns ``None`` when the installed MNE has no ``infer_types`` parameter.
    """
    import mne

    parameters = inspect.signature(mne.io.read_raw_edf).parameters
    if "infer_types" not in parameters:
        return None
    kwargs: dict[str, Any] = {"preload": False, "infer_types": True}
    if "verbose" in parameters:
        kwargs["verbose"] = "ERROR"
    # Warnings here duplicate those of the primary read; record them under a
    # separate context so they are not mistaken for additional problems.
    with log.capture("mne.io.read_raw_edf(preload=False, infer_types=True) [type probe]"):
        raw = mne.io.read_raw_edf(str(psg_path), **kwargs)
    return {"names": list(raw.ch_names), "types": list(raw.get_channel_types())}


def load_annotations(hypnogram_path: str | Path, log: WarningLog):
    import mne

    with log.capture("mne.read_annotations"):
        return mne.read_annotations(str(hypnogram_path))


_FIFF_UNIT_RE = re.compile(r"\((FIFF_UNIT_\w+)\)")


def reader_channel_info(raw) -> list[dict[str, Any]]:
    """Name, type and unit label MNE reports for each exposed channel."""
    types = raw.get_channel_types()
    info = []
    for channel, channel_type in zip(raw.info["chs"], types):
        unit_match = _FIFF_UNIT_RE.search(repr(channel["unit"]))
        unit_label = unit_match.group(1).replace("FIFF_UNIT_", "") if unit_match else str(int(channel["unit"]))
        info.append(
            {
                "name": channel["ch_name"],
                "type": channel_type,
                "unit_label": unit_label,
                "unit_multiplier_exponent": int(channel["unit_mul"]),
            }
        )
    return info


def probe_reader_grid(
    raw,
    psg_path: str | Path,
    header: EdfHeader,
    start_record: int,
    stop_record: int,
    log: WarningLog,
    relative_tolerance: float = 1e-9,
) -> list[dict[str, Any]]:
    """Compare MNE's output with stored samples over whole data records.

    For every EDF signal this measures, without assuming MNE internals:

    * the factor between reader values and header physical values;
    * whether stored samples reappear unchanged at their native sample times;
    * for signals stored below the reader's rate, whether the values in
      between follow sample-and-hold, linear interpolation or neither;
    * whether a lazy read that starts mid-record returns the same values as
      the record-aligned read (low-rate signals only).
    """
    reader_rate = float(raw.info["sfreq"])
    grid_per_record = reader_rate * header.record_duration
    results = []
    for signal in header.signals:
        entry: dict[str, Any] = {
            "edf_label": signal.label,
            "probe_records": [start_record, stop_record],
            "exposed_by_reader": signal.label in raw.ch_names,
        }
        results.append(entry)
        if not entry["exposed_by_reader"]:
            entry["note"] = "reader does not expose a channel with this exact label"
            continue
        native = read_native_samples(psg_path, header, signal.index, start_record, stop_record)
        factor = reader_rate / native.sampling_rate
        entry["upsampling_factor"] = factor
        if abs(grid_per_record - round(grid_per_record)) > 1e-9 or abs(factor - round(factor)) > 1e-9 or factor < 1:
            entry["note"] = "reader grid is not an integer multiple of the native rate; not probed"
            continue
        factor_int = int(round(factor))
        grid = int(round(grid_per_record))
        pick = raw.ch_names.index(signal.label)
        with log.capture("raw.get_data [reader-grid probe, record-aligned]"):
            reader_values = raw.get_data(picks=[pick], start=start_record * grid, stop=stop_record * grid)[0]
        at_native = reader_values[::factor_int]
        if at_native.size != native.physical.size:
            entry["note"] = "unexpected sample count returned by the reader; not probed"
            continue

        denominator = float(np.dot(native.physical, native.physical))
        if denominator == 0.0:
            entry["note"] = "stored samples are all zero in the probe window; scale undetermined"
            continue
        scale = float(np.dot(at_native, native.physical) / denominator)
        scaled_native = scale * native.physical
        reference = float(np.max(np.abs(scaled_native)))
        residual = float(np.max(np.abs(at_native - scaled_native)))
        entry["reader_to_physical_scale"] = scale
        entry["max_abs_residual_at_native_times"] = residual
        entry["native_samples_preserved"] = bool(
            reference > 0 and residual <= relative_tolerance * reference
        )

        if factor_int == 1:
            entry["interpolation"] = "none"
            continue

        peak_to_peak = float(np.ptp(scaled_native))
        if peak_to_peak == 0.0:
            entry["interpolation"] = "undetermined"
            entry["note"] = "stored samples are constant in the probe window"
        else:
            hold = np.repeat(scaled_native, factor_int)
            usable = (native.physical.size - 1) * factor_int + 1
            linear = np.interp(
                np.arange(usable) / reader_rate,
                np.arange(native.physical.size) / native.sampling_rate,
                scaled_native,
            )
            deviation_hold = float(np.max(np.abs(reader_values - hold)) / peak_to_peak)
            deviation_linear = float(np.max(np.abs(reader_values[:usable] - linear)) / peak_to_peak)
            entry["max_deviation_from_sample_and_hold_rel_ptp"] = deviation_hold
            entry["max_deviation_from_linear_rel_ptp"] = deviation_linear
            if deviation_hold <= relative_tolerance:
                entry["interpolation"] = "sample_and_hold"
            elif deviation_linear <= relative_tolerance:
                entry["interpolation"] = "linear"
            else:
                entry["interpolation"] = "other"

        if stop_record - start_record >= 2:
            offset = grid // 2
            with log.capture("raw.get_data [reader-grid probe, mid-record start]"):
                shifted = raw.get_data(
                    picks=[pick],
                    start=start_record * grid + offset,
                    stop=start_record * grid + offset + grid,
                )[0]
            reference_slice = reader_values[offset : offset + grid]
            slice_scale = float(np.max(np.abs(reference_slice)))
            difference = float(np.max(np.abs(shifted - reference_slice)))
            entry["mid_record_read"] = {
                "returned_all_zeros": bool(np.all(shifted == 0)),
                "reference_all_zeros": bool(np.all(reference_slice == 0)),
                "max_abs_difference_rel_peak": (difference / slice_scale) if slice_scale > 0 else None,
            }
    return results


def attach_annotations(raw, intervals: Sequence[AnnotationInterval], log: WarningLog) -> list[dict[str, Any]]:
    """Attach annotations to ``raw`` (in memory) and report what MNE kept.

    Onsets must already be elapsed seconds from the first sample of ``raw``.
    Returns the attached annotations so they can be compared with the source
    table; MNE may clip or drop out-of-range intervals when attaching.
    """
    import mne

    annotations = mne.Annotations(
        onset=[i.onset_seconds for i in intervals],
        duration=[i.duration_seconds for i in intervals],
        description=[i.description for i in intervals],
        orig_time=None,
    )
    with log.capture("raw.set_annotations"):
        raw.set_annotations(annotations)
    attached = raw.annotations
    return [
        {
            "onset_seconds": float(onset),
            "duration_seconds": float(duration),
            "description": str(description),
        }
        for onset, duration, description in zip(attached.onset, attached.duration, attached.description)
    ]


def compare_attached(
    intervals: Sequence[AnnotationInterval],
    attached: Sequence[dict[str, Any]],
    tolerance: float = TIME_TOLERANCE_SECONDS,
) -> dict[str, Any]:
    """Describe how attached annotations differ from the source table."""
    result: dict[str, Any] = {
        "n_source": len(intervals),
        "n_attached": len(attached),
        "modified": [],
    }
    if len(intervals) != len(attached):
        result["preserved_exactly"] = False
        result["note"] = "the reader kept a different number of annotations; per-interval comparison skipped"
        return result
    ordered = sorted(intervals, key=lambda i: i.onset_seconds)  # stable, like MNE's onset sort
    for source, kept in zip(ordered, attached):
        same = (
            source.description == kept["description"]
            and abs(source.onset_seconds - kept["onset_seconds"]) <= tolerance
            and abs(source.duration_seconds - kept["duration_seconds"]) <= tolerance
        )
        if not same:
            result["modified"].append(
                {
                    "index": source.index,
                    "description": source.description,
                    "source_onset_seconds": source.onset_seconds,
                    "source_duration_seconds": source.duration_seconds,
                    "attached_onset_seconds": kept["onset_seconds"],
                    "attached_duration_seconds": kept["duration_seconds"],
                    "attached_description": kept["description"],
                }
            )
    result["preserved_exactly"] = not result["modified"]
    return result
