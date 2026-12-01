#!/usr/bin/env python
"""Inspect one Sleep-EDF recording and its sleep-stage annotations.

Usage::

    uv run python scripts/inspect_sleep_edf.py \
        --data-root /path/to/sleep-edfx \
        --output-dir artifacts/sleep_edf_inspection

The data root may instead be supplied through ``SLEEP_EDF_ROOT``. A specific
pair can be forced with ``--psg`` / ``--hypnogram``.

This script only inspects: it does not filter, resample, normalise, tokenise
or otherwise preprocess signals, and it opens source files read-only.

Exit codes: 0 = inspection completed, 2 = stopped (missing data, pairing
problem, or files that do not line up); see the message and the report.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.data import sleep_edf as se  # noqa: E402

ENV_VAR = "SLEEP_EDF_ROOT"
ROOT_PLACEHOLDER = f"<{ENV_VAR}>"

STAGE_COLOURS = {
    "Sleep stage W": "#f2c14e",
    "Sleep stage 1": "#a9d6f5",
    "Sleep stage 2": "#5fa8e0",
    "Sleep stage 3": "#2f6fba",
    "Sleep stage 4": "#1c3f87",
    "Sleep stage R": "#e2583e",
    "Sleep stage ?": "#bdbdbd",
    "Movement time": "#8d6e63",
}
DARK_STAGES = {"Sleep stage 3", "Sleep stage 4", "Movement time"}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


class Checks:
    """Ordered list of check outcomes.

    Status values: ``passed``, ``warning``, ``failed``, ``info`` (measured, no
    pass/fail criterion) and ``not_checked``.
    """

    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def add(self, name: str, status: str, detail: str) -> None:
        self.items.append({"name": name, "status": status, "detail": detail})


def fmt(value: Any) -> str:
    """Compact number formatting for reports."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.10g}"
    return str(value)


def hms(seconds: float) -> str:
    total = int(round(seconds))
    return f"{total // 3600:02d}:{total % 3600 // 60:02d}:{total % 60:02d}"


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else str(number)
    if isinstance(value, (Path, datetime)):
        return str(value)
    return value


def portable_path(path: Path, data_root: Path | None) -> str:
    """Path relative to the data root when possible, otherwise the filename."""
    if data_root is not None:
        try:
            return path.resolve().relative_to(data_root.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


def scrub(text: str, data_root: Path | None) -> str:
    """Remove local absolute path prefixes from free text (e.g. warnings)."""
    if data_root is not None:
        for candidate in {str(data_root), str(data_root.resolve())}:
            text = text.replace(candidate, ROOT_PLACEHOLDER)
    return text.replace(str(Path.home()), "~")


def describe_change(item: dict[str, Any]) -> str:
    """Say which fields of an annotation the reader changed when attaching it."""
    changes = []
    for key, unit in (("onset", " s"), ("duration", " s")):
        source, attached = item[f"source_{key}_seconds"], item[f"attached_{key}_seconds"]
        if abs(source - attached) > se.TIME_TOLERANCE_SECONDS:
            changes.append(f"{key} {fmt(source)} → {fmt(attached)}{unit}")
    if item["description"] != item["attached_description"]:
        changes.append(f"description → '{item['attached_description']}'")
    return ", ".join(changes) if changes else "changed within tolerance"


def md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in rows]
    return lines


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def resolve_selection(args: argparse.Namespace) -> tuple[se.RecordingPair, dict[str, Any], Path | None]:
    """Return ``(pair, selection_info, data_root)`` or raise a SleepEdfError."""
    root_source = None
    data_root: Path | None = None
    if args.data_root:
        data_root, root_source = Path(args.data_root).expanduser(), "--data-root"
    elif os.environ.get(ENV_VAR):
        data_root, root_source = Path(os.environ[ENV_VAR]).expanduser(), ENV_VAR

    info: dict[str, Any] = {"data_root_source": root_source}

    if args.psg or args.hypnogram:
        pair = se.resolve_override(
            Path(args.psg).expanduser() if args.psg else None,
            Path(args.hypnogram).expanduser() if args.hypnogram else None,
        )
        both = bool(args.psg and args.hypnogram)
        info["mode"] = "explicit pair (--psg and --hypnogram)" if both else "explicit file, counterpart looked up in the same directory"
        info["justification"] = [
            (
                "Both files were named explicitly by the user."
                if both
                else "One file was named explicitly; exactly one counterpart with the same "
                "recording identifier exists in its directory."
            ),
            (
                f"Filenames follow the Sleep-EDF convention and share recording id {pair.recording_id}."
                if pair.filename_validated
                else "Filenames do not follow the Sleep-EDF convention, so the pairing could NOT be "
                "validated by name; rely on the header checks below."
            ),
        ]
        return pair, info, data_root

    if data_root is None:
        raise se.DataNotFoundError(
            "No Sleep-EDF data location is configured. Provide one of:\n"
            f"  --data-root /path/to/sleep-edfx          (or set {ENV_VAR}=/path/to/sleep-edfx)\n"
            "  --psg /path/to/<id>0-PSG.edf --hypnogram /path/to/<id>?-Hypnogram.edf\n"
            "Needed beneath the root: at least one Sleep Cassette PSG file and its matching "
            "hypnogram, e.g. sleep-cassette/SC4001E0-PSG.edf and "
            "sleep-cassette/SC4001EC-Hypnogram.edf from PhysioNet sleep-edfx 1.0.0. "
            "Nothing is downloaded automatically."
        )

    files = se.discover_candidate_files(data_root)
    pairing = se.pair_recordings(files)
    pair = se.select_pair(pairing, study="SC")
    sc_pairs = [p for p in pairing.pairs if p.study == "SC"]
    info["mode"] = "automatic"
    info["rule"] = (
        "Among valid Sleep Cassette (SC) pairs beneath the data root, take the one whose PSG "
        "path sorts first. Telemetry (ST) recordings are not considered."
    )
    info["candidates"] = {
        "n_psg_files": sum(1 for f in files if f.name.endswith(se.PSG_SUFFIX)),
        "n_hypnogram_files": sum(1 for f in files if f.name.endswith(se.HYPNOGRAM_SUFFIX)),
        "n_valid_pairs": len(pairing.pairs),
        "n_valid_sc_pairs": len(sc_pairs),
        "psg_without_hypnogram": [portable_path(p, data_root) for p in pairing.psg_without_hypnogram],
        "hypnogram_without_psg": [portable_path(p, data_root) for p in pairing.hypnogram_without_psg],
        "ambiguous": [
            {
                "recording_id": issue.recording_id,
                "reason": issue.reason,
                "files": [portable_path(p, data_root) for p in issue.files],
            }
            for issue in pairing.ambiguous
        ],
        "unrecognized": [portable_path(p, data_root) for p in pairing.unrecognized],
    }
    info["justification"] = [
        f"Both filenames follow the Sleep-EDF convention and share recording id {pair.recording_id} "
        "(study, series, subject, night) and the same seventh character.",
        "The PSG has '0' as eighth character; the hypnogram has scorer code "
        f"{pair.scorer!r} there, so the hypnogram name was found by identifier, not by suffix replacement.",
        "Exactly one PSG and exactly one hypnogram with this recording id exist in the directory.",
    ]
    return pair, info, data_root


# ---------------------------------------------------------------------------
# File-level checks
# ---------------------------------------------------------------------------


def describe_file(path: Path, header: se.EdfHeader, data_root: Path | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": portable_path(path, data_root),
        "size_bytes": header.file_size,
        "size_implied_by_header": header.expected_file_size,
        "sha256": se.sha256_of_file(path),
        "manifest": None,
        "manifest_sha256_match": None,
    }
    # Look for a checksum manifest next to the file or in its ancestors, never
    # above the configured data root.
    resolved = path.resolve()
    limit = data_root.resolve() if data_root is not None else resolved.parent
    for directory in [resolved.parent, *resolved.parent.parents]:
        manifest = directory / "SHA256SUMS.txt"
        if manifest.is_file():
            relative = resolved.relative_to(directory).as_posix()
            expected = se.lookup_manifest_sha256(manifest, relative)
            if expected is not None:
                info["manifest"] = portable_path(manifest, data_root)
                info["manifest_sha256_match"] = expected == info["sha256"]
                break
        if directory == limit or limit not in directory.parents:
            break
    return info


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


def choose_plot_signals(header: se.EdfHeader, include_emg: bool) -> list[tuple[se.EdfSignalHeader, str]]:
    """Signals to plot, chosen from EDF label text: all EEG, first EOG, optional EMG."""
    chosen = [(s, "EEG") for s in header.signals if s.label.upper().startswith("EEG")]
    eog = [s for s in header.signals if s.label.upper().startswith("EOG")]
    if eog:
        chosen.append((eog[0], "EOG"))
    if include_emg:
        emg = [s for s in header.signals if s.label.upper().startswith("EMG")]
        if emg:
            chosen.append((emg[0], "EMG"))
    return chosen


def make_plot(
    figure_path: Path,
    pair: se.RecordingPair,
    raw,
    psg_header: se.EdfHeader,
    probe_by_label: dict[str, dict[str, Any]],
    table: Sequence[se.AnnotationInterval],
    window: se.WindowSelection,
    include_emg: bool,
    log: se.WarningLog,
) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    w0, w1 = float(window.start_seconds), float(window.stop_seconds)
    reader_rate = float(raw.info["sfreq"])
    record_duration = psg_header.record_duration
    first_record = max(0, int(math.floor(w0 / record_duration)))
    last_record = min(psg_header.n_records, int(math.ceil(w1 / record_duration)))
    signals = choose_plot_signals(psg_header, include_emg)
    by_index = {i.index: i for i in table}

    in_window = [
        i for i in table if i.is_valid and i.end_seconds > w0 and i.onset_seconds < w1
    ]
    boundaries = sorted(
        {t for i in in_window for t in (i.onset_seconds, i.end_seconds) if w0 < t < w1}
    )

    n_rows = len(signals) + 1
    fig, axes = plt.subplots(
        n_rows,
        1,
        sharex=True,
        figsize=(15, 2.3 * len(signals) + 2.6),
        gridspec_kw={"height_ratios": [3] * len(signals) + [1.3]},
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    panels: list[dict[str, Any]] = []

    for axis, (signal, role) in zip(axes, signals):
        native_rate = se.native_sampling_rate(signal.samples_per_record, record_duration)
        probe = probe_by_label.get(signal.label, {})
        unit = signal.physical_dimension or "no unit in EDF header"
        native = se.read_native_samples(pair.psg, psg_header, signal.index, first_record, last_record)
        panel: dict[str, Any] = {
            "edf_label": signal.label,
            "role": role,
            "native_sampling_rate_hz": native_rate,
            "displayed_unit": unit,
            "edf_prefiltering": signal.prefiltering,
        }
        use_reader = (
            native_rate == reader_rate
            and probe.get("native_samples_preserved") is True
            and probe.get("interpolation") == "none"
            and signal.label in raw.ch_names
        )
        if use_reader:
            scale = probe["reader_to_physical_scale"]
            start, stop = int(round(w0 * reader_rate)), int(round(w1 * reader_rate))
            with log.capture("raw.get_data [plot window, channels stored at the reader rate]"):
                values = raw.get_data(picks=[raw.ch_names.index(signal.label)], start=start, stop=stop)[0]
            displayed = values / scale
            times = np.arange(start, stop) / reader_rate
            offset = start - first_record * signal.samples_per_record
            stored = native.physical[offset : offset + displayed.size]
            difference = float(np.max(np.abs(displayed - stored))) if stored.size == displayed.size else None
            panel.update(
                {
                    "source": "MNE reader (lazy read of the window)",
                    "reader_to_physical_scale": scale,
                    "n_samples": int(displayed.size),
                    "max_abs_difference_from_stored_samples": difference,
                }
            )
            axis.plot(times, displayed, color="#1f3b57", linewidth=0.6)
            note = (
                f"stored at {native_rate:g} Hz = reader grid (no interpolation); MNE values "
                f"÷ {scale:g} → {unit}"
            )
        else:
            mask = (native.times >= w0) & (native.times < w1)
            times, displayed = native.times[mask], native.physical[mask]
            panel.update(
                {
                    "source": "stored EDF samples decoded directly (not the reader's interpolated grid)",
                    "n_samples": int(displayed.size),
                }
            )
            axis.plot(times, displayed, color="#7a7a7a", linewidth=0.6, alpha=0.7)
            axis.plot(times, displayed, linestyle="none", marker="o", markersize=2.6, color="#8c2d04")
            note = (
                f"stored samples at native {native_rate:g} Hz (markers); connecting line is a visual "
                "guide only, not signal content"
            )
        if role == "EMG":
            if "rectif" in signal.prefiltering.lower():
                status = "rectified + low-pass filtered envelope per EDF header, not a raw EMG waveform"
            else:
                status = "raw-signal vs envelope status is not stated in the EDF header"
            panel["emg_status"] = status
            note += f"\nEDF prefilter field: '{signal.prefiltering}' → {status}"
        panel["annotation"] = note
        # Placed above the axes so the note never covers data.
        axis.set_title(note, loc="left", fontsize=7.5, pad=3)
        axis.set_ylabel(f"{signal.label}\n({unit})", fontsize=9)
        axis.grid(True, axis="y", linewidth=0.3, alpha=0.5)
        for boundary in boundaries:
            axis.axvline(boundary, color="black", linestyle="--", linewidth=0.9)
        panels.append(panel)

    strip = axes[-1]
    clipped_indices = []
    for interval in in_window:
        left, right = max(interval.onset_seconds, w0), min(interval.end_seconds, w1)
        clipped = left > interval.onset_seconds or right < interval.end_seconds
        if clipped:
            clipped_indices.append(interval.index)
        colour = STAGE_COLOURS.get(interval.description, "#d9d9d9")
        strip.axvspan(left, right, facecolor=colour, edgecolor="black", linewidth=0.8)
        strip.text(
            (left + right) / 2,
            0.5,
            f"{interval.description}\nannotation #{interval.index}: "
            f"{interval.onset_seconds:g}–{interval.end_seconds:g} s",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white" if interval.description in DARK_STAGES else "black",
            clip_on=True,
        )
    for boundary in boundaries:
        strip.axvline(boundary, color="black", linestyle="--", linewidth=0.9)
    strip.set_ylim(0, 1)
    strip.set_yticks([])
    strip.set_ylabel("Hypnogram\nannotation", fontsize=9)
    strip.set_xlim(w0, w1)
    strip.set_xlabel("Elapsed time from recording start (s)")
    strip.xaxis.set_major_locator(MultipleLocator(30 if (w1 - w0) <= 600 else 60))

    title = (
        f"Sleep-EDF {pair.psg.name} with {pair.hypnogram.name}\n"
        f"{w0:g}–{w1:g} s elapsed from recording start (= {hms(w0)}–{hms(w1)} h:m:s elapsed, not clock time)"
    )
    if window.kind == "transition":
        before, after = by_index[window.from_index], by_index[window.to_index]
        title += (
            f"; annotated transition '{before.description}' → '{after.description}' "
            f"at {window.transition_seconds:g} s"
        )
    else:
        title += f"; within '{by_index[window.from_index].description}' (no suitable transition window)"
    fig.suptitle(title, fontsize=11)
    fig.text(
        0.5,
        -0.01,
        "No filtering, resampling or amplitude normalisation applied by this script; y-axes are "
        "autoscaled independently per panel. Dashed lines mark annotation boundaries. Strip "
        "intervals are clipped to the window for display only; labels give the original onset–end.",
        ha="center",
        va="top",
        fontsize=7.5,
    )
    fig.savefig(figure_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "file": figure_path.name,
        "window_start_seconds": w0,
        "window_stop_seconds": w1,
        "panels": panels,
        "annotation_indices_shown": [i.index for i in in_window],
        "annotation_indices_clipped_for_display": clipped_indices,
        "boundaries_shown_seconds": boundaries,
        "amplitude_scaling": "matplotlib autoscale per panel; no normalisation",
    }


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------


def run_inspection(
    pair: se.RecordingPair,
    selection: dict[str, Any],
    data_root: Path | None,
    output_dir: Path,
    window_seconds: float,
    include_emg: bool,
    invocation: str,
) -> int:
    import matplotlib
    import mne
    import scipy

    output_dir.mkdir(parents=True, exist_ok=True)
    log = se.WarningLog()
    checks = Checks()
    fatal: str | None = None

    # -- Headers and files --------------------------------------------------
    psg_header = se.read_edf_header(pair.psg)
    hyp_header = se.read_edf_header(pair.hypnogram)
    files = {
        "psg": describe_file(pair.psg, psg_header, data_root),
        "hypnogram": describe_file(pair.hypnogram, hyp_header, data_root),
    }
    selection = {
        **selection,
        "recording_id": pair.recording_id,
        "study": pair.study,
        "hypnogram_scorer_code": pair.scorer,
        "psg": files["psg"]["path"],
        "hypnogram": files["hypnogram"]["path"],
    }
    checks.add(
        "pairing_by_filename",
        "passed" if pair.filename_validated else "warning",
        (
            f"{pair.psg.name} and {pair.hypnogram.name} share recording id {pair.recording_id} "
            "under the Sleep-EDF naming convention."
            if pair.filename_validated
            else "Filenames do not follow the Sleep-EDF convention; pairing not validated by name."
        ),
    )
    for role, header in (("psg", psg_header), ("hypnogram", hyp_header)):
        expected = header.expected_file_size
        checks.add(
            f"{role}_file_size_matches_header",
            "not_checked" if expected is None else ("passed" if expected == header.file_size else "failed"),
            f"file is {header.file_size} bytes; header implies {fmt(expected)} bytes.",
        )
        if expected is not None and expected != header.file_size:
            fatal = fatal or (
                f"{files[role]['path']} is {header.file_size} bytes but its header implies {expected}; "
                "the file may be truncated or still downloading."
            )
        match = files[role]["manifest_sha256_match"]
        checks.add(
            f"{role}_sha256_matches_manifest",
            "not_checked" if match is None else ("passed" if match else "failed"),
            (
                "no SHA256SUMS.txt entry found for this file beneath the data root."
                if match is None
                else f"SHA-256 {'matches' if match else 'DOES NOT match'} {files[role]['manifest']}."
            ),
        )
        if match is False:
            fatal = fatal or f"{files[role]['path']} does not match its published SHA-256 checksum."

    same_patient = psg_header.patient_field == hyp_header.patient_field
    same_recording = psg_header.recording_field == hyp_header.recording_field
    checks.add(
        "header_identification_fields_match",
        "passed" if same_patient and same_recording else "warning",
        f"EDF 'local patient identification' fields identical: {fmt(same_patient)}; "
        f"'local recording identification' fields identical: {fmt(same_recording)} "
        "(compared in memory; values are not exported).",
    )

    # -- Time origins ---------------------------------------------------------
    psg_start, psg_start_note = se.parse_edf_start(
        psg_header.start_date_field, psg_header.start_time_field, psg_header.recording_field
    )
    hyp_start, hyp_start_note = se.parse_edf_start(
        hyp_header.start_date_field, hyp_header.start_time_field, hyp_header.recording_field
    )
    if psg_start is not None and hyp_start is not None:
        origin_offset = (hyp_start - psg_start).total_seconds()
        origin_basis = (
            "absolute: start date/time fields of the PSG and hypnogram EDF headers "
            "(timezone-naive clock times from the same recording system)"
        )
        checks.add(
            "time_origins_from_headers",
            "passed" if origin_offset == 0 else "warning",
            f"PSG header start {psg_start.isoformat()}, hypnogram header start {hyp_start.isoformat()}; "
            f"hypnogram origin minus recording origin = {fmt(origin_offset)} s."
            + ("" if origin_offset == 0 else " A non-zero offset is unusual for Sleep-EDF; review before relying on it."),
        )
    else:
        origin_offset = 0.0
        origin_basis = (
            "ASSUMED dataset-relative convention: annotation onsets are taken as seconds from the "
            "first PSG sample because header start times could not be parsed"
        )
        checks.add(
            "time_origins_from_headers",
            "warning",
            f"header start times could not be compared (PSG: {psg_start_note}; hypnogram: {hyp_start_note}); "
            "falling back to the assumption that both files share one origin.",
        )

    # -- Recording via MNE ----------------------------------------------------
    raw = se.load_raw_lazy(pair.psg, log)
    reader_rate = float(raw.info["sfreq"])
    n_times = int(raw.n_times)
    duration = n_times / reader_rate
    meas_date = raw.info["meas_date"]
    header_duration = psg_header.duration_seconds
    checks.add(
        "reader_duration_matches_header",
        "not_checked"
        if header_duration is None
        else ("passed" if abs(header_duration - duration) < 1e-9 else "failed"),
        f"reader: {n_times} samples / {fmt(reader_rate)} Hz = {fmt(duration)} s; "
        f"header: {psg_header.n_records} records x {fmt(psg_header.record_duration)} s = {fmt(header_duration)} s.",
    )
    if meas_date is not None and psg_start is not None:
        same_clock = meas_date.replace(tzinfo=None) == psg_start
        checks.add(
            "reader_start_matches_header",
            "passed" if same_clock else "warning",
            f"MNE meas_date {meas_date.isoformat()} vs header {psg_start.isoformat()} (clock fields "
            f"{'agree' if same_clock else 'differ'}).",
        )

    # -- Channels ---------------------------------------------------------------
    reader_info = {c["name"]: c for c in se.reader_channel_info(raw)}
    inferred = se.reader_inferred_types(pair.psg, log)
    inferred_aligned = inferred is not None and len(inferred["names"]) == len(raw.ch_names)
    native_rates: dict[str, float | None] = {}
    for signal in psg_header.signals:
        try:
            native_rates[signal.label] = se.native_sampling_rate(
                signal.samples_per_record, psg_header.record_duration
            )
        except ValueError:
            native_rates[signal.label] = None
    distinct_rates = sorted({r for r in native_rates.values() if r is not None})
    checks.add(
        "native_rates_from_edf_header",
        "passed" if all(r is not None for r in native_rates.values()) else "warning",
        f"native rates (Hz) computed as samples-per-record / record duration: {', '.join(fmt(r) for r in distinct_rates)}; "
        f"reader grid: {fmt(reader_rate)} Hz.",
    )

    # -- Annotations ------------------------------------------------------------
    annotations = se.load_annotations(pair.hypnogram, log)
    table = se.build_annotation_table(
        annotations.onset, annotations.duration, annotations.description, origin_offset
    )
    invalid = se.find_invalid_durations(table)
    zero_length = se.find_zero_durations(table)
    gaps, overlaps = se.find_gaps_and_overlaps(table)
    out_of_range = se.find_out_of_range(table, 0.0, duration)
    coverage = se.union_coverage(table, 0.0, duration)
    scored = [i for i in table if se.classify_description(i.description) == "scored_stage"]
    scored_coverage = se.union_coverage(scored, 0.0, duration)
    valid = [i for i in table if i.is_valid]
    by_description = se.summarize_by_description(table)
    record_step = psg_header.record_duration if psg_header.record_duration > 0 else float("nan")

    checks.add(
        "annotation_durations_valid",
        "passed" if not invalid else "failed",
        f"{len(invalid)} of {len(table)} intervals have negative or non-finite timing; "
        f"{len(zero_length)} have zero duration.",
    )
    checks.add(
        "annotation_gaps",
        "passed" if not gaps else "warning",
        f"{len(gaps)} gap(s) between consecutive intervals"
        + (f", totalling {fmt(sum(g['duration_seconds'] for g in gaps))} s." if gaps else "."),
    )
    checks.add(
        "annotation_overlaps",
        "passed" if not overlaps else "warning",
        f"{len(overlaps)} overlapping interval pair(s)"
        + (f", totalling {fmt(sum(o['duration_seconds'] for o in overlaps))} s." if overlaps else "."),
    )
    checks.add(
        "annotations_within_signal_timeline",
        "passed" if not out_of_range else "warning",
        (
            "all annotation intervals lie inside the signal timeline."
            if not out_of_range
            else "; ".join(
                f"annotation #{o['index']} '{o['description']}' [{fmt(o['onset_seconds'])}, {fmt(o['end_seconds'])}] s is "
                f"{o['relation'].replace('_', ' ')} the signal timeline [0, {fmt(duration)}) s "
                f"({fmt(o['seconds_before_start'] + o['seconds_after_end'])} s outside)"
                for o in out_of_range
            )
            + ". Kept unchanged in annotations.csv."
        ),
    )
    checks.add(
        "annotation_coverage",
        "info",
        f"union of valid intervals covers {fmt(coverage['covered_seconds'])} of {fmt(duration)} s "
        f"({coverage['fraction']:.6f}); scored-stage intervals alone cover {scored_coverage['fraction']:.6f}.",
    )
    checks.add(
        "annotation_epoch_grid",
        "info",
        f"all onsets are multiples of the PSG data-record duration ({fmt(record_step)} s): "
        f"{fmt(se.multiples_of([i.onset_seconds for i in valid], record_step))}; all durations are: "
        f"{fmt(se.multiples_of([i.duration_seconds for i in valid], record_step))}.",
    )
    overlaps_recording = coverage["covered_seconds"] > 0
    checks.add(
        "annotations_overlap_recording",
        "passed" if overlaps_recording else "failed",
        "annotation intervals overlap the signal timeline."
        if overlaps_recording
        else "no annotation interval overlaps the signal timeline.",
    )
    if not overlaps_recording:
        fatal = fatal or (
            "No annotation interval overlaps the recording timeline; the files appear mismatched "
            "or their time origins are not resolved."
        )

    # -- Window, reader probe, plot, attach --------------------------------------
    window = se.select_transition_window(table, duration, window_seconds)
    probe: list[dict[str, Any]] = []
    plot_info: dict[str, Any] | None = None
    attach_info: dict[str, Any] | None = None

    if fatal is None:
        record_duration = psg_header.record_duration
        if window.kind != "none":
            first = max(0, int(math.floor(window.start_seconds / record_duration)))
            last = min(psg_header.n_records, int(math.ceil(window.stop_seconds / record_duration)))
        else:
            first, last = 0, min(psg_header.n_records, 8)
        if last - first < 2:
            if last < psg_header.n_records:
                last += 1
            elif first > 0:
                first -= 1
        probe = se.probe_reader_grid(raw, pair.psg, psg_header, first, last, log)
        probe_by_label = {p["edf_label"]: p for p in probe}

        preserved = [p for p in probe if "native_samples_preserved" in p]
        not_preserved = [p["edf_label"] for p in preserved if not p["native_samples_preserved"]]
        checks.add(
            "reader_preserves_stored_samples",
            "warning" if not_preserved or len(preserved) < len(probe) else "passed",
            f"probe over data records [{first}, {last}): reader values at native sample times equal stored "
            f"samples x a constant factor for {len(preserved) - len(not_preserved)} of {len(probe)} signals"
            + (f"; differs for: {', '.join(not_preserved)}" if not_preserved else "")
            + ".",
        )
        interpolated = [p["edf_label"] for p in probe if p.get("interpolation") not in (None, "none")]
        checks.add(
            "reader_interpolation",
            "info",
            (
                f"reader places {len(interpolated)} lower-rate signal(s) on its {fmt(reader_rate)} Hz grid by "
                f"interpolation: {', '.join(interpolated)}."
                if interpolated
                else "no signal is stored below the reader's sampling grid."
            ),
        )
        unstable = [
            p["edf_label"]
            for p in probe
            if p.get("mid_record_read")
            and (
                p["mid_record_read"]["returned_all_zeros"] and not p["mid_record_read"]["reference_all_zeros"]
                or (p["mid_record_read"]["max_abs_difference_rel_peak"] or 0) > 1e-6
            )
        ]
        if any(p.get("mid_record_read") for p in probe):
            checks.add(
                "reader_lazy_read_window_independent",
                "warning" if unstable else "passed",
                (
                    "a lazy (preload=False) read starting mid-record returned different values than the "
                    f"record-aligned read for interpolated signal(s): {', '.join(unstable)}. Reader output for "
                    "these signals depends on the window requested."
                    if unstable
                    else "lazy reads starting mid-record matched record-aligned reads for interpolated signals."
                ),
            )

        checks.add(
            "plot_window_selected_from_annotations",
            "passed" if window.kind == "transition" else "warning",
            (
                f"{window.kind}: {fmt(window.start_seconds)}–{fmt(window.stop_seconds)} s; {window.reason}."
                if window.kind != "none"
                else f"no plot window: {window.reason}."
            ),
        )
        if window.kind != "none":
            plot_info = make_plot(
                output_dir / "inspection.png",
                pair,
                raw,
                psg_header,
                probe_by_label,
                table,
                window,
                include_emg,
                log,
            )
            differences = [
                p["max_abs_difference_from_stored_samples"]
                for p in plot_info["panels"]
                if "max_abs_difference_from_stored_samples" in p
            ]
            if differences:
                worst = None if any(d is None for d in differences) else max(differences)
                checks.add(
                    "plotted_reader_samples_equal_stored_samples",
                    "passed" if worst is not None and worst < 1e-6 else "warning",
                    f"{len(differences)} panel(s) drawn from MNE; largest |displayed - stored| = {fmt(worst)} "
                    "(in the displayed unit).",
                )

        # Attaching is deliberately the last step, after the origin relationship
        # and overlap have been checked above.
        attached = se.attach_annotations(raw, table, log)
        attach_info = se.compare_attached(table, attached)
        checks.add(
            "attach_annotations_to_raw",
            "passed" if attach_info["preserved_exactly"] else "warning",
            (
                f"raw.set_annotations kept all {attach_info['n_attached']} intervals unchanged."
                if attach_info["preserved_exactly"]
                else f"raw.set_annotations kept {attach_info['n_attached']} of {attach_info['n_source']} intervals and "
                f"altered {len(attach_info['modified'])}: "
                + "; ".join(f"#{m['index']} '{m['description']}' {describe_change(m)}" for m in attach_info["modified"])
                + ". This is the reader's in-memory behaviour; annotations.csv keeps the source values."
            ),
        )

    checks.add(
        "transition_visually_reviewed",
        "not_checked",
        "the script cannot judge the figure; a person must look at inspection.png to confirm the boundary "
        "is drawn where the table says and the panels are readable.",
    )
    checks.add(
        "physiological_validity_of_stage_labels",
        "not_checked",
        "all checks above are structural (file pairing, timing, sample values). None of them tests whether "
        "the scorer's stage labels are physiologically correct.",
    )

    # -- Assemble channel rows --------------------------------------------------
    probe_by_label = {p["edf_label"]: p for p in probe}
    channel_rows = []
    for position, signal in enumerate(psg_header.signals):
        info = reader_info.get(signal.label)
        probed = probe_by_label.get(signal.label, {})
        rate = native_rates[signal.label]
        label_tokens = signal.label.split()
        mid = probed.get("mid_record_read") or {}
        channel_rows.append(
            {
                "index": signal.index,
                "edf_label": signal.label,
                "edf_label_first_word": label_tokens[0] if len(label_tokens) > 1 else "",
                "edf_transducer": signal.transducer,
                "edf_physical_dimension": signal.physical_dimension,
                "edf_physical_min": signal.physical_min,
                "edf_physical_max": signal.physical_max,
                "edf_digital_min": signal.digital_min,
                "edf_digital_max": signal.digital_max,
                "edf_prefiltering": signal.prefiltering,
                "edf_samples_per_record": signal.samples_per_record,
                "edf_record_duration_seconds": psg_header.record_duration,
                "native_sampling_rate_hz": rate,
                "native_sample_count": signal.samples_per_record * psg_header.n_records,
                "reader_exposes_channel": info is not None,
                "reader_sampling_rate_hz": reader_rate if info else None,
                "reader_sample_count": n_times if info else None,
                "reader_upsampling_factor": (reader_rate / rate) if info and rate else None,
                "reader_type_default": info["type"] if info else None,
                "reader_type_inferred_from_label": inferred["types"][position] if inferred_aligned else None,
                "reader_name_when_inferring": inferred["names"][position] if inferred_aligned else None,
                "reader_unit_label": info["unit_label"] if info else None,
                "reader_to_physical_scale_measured": probed.get("reader_to_physical_scale"),
                "reader_preserves_stored_samples": probed.get("native_samples_preserved"),
                "reader_interpolation": probed.get("interpolation"),
                "reader_mid_record_read_all_zeros": mid.get("returned_all_zeros"),
            }
        )

    # -- Metadata ------------------------------------------------------------------
    status = "stopped" if fatal else "completed"
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "status": status,
        "stop_reason": fatal,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "invocation": invocation,
        "selection": selection,
        "files": files,
        "recording": {
            "source_filename": pair.psg.name,
            "edf_version_field": psg_header.version,
            "edf_reserved_field": psg_header.reserved,
            "start_datetime_header": psg_start.isoformat() if psg_start else None,
            "start_datetime_header_note": psg_start_note,
            "start_date_field_raw": psg_header.start_date_field,
            "start_time_field_raw": psg_header.start_time_field,
            "timezone_available": False,
            "timezone_note": (
                "EDF headers hold a local clock time with no timezone or UTC offset. MNE attaches "
                "tzinfo=UTC to meas_date as a storage convention; that is not evidence the recording "
                "started at that UTC time."
            ),
            "reader_meas_date": meas_date.isoformat() if meas_date is not None else None,
            "n_channels_edf_header": psg_header.n_signals,
            "n_channels_reader": len(raw.ch_names),
            "reader_sample_count": n_times,
            "reader_sampling_frequency_hz": reader_rate,
            "duration_seconds": duration,
            "duration_convention": (
                "duration = reader sample count / reader sampling frequency, i.e. the half-open "
                "timeline [0, duration); the last sample is at (n - 1) / sfreq = "
                f"{fmt((n_times - 1) / reader_rate)} s"
            ),
            "duration_hms": hms(duration),
            "edf_n_data_records": psg_header.n_records,
            "edf_record_duration_seconds": psg_header.record_duration,
            "edf_header_duration_seconds": header_duration,
            "native_sampling_rates_hz": distinct_rates,
            "reader_summary_filters_hz": {
                "highpass": float(raw.info["highpass"]),
                "lowpass": float(raw.info["lowpass"]),
                "note": "single values MNE derives for the whole recording; per-channel prefilter "
                "text is in channels.csv",
            },
        },
        "hypnogram": {
            "source_filename": pair.hypnogram.name,
            "edf_reserved_field": hyp_header.reserved,
            "start_datetime_header": hyp_start.isoformat() if hyp_start else None,
            "start_datetime_header_note": hyp_start_note,
            "signal_labels": [s.label for s in hyp_header.signals],
            "reader_annotation_orig_time": (
                annotations.orig_time.isoformat() if annotations.orig_time is not None else None
            ),
        },
        "timing": {
            "recording_origin": "first sample of the PSG (elapsed time 0 s)",
            "annotation_origin": (
                "MNE returned no orig_time for the hypnogram annotations, so onsets are seconds "
                "from the hypnogram file's own start"
                if annotations.orig_time is None
                else "MNE returned an orig_time for the hypnogram annotations (see hypnogram section)"
            ),
            "origin_relationship_basis": origin_basis,
            "annotation_origin_minus_recording_origin_seconds": origin_offset,
            "shift_applied_to_onsets_seconds": origin_offset,
            "clipping_applied_to_table": False,
            "intervals_discarded_from_table": 0,
        },
        "annotations": {
            "n_intervals": len(table),
            "unique_descriptions": sorted({i.description for i in table}),
            "by_description": by_description,
            "earliest_onset_seconds": min((i.onset_seconds for i in valid), default=None),
            "latest_end_seconds": max((i.end_seconds for i in valid), default=None),
            "invalid_durations": invalid,
            "zero_duration_indices": zero_length,
            "gaps": gaps,
            "overlaps": overlaps,
            "outside_signal_timeline": out_of_range,
            "coverage": {
                "method": "union of valid intervals intersected with [0, duration); overlaps counted once",
                "covered_seconds": coverage["covered_seconds"],
                "fraction_of_recording": coverage["fraction"],
                "n_merged_segments": len(coverage["merged_segments"]),
                "uncovered_leading_seconds": coverage["uncovered_leading_seconds"],
                "uncovered_trailing_seconds": coverage["uncovered_trailing_seconds"],
                "scored_stage_fraction_of_recording": scored_coverage["fraction"],
                "sum_of_durations_seconds_for_comparison": sum(i.duration_seconds for i in valid),
            },
        },
        "reader_grid_probe": probe,
        "plot_window": {
            "kind": window.kind,
            "start_seconds": window.start_seconds,
            "stop_seconds": window.stop_seconds,
            "transition_seconds": window.transition_seconds,
            "from_annotation_index": window.from_index,
            "to_annotation_index": window.to_index,
            "n_stage_changes_in_window": window.n_transitions_in_window,
            "reason": window.reason,
            "requested_window_seconds": window_seconds,
        },
        "plot": plot_info,
        "attach_to_raw": attach_info,
        "software": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}",
            "mne": mne.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "signal_reader": "mne.io.read_raw_edf(preload=False)",
            "annotation_reader": "mne.read_annotations",
            "header_reader": "src.data.sleep_edf.read_edf_header (direct EDF header parse)",
        },
        "warnings": [
            {**w, "message": scrub(w["message"], data_root)} for w in log.deduplicated()
        ],
        "checks": checks.items,
    }

    # -- Write outputs ---------------------------------------------------------------
    with (output_dir / "channels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(channel_rows[0].keys()))
        writer.writeheader()
        writer.writerows(channel_rows)
    with (output_dir / "annotations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["onset_seconds", "duration_seconds", "end_seconds", "description"])
        for interval in table:
            writer.writerow(
                [
                    repr(interval.onset_seconds),
                    repr(interval.duration_seconds),
                    repr(interval.end_seconds),
                    interval.description,
                ]
            )
    (output_dir / "recording_metadata.json").write_text(
        json.dumps(to_jsonable(metadata), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "inspection_report.md").write_text(
        build_report(metadata, channel_rows, table), encoding="utf-8"
    )

    print(f"Selected: {files['psg']['path']} + {files['hypnogram']['path']}")
    for item in checks.items:
        print(f"  [{item['status']:>11}] {item['name']}: {item['detail']}")
    print(f"Outputs written to: {output_dir}")
    if fatal:
        print(f"STOPPED: {fatal}", file=sys.stderr)
        return 2
    return 0


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

INTERPOLATION_TEXT = {
    "none": "none (stored at the reader rate)",
    "sample_and_hold": "sample-and-hold",
    "linear": "linear",
    "other": "interpolated; neither sample-and-hold nor linear",
    "undetermined": "undetermined in probe window",
    None: "not probed",
}


def build_report(
    meta: dict[str, Any],
    channel_rows: Sequence[dict[str, Any]],
    table: Sequence[se.AnnotationInterval],
) -> str:
    rec, sel, ann, timing = meta["recording"], meta["selection"], meta["annotations"], meta["timing"]
    files, window, software = meta["files"], meta["plot_window"], meta["software"]
    by_index = {i.index: i for i in table}
    lines: list[str] = []
    add = lines.append

    add(f"# Sleep-EDF inspection report: {sel['recording_id']}")
    add("")
    add(f"- Status: **{meta['status']}**" + (f" — {meta['stop_reason']}" if meta["stop_reason"] else ""))
    add(f"- Generated (UTC): {meta['generated_at_utc']}")
    add(f"- Command: `{meta['invocation']}`")
    add(
        f"- Software: Python {software['python']}, MNE {software['mne']}, NumPy {software['numpy']}, "
        f"SciPy {software['scipy']}, Matplotlib {software['matplotlib']}"
    )
    add(
        "- Scope: inspection only. No filtering, resampling, normalisation, tokenisation or model code "
        "was run, and source files were opened read-only."
    )
    add(f"- Paths below are relative to the data root (`{ROOT_PLACEHOLDER}`).")
    add("")

    add("## 1. Selected pair")
    add("")
    add(f"- PSG: `{sel['psg']}`")
    add(f"- Hypnogram: `{sel['hypnogram']}` (scorer code in filename: `{sel['hypnogram_scorer_code']}`)")
    add(f"- Selection mode: {sel['mode']}" + (f" (data root from `{sel['data_root_source']}`)" if sel.get("data_root_source") else ""))
    if sel.get("rule"):
        add(f"- Selection rule: {sel['rule']}")
    for reason in sel.get("justification", []):
        add(f"- {reason}")
    candidates = sel.get("candidates")
    if candidates:
        add(
            f"- Files found beneath the root: {candidates['n_psg_files']} PSG, "
            f"{candidates['n_hypnogram_files']} hypnogram; {candidates['n_valid_pairs']} valid pairs "
            f"({candidates['n_valid_sc_pairs']} Sleep Cassette); {len(candidates['ambiguous'])} ambiguous group(s); "
            f"{len(candidates['unrecognized'])} unrecognised name(s)."
        )
        if candidates["psg_without_hypnogram"]:
            add(f"- PSG files without a hypnogram: {', '.join(f'`{p}`' for p in candidates['psg_without_hypnogram'])}")
        if candidates["hypnogram_without_psg"]:
            add(f"- Hypnogram files without a PSG: {', '.join(f'`{p}`' for p in candidates['hypnogram_without_psg'])}")
        for issue in candidates["ambiguous"]:
            add(f"- Ambiguous `{issue['recording_id']}`: {issue['reason']} ({', '.join(issue['files'])})")
    add("")
    lines.extend(
        md_table(
            ["File", "Bytes", "Bytes implied by header", "SHA-256", "Matches manifest"],
            [
                [
                    f"`{files[role]['path']}`",
                    files[role]["size_bytes"],
                    fmt(files[role]["size_implied_by_header"]),
                    f"`{files[role]['sha256']}`",
                    "not checked (no manifest entry)"
                    if files[role]["manifest_sha256_match"] is None
                    else f"{fmt(files[role]['manifest_sha256_match'])} (`{files[role]['manifest']}`)",
                ]
                for role in ("psg", "hypnogram")
            ],
        )
    )
    add("")

    add("## 2. Recording metadata")
    add("")
    add(f"- Source filename: `{rec['source_filename']}`")
    add(
        f"- Start (EDF header fields `{rec['start_date_field_raw']}` / `{rec['start_time_field_raw']}`): "
        f"{rec['start_datetime_header']} — {rec['start_datetime_header_note']}."
    )
    add(f"- Timezone information available: **{fmt(rec['timezone_available'])}**. {rec['timezone_note']}")
    add(f"- MNE `info['meas_date']`: {rec['reader_meas_date']}")
    add(f"- Channels: {rec['n_channels_edf_header']} in the EDF header, {rec['n_channels_reader']} exposed by MNE.")
    add(
        f"- Reader-reported sample count: {rec['reader_sample_count']} at "
        f"{fmt(rec['reader_sampling_frequency_hz'])} Hz (`raw.n_times`, `raw.info['sfreq']`)."
    )
    add(f"- Duration: {fmt(rec['duration_seconds'])} s ({rec['duration_hms']}). Convention: {rec['duration_convention']}.")
    add(
        f"- EDF header: {rec['edf_n_data_records']} data records x {fmt(rec['edf_record_duration_seconds'])} s = "
        f"{fmt(rec['edf_header_duration_seconds'])} s."
    )
    add(
        f"- MNE summary filters: highpass {fmt(rec['reader_summary_filters_hz']['highpass'])} Hz, lowpass "
        f"{fmt(rec['reader_summary_filters_hz']['lowpass'])} Hz. These are {rec['reader_summary_filters_hz']['note']}. "
        "They do not describe every channel (see reader warnings)."
    )
    add("")

    add("## 3. Channels")
    add("")
    lines.extend(
        md_table(
            [
                "#",
                "EDF label",
                "EDF unit",
                "Samples / record",
                "Record (s)",
                "Native rate (Hz)",
                "EDF prefilter text",
                "MNE type (default)",
                "MNE type (infer_types)",
                "MNE unit label",
                "MNE value / EDF physical value",
                "Reader interpolation",
            ],
            [
                [
                    row["index"],
                    row["edf_label"],
                    row["edf_physical_dimension"] or "(blank)",
                    row["edf_samples_per_record"],
                    fmt(row["edf_record_duration_seconds"]),
                    fmt(row["native_sampling_rate_hz"]),
                    row["edf_prefiltering"] or "(blank)",
                    fmt(row["reader_type_default"]),
                    fmt(row["reader_type_inferred_from_label"]),
                    fmt(row["reader_unit_label"]),
                    fmt(row["reader_to_physical_scale_measured"]),
                    INTERPOLATION_TEXT.get(row["reader_interpolation"], row["reader_interpolation"]),
                ]
                for row in channel_rows
            ],
        )
    )
    add("")
    add("How to read the type columns:")
    add("")
    add(
        "- EDF has no channel-type field. The only explicit metadata is the label text, the transducer "
        "text and the physical dimension, all reproduced verbatim in `channels.csv`."
    )
    add(
        "- *MNE type (default)* is what `read_raw_edf` assigns with default arguments. It is a reader "
        "default, not something read from the file."
    )
    add(
        "- *MNE type (infer_types)* is MNE's inference from the first word of the label "
        "(`infer_types=True`, which also renames channels). It is an inference, not explicit metadata. "
        "`n/a` means the installed MNE lacks the option."
    )
    add("")

    add("### Sampling: native rate, reader grid, interpolation")
    add("")
    add(
        f"1. **Native EDF rates** (samples per data record / data-record duration, from the header): "
        f"{', '.join(fmt(r) for r in rec['native_sampling_rates_hz'])} Hz. Per channel in the table above."
    )
    add(
        f"2. **Reader grid**: MNE exposes every channel on one grid of {fmt(rec['reader_sampling_frequency_hz'])} Hz "
        f"with {rec['reader_sample_count']} samples per channel. `raw.info['sfreq']` is therefore not the native "
        "rate of the lower-rate channels."
    )
    interpolated = [r for r in channel_rows if r["reader_interpolation"] not in (None, "none")]
    if meta["reader_grid_probe"]:
        records = meta["reader_grid_probe"][0]["probe_records"]
        add(
            f"3. **Interpolation by the reader** (measured over data records [{records[0]}, {records[1]}) by "
            "comparing MNE output with the int16 samples stored in the file):"
        )
        same_rate = [r["edf_label"] for r in channel_rows if r["reader_interpolation"] == "none"]
        if same_rate:
            add(
                f"   - {', '.join(same_rate)}: stored at the reader rate; MNE values equal the stored samples "
                "times a constant factor, so nothing is interpolated."
            )
        for row in interpolated:
            probed = next(p for p in meta["reader_grid_probe"] if p["edf_label"] == row["edf_label"])
            detail = (
                f"   - {row['edf_label']}: upsampled x{fmt(row['reader_upsampling_factor'])}. Stored samples "
                f"{'reappear unchanged' if row['reader_preserves_stored_samples'] else 'do NOT reappear unchanged'} "
                "at native sample times"
            )
            if "max_deviation_from_linear_rel_ptp" in probed:
                detail += (
                    f"; in between, the values deviate from sample-and-hold by up to "
                    f"{probed['max_deviation_from_sample_and_hold_rel_ptp']:.3g} and from linear interpolation by up to "
                    f"{probed['max_deviation_from_linear_rel_ptp']:.3g} of the probe window's peak-to-peak range "
                    f"(classified: {INTERPOLATION_TEXT[row['reader_interpolation']]})"
                )
            mid = probed.get("mid_record_read")
            if mid:
                if mid["returned_all_zeros"] and not mid["reference_all_zeros"]:
                    detail += "; a lazy read starting mid-record returned **all zeros**"
                elif mid["max_abs_difference_rel_peak"]:
                    detail += (
                        f"; a lazy read starting mid-record differed from the record-aligned read by up to "
                        f"{mid['max_abs_difference_rel_peak']:.3g} of peak"
                    )
                else:
                    detail += "; a lazy read starting mid-record matched the record-aligned read"
            add(detail + ".")
        if interpolated:
            add(
                "   - The in-between values are produced by the reader and carry no information beyond the "
                "stored low-rate samples. The mechanism was characterised only by this comparison; MNE "
                "internals were not relied on."
            )
    else:
        add("3. **Interpolation by the reader**: not probed because the inspection stopped early.")
    add("4. This script did not resample or filter anything itself.")
    add("")

    add("### Units")
    add("")
    add(
        "- *EDF unit* is the header's physical dimension, verbatim. *MNE value / EDF physical value* is the "
        "measured ratio between what MNE returns and the stored sample converted with the header's "
        "physical/digital ranges."
    )
    volts = [r["edf_label"] for r in channel_rows if r["reader_to_physical_scale_measured"] is not None and abs(r["reader_to_physical_scale_measured"] - 1e-6) < 1e-12]
    unscaled = [r for r in channel_rows if r["reader_to_physical_scale_measured"] is not None and abs(r["reader_to_physical_scale_measured"] - 1.0) < 1e-9]
    if volts:
        add(f"- Ratio 1e-06 ({', '.join(volts)}): MNE returns these in volts, not microvolts.")
    if unscaled:
        add(
            "- Ratio 1 ("
            + ", ".join(f"{r['edf_label']} [EDF unit: {r['edf_physical_dimension'] or 'blank'}]" for r in unscaled)
            + f"): MNE returns the header's physical values unscaled while still labelling the channel "
            f"`{unscaled[0]['reader_unit_label']}`. That label is not the true unit for these channels."
        )
    add("- Figure axes use the EDF header unit after dividing MNE values by the measured ratio; see section 6.")
    add("")

    add("## 4. Annotations")
    add("")
    add(f"- Intervals: {ann['n_intervals']} (all exported unchanged to `annotations.csv`, in source order).")
    add(f"- Unique descriptions: {', '.join(f'`{d}`' for d in ann['unique_descriptions'])}")
    add(f"- Earliest onset: {fmt(ann['earliest_onset_seconds'])} s; latest end: {fmt(ann['latest_end_seconds'])} s.")
    add("")
    lines.extend(
        md_table(
            ["Description", "Intervals", "Total duration (s)", "Total duration (h:m:s)"],
            [
                [f"`{d['description']}`", d["count"], fmt(d["total_duration_seconds"]), hms(d["total_duration_seconds"])]
                for d in ann["by_description"]
            ],
        )
    )
    add("")
    add(f"- Negative or non-finite timing: {len(ann['invalid_durations'])} interval(s). Zero-duration: {len(ann['zero_duration_indices'])}.")
    add(f"- Gaps between consecutive intervals: {len(ann['gaps'])}. Overlapping pairs: {len(ann['overlaps'])}.")
    for gap in ann["gaps"][:20]:
        add(f"  - gap {fmt(gap['start_seconds'])}–{fmt(gap['end_seconds'])} s ({fmt(gap['duration_seconds'])} s) after #{gap['after_index']}")
    for overlap in ann["overlaps"][:20]:
        add(
            f"  - overlap {fmt(overlap['start_seconds'])}–{fmt(overlap['end_seconds'])} s between "
            f"#{overlap['first_index']} and #{overlap['second_index']}"
        )
    if ann["outside_signal_timeline"]:
        add("- Portions outside the signal timeline:")
        for item in ann["outside_signal_timeline"]:
            add(
                f"  - #{item['index']} `{item['description']}` [{fmt(item['onset_seconds'])}, {fmt(item['end_seconds'])}] s: "
                f"{item['relation'].replace('_', ' ')}; {fmt(item['seconds_before_start'])} s before the start and "
                f"{fmt(item['seconds_after_end'])} s after the end of the signal."
            )
    else:
        add("- Portions outside the signal timeline: none.")
    cov = ann["coverage"]
    add(
        f"- Coverage ({cov['method']}): {fmt(cov['covered_seconds'])} s of {fmt(rec['duration_seconds'])} s = "
        f"**{cov['fraction_of_recording']:.6f}**; uncovered at the start {fmt(cov['uncovered_leading_seconds'])} s, "
        f"at the end {fmt(cov['uncovered_trailing_seconds'])} s. Scored-stage descriptions alone cover "
        f"{cov['scored_stage_fraction_of_recording']:.6f}. For comparison, naively summing all durations gives "
        f"{fmt(cov['sum_of_durations_seconds_for_comparison'])} s."
    )
    add("")

    add("## 5. Alignment")
    add("")
    add(f"1. Recording origin: {timing['recording_origin']}.")
    add(f"2. Annotation origin: {timing['annotation_origin']}.")
    add(
        f"3. Relationship ({timing['origin_relationship_basis']}): PSG header start "
        f"{rec['start_datetime_header']}, hypnogram header start {meta['hypnogram']['start_datetime_header']}; "
        f"annotation origin minus recording origin = **{fmt(timing['annotation_origin_minus_recording_origin_seconds'])} s**."
    )
    add(
        f"4. Shift applied to onsets in `annotations.csv`: {fmt(timing['shift_applied_to_onsets_seconds'])} s. "
        f"Clipping applied: {fmt(timing['clipping_applied_to_table'])}. Intervals discarded: "
        f"{timing['intervals_discarded_from_table']}."
    )
    attach = meta["attach_to_raw"]
    if attach is None:
        add("5. Attaching annotations to `raw`: not done because the inspection stopped early.")
    elif attach["preserved_exactly"]:
        add(f"5. Attaching to `raw` (separate, final step): all {attach['n_attached']} intervals kept unchanged.")
    else:
        add(
            f"5. Attaching to `raw` (separate, final step): MNE kept {attach['n_attached']} of {attach['n_source']} "
            f"intervals and altered {len(attach['modified'])} in memory:"
        )
        for item in attach["modified"]:
            add(f"   - #{item['index']} `{item['description']}`: {describe_change(item)}.")
        if attach.get("note"):
            add(f"   - {attach['note']}")
        add("   - `annotations.csv` holds the source values, not the attached ones.")
    add("")

    add("## 6. Plot")
    add("")
    plot = meta["plot"]
    if plot is None:
        add(f"No figure was produced: {meta['stop_reason'] or window['reason']}.")
    else:
        add(f"- File: `{plot['file']}`")
        add(
            f"- Window: {fmt(window['start_seconds'])}–{fmt(window['stop_seconds'])} s elapsed "
            f"({hms(window['start_seconds'])}–{hms(window['stop_seconds'])}); kind: {window['kind']}."
        )
        add(f"- Why this window: {window['reason']}. Signal values were not consulted.")
        if window["kind"] == "transition":
            before, after = by_index[window["from_annotation_index"]], by_index[window["to_annotation_index"]]
            add(
                f"- Transition shown: #{before.index} `{before.description}` → #{after.index} `{after.description}` "
                f"at {fmt(window['transition_seconds'])} s; stage changes inside the window: "
                f"{window['n_stage_changes_in_window']}."
            )
        for panel in plot["panels"]:
            text = (
                f"- Panel `{panel['edf_label']}` ({panel['role']}): displayed in {panel['displayed_unit']}; native "
                f"{fmt(panel['native_sampling_rate_hz'])} Hz; source: {panel['source']}; {panel['n_samples']} samples"
            )
            if "reader_to_physical_scale" in panel:
                text += (
                    f"; MNE values divided by {fmt(panel['reader_to_physical_scale'])}; largest difference from "
                    f"stored samples {fmt(panel['max_abs_difference_from_stored_samples'])} {panel['displayed_unit']}"
                )
            if "emg_status" in panel:
                text += f"; EDF prefilter text `{panel['edf_prefiltering']}` → {panel['emg_status']}"
            add(text + ".")
        add(f"- Amplitude scaling: {plot['amplitude_scaling']}.")
        if plot["annotation_indices_clipped_for_display"]:
            add(
                "- Display clipping: annotation(s) "
                + ", ".join(f"#{i}" for i in plot["annotation_indices_clipped_for_display"])
                + " extend beyond the window and are drawn only up to its edges. The table is unaffected."
            )
    add("")

    add("## 7. Checks")
    add("")
    headings = [
        ("passed", "Passed"),
        ("warning", "Warnings"),
        ("failed", "Failed"),
        ("info", "Measured (no pass/fail criterion)"),
        ("not_checked", "Not checked / unresolved"),
    ]
    for status, heading in headings:
        items = [c for c in meta["checks"] if c["status"] == status]
        if not items:
            continue
        add(f"### {heading}")
        add("")
        for item in items:
            add(f"- `{item['name']}`: {item['detail']}")
        add("")

    add("## 8. Reader warnings")
    add("")
    if meta["warnings"]:
        for warning in meta["warnings"]:
            add(f"- `{warning['context']}` — {warning['category']} (x{warning['count']}): {warning['message']}")
    else:
        add("None captured.")
    add("")

    add("## 9. Limitations")
    add("")
    add(
        "- The checks are structural: file pairing, header consistency, timing arithmetic and sample "
        "values. They do not validate the scorer's labels, and a plausible-looking transition in the figure "
        "is not evidence that the labels are correct."
    )
    add(
        "- The origin relationship rests on two EDF header clock times with no timezone. Equal header "
        "start times show the files claim the same start; they cannot reveal an offset introduced before "
        "the headers were written."
    )
    add("- Only one recording was inspected. Nothing here generalises to other recordings or to the telemetry study.")
    add("- Reader interpolation was characterised over the probe records only, not the whole recording.")
    add("- Channel roles for plotting were taken from the EDF label text (EEG / EOG / EMG prefixes).")
    add("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect one Sleep-EDF recording and its hypnogram (no preprocessing).",
    )
    parser.add_argument("--data-root", help=f"Sleep-EDF root directory (default: ${ENV_VAR}).")
    parser.add_argument(
        "--output-dir",
        default="artifacts/sleep_edf_inspection",
        help="Directory for the local outputs (default: %(default)s).",
    )
    parser.add_argument("--psg", help="Explicit path to a *-PSG.edf file.")
    parser.add_argument("--hypnogram", help="Explicit path to the matching *-Hypnogram.edf file.")
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=240.0,
        help="Length of the plotted window in seconds (default: %(default)s).",
    )
    parser.add_argument("--no-emg", action="store_true", help="Omit the optional chin-EMG panel.")
    return parser


def describe_invocation(args: argparse.Namespace) -> str:
    """Command line with local absolute paths replaced by portable stand-ins."""
    parts = ["uv run python scripts/inspect_sleep_edf.py"]
    if args.data_root:
        parts.append(f"--data-root {ROOT_PLACEHOLDER}")
    elif os.environ.get(ENV_VAR):
        parts.insert(0, f"{ENV_VAR}={ROOT_PLACEHOLDER}")
    if args.psg:
        parts.append(f"--psg {Path(args.psg).name}")
    if args.hypnogram:
        parts.append(f"--hypnogram {Path(args.hypnogram).name}")
    output = Path(args.output_dir)
    parts.append(f"--output-dir {output.name if output.is_absolute() else output.as_posix()}")
    if args.window_seconds != 240.0:
        parts.append(f"--window-seconds {args.window_seconds:g}")
    if args.no_emg:
        parts.append("--no-emg")
    return " ".join(parts)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.window_seconds <= 0:
        print("error: --window-seconds must be positive", file=sys.stderr)
        return 2
    try:
        pair, selection, data_root = resolve_selection(args)
    except (se.SleepEdfError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        return run_inspection(
            pair,
            selection,
            data_root,
            Path(args.output_dir).expanduser(),
            args.window_seconds,
            not args.no_emg,
            describe_invocation(args),
        )
    except (se.SleepEdfError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
