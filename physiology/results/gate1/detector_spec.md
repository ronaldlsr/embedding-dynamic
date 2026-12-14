# Branch B detector specification

Written 14 December 2026. **Status: locked on 14 December 2026 at 06:47:36 UTC** by `detector_spec.lock.json`, after the investigator chose the primary target (Gate 1 report, section 5). The lock holds the parameters below and the SHA-256 of the Branch B code and of the six development tables; `common.require_detector_lock()` stops any join of a learned quantity if one of them has changed.

Every value below was fixed in `docs/physiology-plan/paper2_physiology_decisions.md` or in code before any Branch B output was examined, except where the "Changed" column says otherwise. No value was chosen or changed with reference to ψ or to any embedding quantity: none had been joined when the lock was written.

## 1. Signal preparation

| Step | Value | Code | Source or reason |
|---|---|---|---|
| Input | 83 scalp channels as stored, 1000 Hz | `physiology/detect.py::prepare` | Gate 0 header audit |
| Anti-alias filter and rate | Zero-phase low-pass at 30 Hz (Butterworth, order 8), then every tenth sample: 100 Hz | `src/physiology/spectral.py::lowpass_decimate` | Riedner 2007 low-pass at 30 Hz and analyse at 100 Hz |
| Reference | Mean of TP9 and TP10, subtracted from every channel | `src/physiology/reference.py::to_channels` | Nearest available sites to the linked earlobes or mastoids of Massimini 2004 and Riedner 2007. A deviation: neither paper used TP9/TP10 |
| Eligible electrodes | 81: the 83 minus TP9 and TP10 | `physiology/channel_map.json` | The reference sites carry no signal of their own |
| Detection band | 0.5 to 4 Hz, Butterworth of order 2 per edge, zero-phase | `spectral.py::bandpass`, `DetectorSpec.band` | Riedner 2007 use 0.5 to 4 Hz (Chebyshev II). Massimini 2004 use 0.1 to 4 Hz. A deviation in filter family; the lower edge follows Riedner because the recording's hardware high-pass is not documented |

The 81 electrodes include four on the face (SO1, SO2, Zy1, Zy2), which the label rule assigns to the frontal and temporal regions. They are kept because the decisions record did not exclude them. This is flagged for the investigator.

## 2. Per-channel detection

| Parameter | Value | Code | Source |
|---|---|---|---|
| Unit | Negative half-wave between a downward and the next upward zero crossing, followed by a complete positive half-wave | `src/physiology/slow_waves.py::half_waves` | Massimini 2004 |
| Duration between the zero crossings | 0.3 to 1.0 s | `DetectorSpec.min_duration`, `max_duration` | Massimini 2004, criterion i |
| Negative peak | Below −80 µV | `DetectorSpec.neg_peak` | Massimini 2004, criterion ii |
| Negative-to-positive peak-to-peak | Above 140 µV | `DetectorSpec.p2p` | Massimini 2004, criterion iii |
| Robustness | Both amplitude thresholds × 0.8 and × 1.2; thresholds relative to each electrode's own distribution | `DetectorSpec.scaled`, `build_table.build(relative=True)` | Plan section 3.2 |

The three criteria were checked on the web against Massimini et al., *J Neurosci* 24:6862 (2004). The Riedner et al. (*Sleep* 30:1643, 2007) settings were checked the same way: half-waves of 0.25 to 1.0 s of any amplitude, a ±200 ms window around a reference-channel peak.

**Deviation.** Massimini 2004 applied the criteria to four local averages and then looked for the wave on single channels. Here the criteria are applied to every electrode separately, which is stricter for single electrodes.

## 3. Matching across electrodes

| Parameter | Value | Code |
|---|---|---|
| Rule | A window opens at the earliest unassigned negative peak; every detection whose peak falls within the span joins the event | `src/physiology/events.py::match` |
| Span | 0.4 s, bound included | `DetectorSpec.span` |
| Per electrode | At most one detection per event: the deepest | `events.py::match` |
| Event time | Median of the member peaks | `events.py::match` |
| Minimum members | 1 (robustness: 3) | `build_table.MIN_MEMBERS` |

The span follows Riedner 2007 (±200 ms around a reference peak, from a largest observed lag of 360 ms), made anchor-free. The anchor-based alternative (events defined on the frontal mean) was run as a robustness variant.

## 4. Artifact rule and eligibility

Per channel and 30 s epoch, on the referenced 100 Hz signal (`src/physiology/artifacts.py::ArtifactRule`):

| Flag | Value |
|---|---|
| Peak of the 0.5–4 Hz signal | Above 500 µV |
| Step between samples (10 ms) | Above 100 µV |
| Flat | SD of the 0.5–30 Hz signal below 0.5 µV |
| Fast activity | Log 20–30 Hz power more than 5 robust SDs above the channel's NREM median |
| Channel dropped for the night | Flagged in more than 20% of NREM epochs |
| Epoch eligible | Valid weight at least 0.8 of the total (robustness 0.9) |

The dataset's own artifact matrix is not used: its column order is undocumented (Gate 0 report). It is compared only as a check: this rule flags 0.4 to 2.5% of NREM channel-epochs, the matrix 0.01 to 0.4%.

## 5. Participation

| Quantity | Definition | Code |
|---|---|---|
| Weights | Area of each electrode's Voronoi cell on the fitted sphere, clipped at twice the median, summing to 1 | `src/physiology/weights.py::spherical_weights` |
| `Q_e` | Weight of the valid electrodes in the event divided by the weight of all valid electrodes of that epoch | `events.py::participation` |
| `Q_w` | Mean of `Q_e` over the events of the epoch; missing, never zero, when there is none | `events.py::epoch_table` |
| Halves | Odd and even events in time order; two interleaved electrode halves | `events.py`, `weights.py::interleaved_halves` |

## 6. What the specification produced on the development nights

From `branch_b_dev.csv`. Six participants, stage labels with zero offset.

| | Range over six participants |
|---|---|
| Events per minute, N2 | 0.5 to 3.2 |
| Events per minute, N3 | 5.3 to 17.6 |
| N2 epochs with at least one event | 22 to 70% |
| N3 epochs with at least one event | 82 to 99% |
| Eligible share of N2 and N3 epochs | 95 to 100% |
| Median `Q_w` | 0.05 to 0.17 |
| Median electrodes per event | 4 to 12 of 81 |
| Events of a single electrode | 12 to 27% |
| Channels dropped for a night | none |

Detection is most likely at frontal midline electrodes (Fz, AFz, Fpz, F1, F2) and rare over temporal and occipital sites, as the literature describes. Figure: `physiology/figures/fig2_branch_b_dev.png`.

## 7. Unit tests

`tests/test_physiology_detector.py` (7) and `tests/test_physiology_events.py` (16). Planted waves are recovered to within 0.02 s in time, 0.5 µV in negative peak, 1 µV in peak-to-peak and 0.03 s in duration; each threshold accepts just inside and rejects just outside; participation equals the planted weight share; invalid electrodes leave the denominator.
