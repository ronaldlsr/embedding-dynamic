# Gate 0, partial report: ANPHY-Sleep development participants

Written 14 December 2026, about 02:10 local time (UTC+8); extended the same morning, about 08:40, after the environment was approved (sections 3.9 to 3.11, marked "second pass"). Repository commit `829bbb5` plus uncommitted additions; nothing was committed.

Gate 0 is **not passed**. What holds now: the encoder and both rulers run and reproduce the committed telemetry readouts; the six development participants are read, staged and embedded. What is missing: the other 23 participants, a staging offset known to better than one epoch, and the investigator's choice of reference and notch. The gate itself is defined in `docs/physiology-plan/paper2_physiology_research_plan.md`, section 10.

Evidence labels: **[V]** verified here on the files named; **[I]** inferred, could be wrong; **[P]** from the published descriptor or the dataset's own Readme, not checked.

## 1. Findings that change the plan

1. **No mastoid channel is stored, and the stored reference is close to (C3 + C4)/2** [V for the signals, I for the cause]. The planned Branch A reference (contralateral mastoid) and the planned Branch B reference (linked mastoids) cannot be used as written. Stored `C3` and `C4` are one signal with opposite sign, so they cannot both serve as independent channels without re-referencing.
2. **Heavy 60 Hz line noise on 54 of the 83 scalp channels, and almost none on the other 26** [V]. The clean group is the clinical 10–20 set plus the lowest ring. The existing Branch A filter does not remove 60 Hz. `TP9` and `TP10`, the nearest electrodes to the mastoids, are in the noisy group; `T9`, `T10`, `P9` and `P10` are clean.
3. **The peripheral channels differ from the descriptor**: 2 EOG, 2 chin and 4 leg electrodes stored separately, and 2 ECG [V]. Leg and chin EMG need a bipolar derivation before use.
4. **The files are EDF+C with one contiguous segment each, not EDF+D** [V, six files]. No gap handling was needed for these six.
5. **The offset between the staging file and the signal is not settled to better than about one epoch** [V for the numbers]. An offset of a whole epoch in the negative direction is disfavoured in all six; a positive offset of 10 to 35 s fits slightly better than zero in all six, which the same test on 44 Sleep-EDFx nights with a known zero offset rarely showed.
6. **All 29 participant archives are on OSF** [V]. The planning documents said one might have been withdrawn; that was wrong.
7. **The artifact matrices are MATLAB v7.3 (HDF5) files** [V]. Second pass: now read for the six. They carry no channel labels, and one of the six swaps the codes for wake and REM (3.9).
8. **Label spelling varies between participants** [V]: one of the six files appends `-Ref` to 72 EEG labels.
9. **Second pass: the local encoder and rulers reproduce the committed readouts** [V]. On all 44 telemetry nights and both CAP rulers, re-extracted ψ differs from the committed series by at most 2.3e-4 (3.10).
10. **Second pass: the frozen night-centred ruler separates stages on ANPHY about as well as on its earlier cohorts, and the 60 Hz decision changes ψ materially** [V, six development nights, descriptive]. Stage η² of ψ has a median of 0.34 to 0.38 whichever front end is used. ψ with and without a notch correlates at 0.87 to 0.91, and 0.82 to 0.88 within stage (3.11).
11. **Second pass: the released SleepFM preprocessing contains no notch filter** [V, `sleepfm/preprocessing/preprocessing.py`]. A notch would be an addition to the instrument.

## 2. What was done

| Step | What it did | Output |
|---|---|---|
| OSF listing | One request to the public OSF API for the file list of node `r26fh`: names, sizes, hashes, dates | `osf_listing.csv` |
| Split | Ordered the 29 identifiers by SHA-256 of `"<seed>:<identifier>"`, seed `anphy-physiology-2026-12-14`; first 6 are development. Written at 16:16:35 UTC on 13 December, before any participant file was downloaded | `split.json` |
| Download | Five shared files and the six development archives, into `/home/ronald/research/data/osf.io/r26fh/`. Each file checked for size and SHA-256 against the OSF listing, then set read-only. Archives extracted beside themselves. Nothing was uploaded | 47.8 GB on disk |
| Manifest | SHA-256 of all 23 local files; the 11 downloaded files match OSF | `manifest.csv` |
| Header and timeline audit | EDF headers, data-record onsets from the annotation signal, text annotations | `recordings.csv`, `header_audit.csv`, `annotations.csv` |
| Staging audit | Format, grid, stage minutes against the participant table | `staging_runs.csv`, `recordings.csv` |
| Signal spot check | 20 windows of 30 s per night, all 93 signals: SD, flat or railed windows, spectrum, 60 Hz share, pair correlations, C3 + C4 | `channel_spot_check.csv`, `recordings.csv` |
| Reader cross-check | Five EEG signals over one 30 s stretch read by the new reader and by MNE | `recordings.csv` |
| Alignment scan | Fz − Pz for the whole night at 100 Hz; separation of 0.5–4 Hz power by stage as the staging is shifted from −300 to +300 s | `stage_alignment.csv` |
| Alignment calibration | The same scan on Fpz-Cz of the 44 Sleep-EDFx telemetry nights, where the offset is known to be zero | `alignment_calibration_sleep_edfx.csv` |

Signal reading beyond headers: the annotation signal, the spot windows (10 minutes per night per signal) and two whole-night EEG channels per participant for the alignment scan. No whole recording was loaded into memory.

Second pass, after the environment was approved:

| Step | What it did | Output |
|---|---|---|
| Environment | `uv add torch einops loguru pandas nisplus h5py`. `pyproject.toml` and `uv.lock` changed; versions in 3.10 | modified, uncommitted |
| Ruler sidecars | Seed, signs, centring switch and file hashes of the two CAP rulers, which until now lived only in `level2/readouts.py` | `physiology/rulers/*.json` |
| Telemetry regression | Embedded the 44 Sleep-EDFx telemetry nights from local files with `real-data/prepare.py` and `embed.py` unchanged; applied both rulers; compared with the committed series | `psi_regression.csv` |
| Encoder equivalence | Full SleepFM forward pass on four 60-token windows of ST7011 against the stored sliding readout | 3.10 |
| Artifact matrices | Read for the six development participants and compared with the staging files | `artifact_matrix.csv` |
| Branch A on development nights | Embedded the scored stretch of the six ANPHY nights under five front-end variants; ψ and PC1 by stage; agreement between variants | `branch_a_dev.csv`, `branch_a_dev_variants.csv` |

Embeddings are in `/home/ronald/research/cache/physiology/` (0.8 GB), outside the repository and outside `/tmp`.

Code added (untracked): `physiology/osf_listing.py`, `make_split.py`, `fetch.py`, `audit_anphy.py`, `alignment_calibration.py`, `make_ruler_sidecar.py`, `embed_local.py`, `regress_telemetry.py`, `audit_artifact_matrix.py`, `branch_a_dev.py`; `src/data/edf_segments.py`, `src/data/anphy.py`, `src/learned/ruler.py`, `src/learned/support.py`, with tests for each. Test suite: 96 passed (72 existing, 24 new), run after the last code change.

To repeat: from `physiology/`, `../.venv/bin/python osf_listing.py`, `make_split.py` (refuses to overwrite), `fetch.py shared`, `fetch.py development`, `audit_anphy.py manifest`, `audit_anphy.py audit`, `alignment_calibration.py`, `make_ruler_sidecar.py`, `embed_local.py telemetry`, `regress_telemetry.py`, `audit_artifact_matrix.py`, `embed_local.py anphy <variant>` for each variant, `branch_a_dev.py`.

### Not done, and why

| Not done | Reason |
|---|---|
| Branch B: detector, matching, participation | Not started. Thresholds must first be checked against the original papers |
| A locked Branch A front end and per-token output tables | The reference and notch are still open (Q5, Q23). Five variants are cached instead |
| A GPU run | Not needed so far: 17 s per telemetry night and 37 s per ANPHY night on 8 CPU threads |
| Download of the 23 evaluation participants | Not asked for; storage decision needed (section 5) |
| Commit or push | Not asked for |

### Exposure of evaluation participants

- No evaluation archive was downloaded. `fetch.py` refuses identifiers outside the development list.
- The participant table (`Details information for healthy subjects.csv`) was read. It holds sex, age and sleep-stage minutes for all 29, as published.
- `Artifact matrix.zip` holds one file per participant. Its file names were listed. In the second pass the matrices of the six development participants were read; `audit_artifact_matrix.py` reads no others.
- `embed_local.py anphy` refuses identifiers outside the development list.

## 3. Dataset as found

### 3.1 OSF storage [V]

34 files: 29 participant archives (2.48 to 3.95 GB each, 88.7 GB in total) and five shared files. One archive is named `EPCTL01-2025.zip`; the rest are `EPCTLnn.zip`. `EPCTL08.zip` was last modified on 30 October 2026, so it was replaced, not withdrawn.

Shared files: `Readme.txt`, `Code.zip` (five short plotting and conversion scripts), `Details information for healthy subjects.csv`, `Co-registered average positions.pos`, `Artifact matrix.zip`.

### 3.2 Split [V]

Development: EPCTL14, EPCTL03, EPCTL10, EPCTL21, EPCTL27, EPCTL09. The other 23 are evaluation; their seeded order is in `split.json`. The size of 6 is the planned default and still awaits confirmation (Q9). It can be raised by taking the next identifiers in the order. It cannot be lowered, because these six have been opened.

### 3.3 Recordings [V, six files]

Each archive holds one folder with `<id>.edf` and `<id>.txt`.

| | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 |
|---|---|---|---|---|---|---|
| EDF size, GB | 4.32 | 4.71 | 5.31 | 4.80 | 5.10 | 5.28 |
| Duration, s | 23,207 | 25,291 | 28,509 | 25,778 | 27,393 | 28,374 |
| Contiguous segments | 1 | 1 | 1 | 1 | 1 | 1 |
| Labels with `-Ref` | 0 | 0 | 0 | 72 | 0 | 0 |
| Header start date | 20.12.23 | 20.12.23 | 20.12.23 | 21.12.23 | 21.12.23 | 20.12.23 |

- Format field `EDF+C`; 1 s data records; file size equals the size the header implies in all six. The header names the exporter as `AnyWave_EDF+_exporter`.
- 94 signals in every file. After removing the `-Ref` suffix and case, the label set and order are identical in all six.
  - 83 EEG signals, unit uV, range ±8000, 1000 Hz. All 83 labels of the positions file are present. `CP5` is stored at index 92, after the peripheral channels.
  - `ChEMG1`, `ChEMG2`, `RLEG-`, `RLEG+`, `LLEG-`, `LLEG+`, `EOG2`, `EOG1`: unit field `?`, range ±10000, 1000 Hz.
  - `ECG2`, `ECG1`: uV, ±8000, 1000 Hz.
  - `EDF Annotations`, 57 samples per record.
- No prefilter or transducer text in any signal header. The hardware filter settings are therefore not recorded in the files.
- Header start dates are 20 or 21 December 2023 for all six, with start times such as 09:21 and 12:49. These are not plausible recording times for overnight studies; the dates look replaced [I].
- Text annotations include `Segment: REC START 84 EEG-PSG`, `A1+A2 OFF` at 0.753 s in every file, impedance checks, body positions, and lights-off and lights-on marks in four of the six (EPCTL03 and EPCTL09 have none; the wording varies, for example `Light off` and `Lights out`). The exporter also writes entries that are bare numbers; the audit drops them.
- The new reader and MNE agree to 1e-12 µV on the stretch compared, and on the number of samples.

### 3.4 Reference [V for the numbers, I for the interpretation]

| | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 |
|---|---|---|---|---|---|---|
| Correlation of C3 with C4 | −0.998 | −0.998 | −0.998 | −0.999 | −0.999 | −0.998 |
| SD of (C3 + C4) over SD of C3 | 0.06 | 0.07 | 0.07 | 0.06 | 0.05 | 0.07 |

C3 and C4 are mirror images, and their SD (6 to 10 µV) is a third to a half of that of other scalp channels. That is what a recording referenced to the mean of C3 and C4 looks like. The `A1+A2 OFF` annotation fits the same reading. The descriptor does not state the recording reference, so this stays an inference until the authors confirm it.

No label is `A1`, `A2`, `M1` or `M2`. Candidates for a mastoid-like reference:

- `TP9`/`TP10`, the 10–10 sites usually taken to lie over the mastoids [I]. They carry heavy line noise (section 3.5).
- `P9`/`P10`, the nearest sites with little line noise: 2.7 cm from TP9 and 3.8 cm from TP10 in the average positions file.

Re-referencing recovers ordinary derivations: stored `F3` minus stored `TP10` equals F3 − TP10 whatever the recording reference was, and C3 and C4 become distinct again.

### 3.5 Signal quality in the spot windows [V]

Share of each channel's variance within 59–61 Hz, median over 20 windows:

| | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 |
|---|---|---|---|---|---|---|
| EEG, median over channels | 0.17 | 0.17 | 0.07 | 0.45 | 0.45 | 0.08 |
| EEG, 90th percentile | 0.45 | 0.40 | 0.30 | 0.56 | 0.52 | 0.24 |
| EEG after `prepare.resample`, median | 0.10 | 0.09 | 0.04 | 0.44 | 0.50 | 0.05 |
| Chin, `ChEMG1 − ChEMG2` | 0.82 | 0.49 | 0.07 | 0.01 | 0.02 | 0.54 |
| Chin after `prepare.resample` | 0.87 | 0.36 | 0.03 | 0.01 | 0.01 | 0.38 |
| EEG median SD, µV | 20 | 20 | 17 | 54 | 77 | 19 |

The noise follows the electrode, not the participant:

- **Below 2% in all six participants (26 channels):** Fp1, Fp2, F3, F7, F8, C3, C4, Cz, P3, P4, Pz, O1, O2, T3, T4, T5, T6, F9, F10, T9, T10, P9, P10, SO1, SO2, Zy2.
- **Between:** F4 (1 to 8%), Fz (3 to 14%), Zy1 (below 1% except one participant at 22%).
- **Median of 10% or more (54 channels):** every other 10–10 site, including TP9 and TP10 (6 to 53%) and the central cluster C1, C2, CP1 to CP4 (median 47 to 51%).

The split matches the clinical 10–20 set against the added high-density sites, which suggests two electrode groups or input boxes [I]. Whether the 60 Hz component is common within the noisy group, so that re-referencing inside it would cancel it, was not tested.

Consequences:

- `real-data/prepare.py::resample` low-passes at 64 Hz, so 60 Hz passes into the encoder input. The planned Branch A EEG channels (F3, C3, C4, O1, O2) are in the clean group; F4 is intermediate. A re-reference to TP9/TP10 would add line noise to every Branch A channel.
- Branch B's 0.5–4 Hz band excludes 60 Hz, but an amplitude-based artifact rule applied before filtering would be dominated by it on the noisy channels.
- Chin EMG is mostly line noise in three of six participants. A notch, or acceptance of this as it is, is an instrument decision (section 5).

Other checks:

- No EEG channel was flat or railed in any spot window, and none had an SD above three times the night's median. This is a spot check, not an artifact audit.
- Stored leg electrodes are nearly identical within a leg (correlation 0.95 to 0.9995, one value of 0.82), so each is a unipolar signal and the EMG is their difference. `ChEMG1`/`ChEMG2` correlate 0.60 to 0.88. `ECG1`/`ECG2` 0.19 to 0.62. `EOG1`/`EOG2` −0.60 to 0.27.

### 3.6 Staging files [V]

- Tab-separated, CRLF line ends, three columns: label, onset in seconds, duration (always 30). Onsets lie on a 30 s grid starting at 0.
- Labels: `W`, `N1`, `N2`, `N3`, `R`, and `L`. The Readme describes `L` as the lights on/off state [P]; in the files it marks the unscored stretch before the first and after the last scored epoch.
- N1, N2, N3 and R minutes equal the participant table in all six. Total recording time equals the table in five; for EPCTL21 the file gives 415.5 min and the table 416.
- The staging file ends between 8 s before and 27 s after the end of the EDF. In four of six the last listed epoch runs past the end of the signal. In each of those it is an `L` epoch.

| Minutes | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 |
|---|---|---|---|---|---|---|
| N2 | 148.5 | 152.5 | 135.5 | 187.5 | 119.0 | 207.0 |
| N3 | 97.5 | 103.5 | 107.5 | 96.0 | 68.5 | 51.5 |
| R | 47.5 | 63.5 | 21.5 | 50.5 | 76.5 | 68.5 |
| First scored epoch starts, s | 990 | 2130 | 150 | 450 | 360 | 750 |

From the participant table, all 29 [P]: N2 68.5 to 254.5 min (median 155.5); N3 48.6 to 108.0 min (median 77.0); total sleep time 155.5 to 453.0 min.

### 3.7 Alignment of staging to signal [V for the numbers]

The staging came from a Polysmith report (`Code.zip`, `scoring convert.py`) and the signal from an AnyWave export. Neither file states how their clocks relate.

Test: η² of log 0.5–4 Hz power (Fz − Pz, 5 s bins) by stage, with the staging's time zero placed at signal time `s`. Positive `s` means the labels fit better when moved later.

| | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 |
|---|---|---|---|---|---|---|
| η² at `s` = 0 | 0.53 | 0.64 | 0.77 | 0.64 | 0.42 | 0.47 |
| Best `s`, seconds | +15 | +35 | +10 | +20 | +25 | +10 |
| η² relative to best at −30 / 0 / +30 | 0.92 / 0.99 / 0.97 | 0.91 / 0.98 / 0.99 | 0.96 / 1.00 / 0.99 | 0.95 / 0.99 / 1.00 | 0.93 / 0.97 / 0.99 | 0.82 / 0.98 / 0.94 |

- Slow-wave power is ordered N3 > N2 > N1, R, W in all six at `s` = 0, so there is no gross misalignment.
- −30 s is worse than 0 in all six. Between 0 and +30 s the six are split three to three.
- Calibration on 44 Sleep-EDFx telemetry nights (true offset 0): best `s` has median −5 s, quartiles −20 and 0; 6 of 44 nights gave +10 s or more. All six ANPHY nights gave +10 s or more.

Reading: the labels may sit a fraction of an epoch, at most about one epoch, early relative to the signal. The calibration set differs in derivation, scoring manual and population, so the lean could also come from scoring habits. The lights annotations do not decide it: they are compatible with zero and with the best-fitting shifts, depending on how the scorer treated the epoch containing the event.

What it affects: stage labels used as covariates and for the N2 and N3 subsets. Branch A and Branch B are both computed in signal time, so their alignment to each other does not depend on it.

### 3.8 Electrode positions [V]

`Co-registered average positions.pos`: 83 labels with three coordinates in centimetres [I for the unit, from the magnitudes]. Old-style names T3, T4, T5, T6. Besides the 10–10 sites it lists SO1, SO2, Zy1, Zy2 and the low rows F9–F12, FT9–FT12, TP9–TP12, P9–P12. All 83 labels match EDF labels after case folding.

### 3.9 Artifact matrices [V, second pass]

`Artifact matrix.zip` holds one `.mat` per participant, MATLAB v7.3 format. File names are inconsistent (`EPCTLxx_artndxn.mat`, `EPCTl03_artndxn.mat`, `EPCTL04_artndex.mat`, `EPCTL05_artdnex.mat`), so the loader matches on the participant number.

Each file holds `artndxn`, a logical matrix of 83 channels by epochs, and `visnum`, one stage code per epoch.

- `visnum` maps one-to-one onto the staging file in all six: L = −4, N3 = −3, N2 = −2, N1 = −1. Wake is 1 and REM is 0 in five participants; in EPCTL10 they are the other way round. The stage must therefore be taken from the staging file, not from `visnum`.
- `artndxn` has as many epochs as fit completely inside the EDF, which is one fewer than the staging file in four of six.
- Every `L` epoch is zero on all channels. No scored epoch is. Within scored epochs, wake included, 99.3 to 100% of channel-epochs are marked clean. So for these six a zero inside the scored night means artifact.
- Sleep epochs with at least one flagged channel: 2 to 11% in five participants, 32% in EPCTL03. N3 epochs with every channel clean: 97 to 100% in five, 61% in EPCTL03.
- Columns with fewer than 97% clean sleep epochs: none in three participants, one in two, two in EPCTL03.
- **The matrix has no channel labels.** Its 83 columns cannot be in plain EDF order, because the EDF stores `CP5` after the peripheral channels. Whether the order is that of the positions file or of the EDF with `CP5` moved is not known. Until it is, flags can be used per epoch but not per electrode.

### 3.10 Environment and reproduction of the committed readouts [V, second pass]

Added through uv: torch 2.15.0 (the default wheel, built for CUDA 13.2; all runs here were on CPU), einops 0.8.2, loguru 0.8.0, pandas 3.1.2, nisplus 0.1.0, h5py 3.16.0. Versions already present did not change (Python 3.12.14, NumPy 2.5.5, SciPy 1.18.1, MNE 1.13.2). `uv lock --check` passes. The environment grew to 5.5 GB.

- The base checkpoint (SHA-256 `ffc9fc10…f799`) loads with no missing or unexpected keys.
- A full SleepFM forward pass on four windows of ST7011 equals the stored centre and chunk readouts to within 0.002 on values up to 7.9, which is the resolution of the float16 storage.
- **Telemetry regression: pass.** 44 of 44 nights have the same token count, the same stage labels and the same missing pattern as the committed files.

| Largest absolute difference over 44 nights | ψ | PC1 | ψ from chunk readout |
|---|---|---|---|
| Uncentred CAP ruler | 1.9e-4 | 5.6e-5 | 2.2e-4 |
| Night-centred CAP ruler | 2.3e-4 | 9.3e-5 | 2.6e-4 |

The tolerance set in the plan was 1e-3. The remaining difference is of the size expected from the pooled constants being stored to four decimals [I]. Throughput: median 17 s per night, 13 minutes for all 44, on 8 CPU threads.

### 3.11 Branch A on the six development nights [V, second pass, descriptive]

Purpose: find out whether the frozen measurement runs on ANPHY at all, and how much it depends on the two open front-end choices. Nothing here is tuned or locked, and no slow-wave target is involved. Stage labels are the only outside quantity.

Channels in every variant: F3, F4, C3, C4, O1, O2, EOG1, EOG2 (BAS block); `ECG1 − ECG2`; `ChEMG1 − ChEMG2`, `LLEG+ − LLEG-`, `RLEG+ − RLEG-`. No respiratory block. EEG goes to the contralateral reference site and both EOG channels to the right-side site. EOG1 resembles F9 and EOG2 resembles F8 or F10 in the stored data (correlation 0.86 to 0.98 in most of the twelve 10-minute stretches checked, lower in three), so EOG1 is taken as the left eye [I]. The embedded stretch runs from the first to the last scored epoch. `prepare.resample` is applied unchanged after the derivation.

| Variant | Reference sites | 60 Hz notch | Largest line share at the encoder input, per participant |
|---|---|---|---|
| `tp_notch` | TP9, TP10 | yes | below 0.001 |
| `tp_raw` | TP9, TP10 | no | 0.03 to 0.55 |
| `p_notch` | P9, P10 | yes | below 0.001 |
| `p_raw` | P9, P10 | no | 0.004 to 0.55 |
| `stored_raw` | none (signals as stored) | no | 0.006 to 0.55 |

The 0.55 is the chin channel of EPCTL14.

Stage separation of ψ, median over the six participants (range in brackets for η²):

| Ruler | Variant | η² of ψ by stage | Median ψ in W / N1 / N2 / N3 / R | N3 below N2 in |
|---|---|---|---|---|
| Night-centred | `tp_notch` | 0.35 (0.24 to 0.45) | 0.90 / 0.43 / −0.43 / −0.57 / 0.03 | 3 of 6 |
| Night-centred | `tp_raw` | 0.37 (0.29 to 0.42) | 0.82 / 0.33 / −0.25 / −0.52 / −0.05 | 5 of 6 |
| Night-centred | `p_notch` | 0.34 (0.20 to 0.43) | 0.89 / 0.43 / −0.40 / −0.56 / 0.02 | 3 of 6 |
| Night-centred | `p_raw` | 0.36 (0.29 to 0.40) | 0.88 / 0.41 / −0.35 / −0.54 / −0.09 | 5 of 6 |
| Night-centred | `stored_raw` | 0.38 (0.34 to 0.41) | 0.89 / 0.44 / −0.35 / −0.57 / 0.08 | 5 of 6 |
| Uncentred | all five | 0.13 to 0.19 | −2.2 to −2.3 in every stage | 0 to 2 of 6 |

- Night-centred ruler: wake is the highest stage in all six participants under every variant. For comparison, the committed median η² was 0.41 on CAP and 0.37 on telemetry (Recon 6.2).
- Uncentred ruler: ψ sits near −2.25 with an SD of about 0.1 in every stage, as it did for telemetry (−2.4). It mostly identifies the kind of recording. Its committed median η² was 0.24 on CAP and 0.25 on telemetry.
- No 5-minute periodicity in the centre readout (share of variance explained by position in the chunk: 0.001 to 0.003). The chunk readout shows it, as known (0.03 to 0.05 night-centred, 0.31 to 0.42 uncentred).
- 98.7 to 98.9% of tokens have a full context window.

Agreement of ψ between variants, night-centred ruler, median correlation over participants (lowest participant in brackets):

| Comparison | All scored tokens | Within stage |
|---|---|---|
| Reference site only, with notch (`tp_notch`, `p_notch`) | 0.99 (0.98) | 0.99 (0.97) |
| Reference site only, without notch (`tp_raw`, `p_raw`) | 0.96 (0.94) | 0.95 (0.92) |
| Notch only, TP sites (`tp_notch`, `tp_raw`) | 0.87 (0.83) | 0.82 (0.72) |
| Notch only, P sites (`p_notch`, `p_raw`) | 0.91 (0.91) | 0.88 (0.85) |
| Re-referencing only, without notch (`p_raw`, `stored_raw`) | 0.99 (0.97) | 0.98 (0.97) |

Reading:

- The measurement runs, and the night-centred ruler behaves on ANPHY much as it did on the cohorts it was built with.
- The choice of reference site matters little. The notch matters: about a quarter to a third of the within-stage variance of ψ is not shared between the notched and un-notched versions.
- Stage separation does not favour either setting. The decision has to be made on other grounds and before any slow-wave target is joined.

Throughput: median 37 s per night per variant on 8 CPU threads, a little under half of it reading and filtering.

## 4. Gate 0 criteria

| Criterion (Plan, section 10) | State |
|---|---|
| a. Every file hashed and readable; every gap located | Met for the six development participants and the shared files. The artifact matrices are read, but their column order is unknown (3.9). 23 participants not downloaded |
| b. Staging aligned to signal time with a documented offset | **Open.** Format documented; offset known only to within about one epoch (3.7) |
| c. Re-extracted telemetry ψ within 1e-3 of committed values | **Met.** Largest difference 2.6e-4 over 44 nights, both rulers, three readouts (3.10) |
| d. At least 90% of scalp electrodes usable in at least 25 of 29 | Not testable yet. In the six, the dataset's own matrix flags at most two columns as poor (3.9), and no channel was flat or railed in the spot windows |
| e. N2 and N3 epoch counts per participant; a minimum fixed from counts alone | Counts available for all 29 from the participant table. Minimum fixed in the decisions record: 120 N2 and N3 epochs, and replacement of a development participant with fewer than 60 N3 epochs |
| f. Reference decision recorded | **Met** in the third pass: `docs/physiology-plan/paper2_physiology_decisions.md` and `physiology/channel_map.json` (Branch A `p_raw` primary, `tp_notch` robustness; Branch B mean of TP9 and TP10) |
| g. No Branch A or B value joined for an evaluation participant | Holds; no evaluation file is on disk |

## 5. Decisions now needed

1. **Branch A front end (Q5 and Q23, one decision).** The channel list is as in 3.11. Two coherent settings remain, and their ψ correlate at 0.91 (0.88 within stage):
   - `p_raw`: P9/P10 as reference sites and no notch. Nothing is added to the released preprocessing, and the reference sites are clean. The chin channel keeps its line noise (up to 55% of its variance in one participant).
   - `tp_notch`: TP9/TP10 and a 60 Hz notch. Closest to a mastoid montage and free of line noise, but it adds a filter the released preprocessing does not have.

   **Recommendation, changed in the second pass:** `p_raw` as primary and `tp_notch` as the prespecified robustness variant. The first pass recommended the notch. Since then the SleepFM code was read (it has no notch) and the six development nights showed no gain in stage separation from one. With the instrument described as frozen, the setting that adds nothing is the easier one to defend, and the notched variant then tests directly whether a result depends on line noise. Either way the setting must be fixed before any slow-wave target is joined.
2. **Reference for Branch B.** Recommended primary: mean of TP9 and TP10. The 0.5–4 Hz band removes their line noise. Average reference stays the prespecified alternative.
3. **Artifact matrix column order.** Ask the dataset authors, together with item 4. Until then the matrix is used per epoch only.
4. **Staging offset.** Recommended: ask the dataset authors how the staging clock relates to the EDF start; meanwhile treat the offset as zero and add a sensitivity analysis with the labels moved by one epoch.
5. **Environment (Q2).** Done. `pyproject.toml` and `uv.lock` are modified and uncommitted; `git checkout pyproject.toml uv.lock` followed by `uv sync` restores the earlier environment.
6. **Split (Q9).** Confirm 6 development participants, or raise it.
7. **The other 23 participants.** 70.5 GB of archives and, by extrapolation from these six, about 113 GB extracted. 120 GB is free. Keeping both archives and extracted files for all 29 does not fit. Options: delete each archive after its extraction is verified (the OSF hashes stay in `osf_listing.csv`); or keep archives and extract one participant at a time; or add storage.
