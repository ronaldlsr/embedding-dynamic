# Physiology manuscript: implementation tasks

Dependency-ordered tasks for the study specified in `paper2_physiology_research_plan.md` ("Plan"). Evidence is in `paper2_physiology_reconnaissance.md` ("Recon"). Open decisions are in `paper2_physiology_open_questions.md` (Q1, Q2, ...).

**State on 14 December 2026.** When this list was written nothing had been started. Since then, at the investigator's request, T10 was done for the six development participants and the parts of T11 that need no environment change were done (marked below). No package had been installed at that point.

**State after the second pass, 14 December 2026.** The packages were installed on the investigator's approval and the first milestone (T02 to T05) is complete: the telemetry regression passed. Branch A was also run on the six development nights under five front-end variants, as evidence for Q5 and Q23 (part of T12). Not started: T06 to T09 and everything from T13 on. Status lines below give the detail.

**State after the third pass, 14 December 2026.** The investigator asked for the recommended defaults to be adopted and for everything to be done except the download of the 23 evaluation participants. Done: T01, T06, T07, T08, T09, the token tables of T12, T14 on the six development nights, and T16. **T16 found that the primary target fails Gate 1 criterion b** (reliability of `Q_w` 0.18 against 0.6). T15 is therefore specified but not locked, and T17 and T18 are blocked until the investigator chooses the target (`physiology/results/gate1/gate1_report.md`, section 5; Q26). No learned quantity has been joined to an ANPHY slow-wave table. The suite now has 136 tests.

**State after the fourth pass, 14 December 2026.** The investigator chose the front-minus-back slow-wave power contrast over the 325 s support as the primary target (Q26). T15 is locked, T17 is run, and the analysis plan of T18 is written and hashed but not committed or registered. On the six development nights no learned comparison shows a gain for the new target (`physiology/results/gate1/gate1_report.md`, section 9). Next: T19 onward, which needs the 23 evaluation participants.

**Naming note.** In this repository "Paper 2" means the calibration manuscript. These tasks are for the separate physiology manuscript.

## 1. Ground rules for implementation

- Source data are read-only. Nothing under `data/` is modified, moved or deleted.
- Existing result artifacts under `real-data/`, `level2/` and `simulations/` are not rewritten. New constants go in new files.
- Existing scripts in `real-data/` and `level2/` regenerate committed results, so they are imported, not edited. Where behaviour must differ (local files, discontinuous recordings, explicit channel lists), a new wrapper is written.
- The three uncommitted working-tree files (`scripts/inspect_sleep_edf.py`, `src/data/sleep_edf.py`, `tests/test_sleep_edf_inspection.py`) belong to the investigator's work in progress and are left alone (Q16).
- Environment changes go through uv (`uv add`), with `uv.lock` committed by the investigator.
- No Branch B choice is made by looking at ψ (Plan 3.2). No Branch A and Branch B values are joined for evaluation participants before Gate 2.

## 2. Dependency graph

```mermaid
flowchart TD
  T01["T01 decisions"] --> T02["T02 environment"]
  T02 --> T03["T03 ruler sidecar and module"]
  T02 --> T04["T04 support bookkeeping"]
  T03 --> T05["T05 local embedding and telemetry regression"]
  T04 --> T05
  T02 --> T06["T06 slow-wave detector"]
  T06 --> T07["T07 matching and participation"]
  T02 --> T08["T08 statistics utilities"]
  T05 --> T09["T09 Sleep-EDFx rehearsal"]
  T06 --> T09
  T08 --> T09
  T01 --> T10["T10 download, manifest, split"]
  T10 --> T11["T11 header, EDF+D and staging audit"]
  T11 --> T12["T12 Branch A on ANPHY"]
  T05 --> T12
  T12 --> T13["T13 Gate 0 report"]
  T13 --> T14["T14 Branch B preprocessing, development"]
  T07 --> T14
  T14 --> T15["T15 detector specification lock"]
  T15 --> T16["T16 reliability and variation"]
  T16 --> T17["T17 development rehearsal"]
  T09 --> T17
  T17 --> T18["T18 analysis plan lock: Gate 1"]
  T18 --> T19["T19 Branch B on evaluation participants"]
  T19 --> T20["T20 locked evaluation"]
  T20 --> T21["T21 robustness set"]
  T21 --> T22["T22 outcome report: Gate 2"]
  T22 --> T23["T23 figures and decision: Gate 3"]
```

T02 to T09 need no ANPHY data and can start as soon as the environment is approved. T10 and most of T11 are already done for the development participants.

## 3. Modules

### 3.1 Existing modules to reuse

| Module or symbol | Used for | Used how |
|---|---|---|
| `real-data/prepare.py::resample`, `FS`, `TOKEN_S`, `EPOCH_S`, `STAGE_CODE` | Branch A preprocessing | Imported unchanged |
| `real-data/prepare.py::EDF`, `load_record`, `epochs_edfx`, `crop_edfx_cassette` | Telemetry regression (T05) | Imported unchanged; pattern in `level2/make_sources.py::pools` |
| `real-data/embed.py::load_model`, `embed_record`, `reference_forward` | Frozen encoder | Imported; `SLEEPFM_DIR` set to `/home/ronald/research/sleepfm-clinical/sleepfm` |
| `real-data/channel_map.py::MODALITIES`, `MAX_CHANNELS` | Block order and caps | Imported. `select_channels` is **not** used for ANPHY (Recon 8) |
| `real-data/stage2_cap_global_v3*/ruler.npz`, `nis_q1_seed*.pt`, `summary.json` | Frozen rulers | Read only |
| `level2/readouts.py::apply_real`, `REAL`, `REAL_SIGN` | Reference for the ruler formula and signs | Formula re-implemented in a small module (T03), because importing `readouts.py` runs the whole Level 2 script |
| `real-data/nis.py::encode` | NIS+ forward pass | Imported |
| `real-data/reduce.py::phase_r2` | Check for 5 min periodicity in new embeddings | Imported or copied with attribution |
| `src/data/sleep_edf.py` (`read_edf_header`, `sha256_of_file`, `lookup_manifest_sha256`, `find_gaps_and_overlaps`) | Hashing and header checks | Imported |
| `tests/` and the pytest configuration in `pyproject.toml` | Home for new tests | Extended |

### 3.2 Proposed new modules

Layout follows the repository: tested library code under `src/` with tests in `tests/`; study scripts in one flat folder with a `README.md` and `DESIGN.md`; reports in `results/`. Folder name is Q13.

| Proposed path | Content | Task |
|---|---|---|
| `src/learned/ruler.py` | Load `ruler.npz`, NIS+ weights and the sidecar; return ψ, PC1 and PCA16 for an embedding array | T03 |
| `src/learned/support.py` | Token times; support interval for centre, chunk and epoch-mean readouts; validity across gaps; embargo check | T04 |
| `src/data/edf_segments.py` | EDF+ timeline: data-record onsets from the annotation signal, contiguous-segment table, reading of one signal over a range of records. **Written**, with `tests/test_edf_segments.py` | T11 |
| `src/data/anphy.py` | File discovery, staging-text parser, artifact-matrix loader, electrode positions | T11 |
| `src/physiology/reference.py` | Re-referencing (linked TP9/TP10 or another stand-in for the mastoids, average); bipolar derivations for EMG and ECG | T14 |
| `src/physiology/artifacts.py` | Channel-epoch artifact flags | T14 |
| `src/physiology/spectral.py` | Band power per channel and epoch | T06 |
| `src/physiology/slow_waves.py` | Per-channel half-wave detector | T06 |
| `src/physiology/events.py` | Cross-electrode matching; `Q_e`; `Q_w`; event count; amplitude | T07 |
| `src/physiology/weights.py` | Spatial weights from electrode positions (`scipy.spatial.SphericalVoronoi`) | T07 |
| `src/stats/models.py` | Within-night centring, weighted least squares, ridge with unpenalized block, natural cubic splines, grouped inner folds | T08 |
| `src/stats/inference.py` | Sign-flip test, participant bootstrap, Holm | T08 |
| `src/stats/nulls.py` | Circular shift and participant swap | T08 |
| `physiology/osf_listing.py`, `make_split.py`, `fetch.py`, `audit_anphy.py`, `alignment_calibration.py` | OSF listing, split, verified download, manifest and Gate 0 audit. **Written**; replaces the proposed `inventory.py` | T10, T11 |
| `physiology/embed_local.py`, `regress_telemetry.py` | Branch A on local files; regression report | T05, T12 |
| `physiology/detect.py`, `build_table.py` | Branch B per participant; epoch table | T14, T19 |
| `physiology/reliability.py`, `fit_models.py`, `run_nulls.py`, `robustness.py`, `make_figures.py` | Gate 1 and Gate 2 analyses | T16 to T23 |

**As built in the third pass.** Added beyond the table: `src/physiology/reliability.py` (split-half estimators), `src/learned/epochs.py` (epoch means with support), `physiology/common.py` (paths, split guard, detector-lock guard), `channel_map.py`, `branch_a_tables.py`, `target_development.py`, `secondary_targets.py`, `rehearse_edfx.py`. `physiology/analysis.py` holds the model ladder, the guarded join and both nulls, in place of the proposed `fit_models.py` and `run_nulls.py`. `robustness.py` does not exist yet.

All of scipy's needs are already met (filters, splines, spherical Voronoi). No scikit-learn dependency is planned.

## 4. Tasks

Effort is in working days for one experienced person and is an **estimate, not a measurement**. Compute figures are labelled by source: [R] reported in the repository, [I] inferred, [unmeasured].

### Before ANPHY is needed

#### T01. Record the investigator's decisions

- **Status:** done. `docs/physiology-plan/paper2_physiology_decisions.md` records the adopted defaults and the instruction they rest on; `physiology/channel_map.py` writes `physiology/channel_map.json`; the query to the dataset authors is drafted in `physiology/results/gate0/author_query_draft.md` and not sent.
- **Depends on:** nothing.
- **Inputs:** `paper2_physiology_open_questions.md`.
- **Outputs:** a dated decisions file beside these documents, one line per question.
- **Acceptance:** every blocking question (Q1 to Q9) has an answer.
- **Effort:** investigator time.

#### T02. Make the environment able to run Branch A

- **Status:** done. torch 2.15.0, einops 0.8.2, loguru 0.8.0, pandas 3.1.2, nisplus 0.1.0, h5py 3.16.0; 96 tests pass; the checkpoint loads strictly. `pyproject.toml` and `uv.lock` are modified and uncommitted.
- **Depends on:** T01 (Q2).
- **Reuse:** `pyproject.toml`, uv.
- **Change:** add torch, einops, loguru, pandas, nisplus and `h5py` (for the ANPHY artifact matrices, Recon 11.5) through `uv add`; record resolved versions. `real-data/README.md` states `pip install nisplus`; the package's availability and version on the index have not been checked in this session.
- **Outputs:** updated `pyproject.toml` and `uv.lock`; a short environment note with versions and the torch build (CPU or CUDA).
- **Validation:** `uv run pytest` passes as before (not run during planning; run on 14 December after the Gate 0 additions: 79 passed, 72 of them pre-existing); `import torch, nisplus, einops, pandas` succeeds; `embed.load_model()` loads the checkpoint with no missing or unexpected keys.
- **Acceptance:** all three validations pass on a clean `uv sync`.
- **Effort:** 0.5 day. **Compute:** download of wheels only.
- **Risk:** the committed results were produced with unrecorded versions (Recon 2.3). T05 is the test of whether that matters.

#### T03. Ruler sidecar and ruler module

- **Status:** done. `physiology/make_ruler_sidecar.py` writes `physiology/rulers/cap_uncentred.json` and `cap_nightcentred.json`; `src/learned/ruler.py` with `tests/test_learned_ruler.py`. The pooled constants are the four-decimal values from `summary.json`; unrounded values were not kept.
- **Depends on:** T02.
- **Reuse:** `ruler.npz`, `nis_q1_seed{1,2}.pt`, `level2/readouts.py::apply_real` as the reference formula.
- **New:** `src/learned/ruler.py`; `ruler_sidecar.json` per ruler holding sign, pooled mean and SD, NIS+ constructor arguments, checkpoint hash and package versions. The sidecar is a new file in a new location; the run folders are not changed.
- **Inputs:** an `(n, 512)` embedding array. **Outputs:** ψ, PC1, `(n, 16)` PCA scores.
- **Validation:** unit test of shapes, NaN propagation and centring; the numerical test is T05.
- **Acceptance:** tests pass.
- **Effort:** 0.5 day.
- **Note:** the pooled mean and SD exist only rounded to four decimals (Recon 6.3). Unrounded values require the CAP embeddings (Q11). The rounding changes ψ by an affine map with relative error of order 1e-4 and does not affect any within-night analysis [I].

#### T04. Support bookkeeping

- **Status:** done. `src/learned/support.py` with `tests/test_learned_support.py`.
- **Depends on:** T02.
- **New:** `src/learned/support.py`.
- **Inputs:** `t_start`, token count, segment table. **Outputs:** per token: nominal time, support start, support end, valid flag; per epoch: the same for the six-token mean.
- **Validation tests:**
  1. Centre support equals `[τ − 150, τ + 150)`; the first 30 and last 29 tokens of each segment are invalid, matching the NaN pattern of `embed.embed_record`.
  2. Perturbation test on one telemetry night: change the signal in one 5 s token and confirm that exactly the centre embeddings whose computed support contains it change. This uses the real encoder and takes minutes [I].
  3. No support interval crosses a gap.
  4. Embargo function rejects any predictor whose support end exceeds the target start.
- **Acceptance:** all four pass.
- **Effort:** 0.5 to 1 day.

#### T05. Local embedding wrapper and telemetry regression

- **Status:** done, **passed**. `physiology/embed_local.py telemetry` and `regress_telemetry.py`; 44 of 44 nights, both rulers; largest absolute difference 2.6e-4 against a tolerance of 1e-3 (`physiology/results/gate0/psi_regression.csv`). Median 17 s per night on 8 CPU threads.
- **Depends on:** T03, T04.
- **Reuse:** `prepare.load_record`, `embed.embed_record`, pattern from `level2/make_sources.py::pools`.
- **New:** `physiology/embed_local.py` (reads local files, never downloads, never deletes); `physiology/regress_telemetry.py`.
- **Inputs:** 44 telemetry PSG and hypnogram pairs. **Outputs:** embedding cache with support columns; `psi_regression.md` with maximum and median absolute difference and correlation per night, for both CAP rulers, against `real-data/stage2_cap_global_v3*/psi/ST*.npz`.
- **Validation:** stage arrays equal the committed ones exactly; token counts equal; ψ and PC1 differences reported.
- **Acceptance:** maximum absolute ψ difference at most 1e-3 on every night (Plan, Gate 0c).
- **If not met:** check the checkpoint hash, then library versions, then float16 rounding; report before continuing.
- **Effort:** 1 day.
- **Compute:** `real-data/README.md` reports about 2 min per night per worker on 2 CPU cores [R], which would be about 1.5 h for 44 nights on one worker. Not timed on this machine [unmeasured]. The first night is timed and the estimate revised.
- **Storage:** about 13 MB per night for centre and chunk float16 arrays at roughly 6,200 tokens [I].

#### T06. Slow-wave detector and band power

- **Status:** done. `src/physiology/slow_waves.py`, `spectral.py`; `tests/test_physiology_detector.py` (7 tests). Thresholds checked against Massimini 2004 and Riedner 2007 on the web.
- **Depends on:** T02.
- **New:** `src/physiology/slow_waves.py`, `src/physiology/spectral.py`.
- **Inputs:** one channel in physical units, sampling rate, parameter set. **Outputs:** event table (negative-peak time, zero crossings, negative and peak-to-peak amplitude, duration); band power per epoch.
- **Validation tests (synthetic):**
  1. Planted half-waves of known time, amplitude and duration in coloured noise are recovered within a stated tolerance; none are found in noise alone above a stated rate.
  2. Events just inside and just outside each threshold are accepted and rejected.
  3. Band power of a sinusoid equals its analytic value.
  4. Results do not depend on chunk boundaries.
- **Acceptance:** tests pass. Thresholds remain provisional until T15.
- **Effort:** 1.5 days.

#### T07. Cross-electrode matching, participation and weights

- **Status:** done. `src/physiology/events.py`, `weights.py`; `tests/test_physiology_events.py` (16 tests, which also cover `reference.py` and `artifacts.py`).
- **Depends on:** T06.
- **New:** `src/physiology/events.py`, `src/physiology/weights.py`.
- **Inputs:** per-channel event tables, valid mask (channel × epoch), weights. **Outputs:** event table with `Q_e`; epoch table with `N_w`, `Q_w`, amplitude, count.
- **Validation tests (synthetic):**
  1. A wave planted on a known subset of electrodes gives `Q_e` equal to that subset's weight share.
  2. Invalid electrodes leave the denominator; epochs under the valid-weight minimum become missing.
  3. An epoch with no event has `Q_w` missing and count 0.
  4. Weights are positive, sum to 1 and are symmetric for a symmetric layout.
  5. Two waves closer than the matching span are merged or separated exactly as the rule says.
- **Acceptance:** tests pass.
- **Effort:** 1.5 days.

#### T08. Statistics utilities

- **Status:** done. `src/stats/models.py`, `inference.py`, `nulls.py`; `tests/test_stats.py` (12 tests). `src/physiology/reliability.py` with `tests/test_physiology_reliability.py` (5 tests) was added for T16.
- **Depends on:** T02.
- **Reuse:** the ridge pattern in `level2/readouts.py::ridge_fit`.
- **New:** `src/stats/models.py`, `inference.py`, `nulls.py`.
- **Validation tests (simulated participants):**
  1. With no true effect of the added predictor, mean `ΔR²` is near zero and the sign-flip test rejects at about its nominal rate over repeated simulations.
  2. With a planted effect, `ΔR²` recovers its size.
  3. With strongly autocorrelated predictor and outcome and no true link, the participant-level test keeps its level, and an epoch-level test does not. This documents why epochs are not the unit.
  4. Standardization, knots and penalty are computed from training participants only (test by perturbing the held-out participant and confirming fitted quantities do not change).
  5. Both nulls return distributions centred on zero under no effect.
- **Acceptance:** tests pass.
- **Effort:** 2 days. **Compute:** seconds to minutes.

#### T09. Sleep-EDFx rehearsal

- **Status:** done. `physiology/rehearse_edfx.py`; `physiology/results/gate1/gate1_report.md`, section 6. Outcome: global slow-wave power at Fpz-Cz, chosen because it is not a candidate target. Both nulls are centred on zero (100 draws each). A machinery check only.
- **Depends on:** T05, T06, T08.
- **Inputs:** telemetry embeddings and ψ from T05; Fpz-Cz and Pz-Oz from local telemetry files.
- **Outputs:** epoch table per night with stage, elapsed time, slow-wave power, event rate, amplitude, anterior–posterior power contrast, ψ, PCA16; one end-to-end run of M0 to M3 with both nulls, grouped by **subject** (two nights per subject stay together); `pipeline_rehearsal.md`.
- **Acceptance:** the pipeline runs end to end; nulls centred near zero; the report states that telemetry was exposed during ruler development and that nothing in it is a finding.
- **Effort:** 1.5 days.
- **Limit:** no spatial target. ψ and the conventional features come from the same two derivations.

### Gate 0 on ANPHY

#### T10. Download, manifest and split

- **Status:** done for the shared files and the six development participants (`physiology/results/gate0/osf_listing.csv`, `split.json`, `manifest.csv`). The 23 evaluation archives (70.5 GB) are not downloaded; that needs the storage decision in Q25.
- **Depends on:** T01 (Q1, Q3, Q9).
- **Inputs:** the OSF archive or per-participant archives.
- **Outputs:** `manifest.csv` (path, bytes, SHA-256, participant); `split.json`.
- **Order inside the task:** list the OSF storage and record archive names and sizes; list participant identifiers; write `split.json`; only then open any signal or annotation file.
- **Validation:** hashes recomputed once after extraction; participant count equals the published 29 or the difference is explained. Checked: 29 archives are listed on OSF (Recon 11.2).
- **Acceptance:** manifest complete; split file timestamped before the first header read.
- **Effort:** 0.5 day plus transfer time.
- **Storage:** measured for six participants: 18.2 GB of archives, 29.5 GB extracted. For all 29: 88.7 GB of archives [V] and about 143 GB extracted [I]. 120 GB is free now, so archives and extracted files for all 29 do not fit together (Q25).

#### T11. Header, discontinuity and staging audit

- **Status:** done for the six development participants except one item: a staging offset resolved to better than one epoch (Q24). `channel_map.json` was written in the third pass. Second pass: `src/data/anphy.py` is written and tested (labels, staging, derived channels, artifact-matrix loader), and the artifact matrices are audited (`artifact_matrix.csv`); their column order is unknown. Validation tests 1, 2 and 4 pass. Test 3 holds for the 30 s grid, but in four of six the final unscored `L` epoch runs past the end of the signal by up to 27 s. Report: `physiology/results/gate0/gate0_partial_report.md`.
- **Depends on:** T10.
- **Reuse:** `src/data/sleep_edf.py::read_edf_header`.
- **New:** `src/data/edf_segments.py`, `src/data/anphy.py`.
- **Outputs:** `header_audit.csv` (labels, rates, units, prefilter text, reference as documented); segment table per participant; `stage_alignment.md`; `channel_map.json` with the Branch A list, Branch B eligible electrodes and weights; reference decision.
- **Validation tests:**
  1. A synthetic EDF+D file with a known gap is read back with the correct segment table.
  2. Reader output equals `mne` output on one contiguous stretch of one development participant.
  3. Stage epochs lie on a 30 s grid and inside the signal timeline.
  4. Stage plausibility for alignment: slow-wave band power on one central channel is higher in N3 than in wake. Stage labels and power only; no Branch A quantity.
- **Acceptance:** Plan Gate 0 criteria a, b, d, e, f.
- **Effort:** 2 days.
- **Compute:** header reads are immediate. Test 4 reads one channel per night (about 27 million samples at 1000 Hz for 7.5 h) [I].

#### T12. Branch A on ANPHY

- **Status:** run on the six development nights under five front-end variants (`physiology/embed_local.py anphy`, `branch_a_dev.py`; Gate 0 report 3.11). Measured: median 37 s per night on 8 CPU threads. Open: the 23 evaluation nights. Third pass: the front end is fixed (`p_raw` primary, `tp_notch` robustness; decisions record) and `physiology/branch_a_tables.py` wrote the per-token tables with support columns for both, six nights each.
- **Depends on:** T11, T05.
- **Reuse:** `prepare.resample`, `embed.embed_record`, `src/learned/ruler.py`, `src/learned/support.py`.
- **New:** an ANPHY loader in `physiology/embed_local.py` that builds the same `sig` dictionary as `prepare.load_record` from the fixed channel list, per contiguous segment.
- **Outputs:** per participant: centre and chunk embeddings, ψ, PC1, PCA16 under both CAP rulers, token times, support, valid flags; a log of channels used.
- **Validation:** no context window spans a gap; `phase_r2` shows no 5 min periodicity in the centre readout; ψ distribution by stage summarized **for development participants only**.
- **Acceptance:** all 29 nights embedded; logs complete.
- **Effort:** 1 day.
- **Compute:** measured in the second pass: 26 to 49 s per night with twelve channels on 8 CPU threads, a little under half of it reading and filtering. The earlier text expected several times the telemetry figure; it is about twice.
- **Scope note:** running Branch A on evaluation participants here is allowed because nothing in it is tuned. Its outputs are not joined with Branch B for those participants until T20.

#### T13. Gate 0 report

- **Depends on:** T12.
- **Outputs:** one page stating each Gate 0 criterion, its evidence file, pass or fail.
- **Acceptance:** investigator sign-off.
- **Effort:** 0.5 day.

### Gate 1 on development participants

#### T14. Branch B preprocessing and artifact rules

- **Status:** done for the six development nights. `physiology/detect.py` (about 55 s per night to prepare, 6 s to detect), `build_table.py`, `src/physiology/reference.py`, `artifacts.py`. Cache about 5 GB. T13 was not a precondition in practice: Gate 0 is still not passed (staging offset).
- **Depends on:** T13, T07.
- **New:** `src/physiology/reference.py`, `src/physiology/artifacts.py`, `physiology/detect.py`.
- **Inputs:** six development nights. **Outputs:** decimated, re-referenced, band-limited cache; channel × epoch valid mask; comparison with the dataset's artifact matrix.
- **Validation:** decimation preserves a planted 1 Hz wave's amplitude within tolerance; re-referencing checked on synthetic data; flagged fraction per participant compared with the published 81.5% ± 9.8% good epochs as a plausibility check only.
- **Acceptance:** artifact rule written down with every threshold; valid-weight minimum met on a stated share of NREM epochs.
- **Effort:** 2 days.
- **Compute and memory:** one night at 1000 Hz and 83 channels is about 2.2 billion samples. Held as float64 that is about 18 GB, too much for 30 GB of RAM alongside filtering copies [I]. Channels are therefore read and decimated one at a time. At 32 Hz a night is about 0.3 GB in float32 and the cohort about 8 GB [I]. Higher-frequency artifact measures are computed during the same pass, before decimation.

#### T15. Detector specification lock

- **Status:** **locked** on 14 December 2026, 06:47:36 UTC (`physiology/lock_detector.py` → `results/gate1/detector_spec.lock.json`), after the decision on Q26 and before any ψ join. `physiology/targets.py` writes the locked targets.
- **Depends on:** T14.
- **Inputs:** original papers for every threshold marked † in Plan 3.2; development nights.
- **Outputs:** `detector_spec.md` with each parameter, its source and page, and any deviation with its reason; event counts per stage per development participant; group topography of detection rate.
- **Validation:** plausibility only: more events in N3 than N2; frontal predominance under a mastoid reference if the literature says so for the chosen detector. No ψ.
- **Acceptance:** specification committed; from here Branch B is frozen.
- **Effort:** 1 day.

#### T16. Reliability and variation

- **Status:** done; **criterion b fails**. `physiology/reliability.py`, `target_development.py`, `secondary_targets.py`; `physiology/results/gate1/gate1_report.md`. Reliability of `Q_w` 0.18 (0.05 to 0.55); no prespecified variant or window reaches 0.6. The front-minus-back slow-wave power contrast over 325 s reaches 0.74 (0.66 to 0.81).
- **Depends on:** T15.
- **New:** `physiology/reliability.py`.
- **Outputs:** `reliability.md` (interleaved-electrode halves; odd versus even events), `variation.md` (within-stage variance, variance after M0 and M1 by grouped cross-validation among the six, implied ceiling).
- **Acceptance:** Plan Gate 1 criteria b, c, f.
- **Effort:** 1 day.
- **Limit:** six participants give a rough estimate of the ceiling. It is used as a go/no-go check, not as a result.

#### T17. Development rehearsal

- **Status:** done. `physiology/rehearse_dev.py` (27 s with 200 draws per null) and the post hoc `rehearse_dev_checks.py`; Gate 1 report, section 9. H1: −0.014 (0 of 6 positive); H2: −0.037; both inside the nulls. The positive control (16 components for global slow-wave power) is found, so the join is sound.
- **Depends on:** T16, T09.
- **Outputs:** M0 to M3 and both nulls on the six development participants, leave-one-out among them; `pipeline_rehearsal.md` for ANPHY.
- **Acceptance:** runs end to end; nulls centred; no code path reads an evaluation participant's joined table (enforced by a test that the loader refuses identifiers outside the development list until a lock file exists).
- **Effort:** 1 day.
- **Limit:** with six participants the effect estimates are not informative and are not used to change the plan.

#### T18. Analysis plan lock

- **Status:** written, hashed and committed. `physiology/results/gate1/analysis_plan.md` with `analysis_plan.sha256.json` (file hashes taken before the rehearsal ran); commit `a642d68`, pushed on 14 December 2026. The external registration (Q17) is still open.
- **Depends on:** T17, Q8.
- **Outputs:** `analysis_plan_locked.md` with the SESOI, thresholds, model definitions, robustness list and the commit hash of the code; optional external registration (Q17).
- **Acceptance:** investigator sign-off. Gate 1 closed.
- **Effort:** 0.5 day.

### Gate 2 on evaluation participants

#### T19. Branch B on evaluation participants

- **Depends on:** T18.
- **Outputs:** epoch tables for 23 participants; coverage and reliability on the evaluation set.
- **Acceptance:** locked code ran without modification; reliability reported.
- **Effort:** 0.5 day. **Compute:** unmeasured; one streaming pass per night.

#### T20. Locked evaluation

- **Depends on:** T19.
- **New:** `physiology/fit_models.py`, `run_nulls.py`.
- **Outputs:** `per_participant_losses.csv`, `comparisons.csv`, `nulls.csv`, `diagnostics.csv` (Plan, Gate 2).
- **Acceptance:** one run; outputs hashed and dated.
- **Effort:** 1 day.
- **Compute:** 23 outer folds, each with inner grouped folds for the ridge penalty, on roughly ten to twenty thousand NREM epochs in total [I: 29 nights at a few hundred N2 and N3 epochs each]. Linear algebra of this size takes seconds per fit. The nulls multiply that by the number of null draws; a few hundred draws remain within minutes to an hour [I, unmeasured].

#### T21. Robustness set

- **Depends on:** T20.
- **Outputs:** `robustness.csv`, one row per check in Plan section 7.
- **Extra runs needed:** Branch B under average reference, two threshold variants, a relative threshold and the stricter artifact rule (five reruns of T19); Branch A with the second montage (one rerun of T12); a cross-fitted ruler on ANPHY training folds (PCA and NIS+ refitted per fold).
- **Effort:** 2 days.
- **Compute:** the cross-fitted ruler is the largest item: one NIS+ fit per outer fold. Training cost per fit is not recorded in the repository [unmeasured]; the research note gives about 30 min on two cores for a whole ruler run including the q-scan [R]. If that proves too slow, the cross-fitted ruler uses a fixed, smaller number of folds, decided before the run.
- **Dependent on Q11:** seed sensitivity of the CAP ruler requires the CAP recordings to be downloaded and re-embedded. Without that, seed sensitivity is assessed on the cross-fitted ruler only.

#### T22. Outcome report

- **Depends on:** T21.
- **Outputs:** `outcome.md`: classification A to E by the rules of Plan section 8, with the numbers each rule used and a list of deviations.
- **Effort:** 0.5 day.

### Gate 3

#### T23. Figures and decision

- **Depends on:** T22.
- **New:** `physiology/make_figures.py`.
- **Outputs:** the five figures of Plan section 12; a decision memo.
- **Effort:** 3 days.

## 5. Totals and assumptions

| Block | Tasks | Effort estimate |
|---|---|---|
| Before ANPHY | T02 to T09 | about 9 days |
| Gate 0 | T10 to T13 | about 4 days plus download |
| Gate 1 | T14 to T18 | about 5.5 days |
| Gate 2 | T19 to T22 | about 4 days |
| Gate 3 | T23 | about 3 days |
| **Total** | | **about 25 to 26 working days** |

Assumptions behind these figures:

- One person who knows the repository; no waiting time for decisions included.
- ANPHY files match the published description. Surprises in the EDF+D structure, the reference or the staging format add to T11. Outcome for six participants: no discontinuities, but the reference, the peripheral channels and the line noise differ from what was assumed, which adds a re-referencing and notch step to T12 and T14 (about 1 day [estimate]).
- Everything runs on the local CPU. The GPU is not required; whether to use a CUDA build of torch is Q18.
- No throughput has been measured on this machine. Every compute figure above is either quoted from the repository's documents or inferred from array sizes, and is replaced by a measurement at the first opportunity (T05, T12).
- Manuscript writing is not included.

## 6. First milestone

T02 to T05: a pinned environment, the ruler module with its sidecar, support bookkeeping, and a regression report showing that ψ re-extracted from the 44 local telemetry nights matches the committed series.

Reasons for starting there:

- It needs no download and no new scientific decision beyond the environment.
- It is the only way to find out whether the local checkpoint, code and library versions reproduce the published readouts. Everything in Branch A rests on that.
- Its outputs (embeddings with support intervals, PCA16 for telemetry) are needed by the rehearsal in T09.

T06 to T08 can proceed in parallel, since they use synthetic data only.
