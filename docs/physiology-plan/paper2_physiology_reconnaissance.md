# Physiology manuscript: reconnaissance

Planning document for the proposed sleep-physiology manuscript, "What does a learned sleep coordinate measure? Validation against regional slow-wave organization". Companion documents in this directory: `paper2_physiology_research_plan.md`, `paper2_physiology_implementation_tasks.md`, `paper2_physiology_open_questions.md`.

**Naming note.** Inside this repository "Paper 2" already means the calibration manuscript ("Embeddings as Scientific Instruments"). These files keep the requested `paper2_physiology_` prefix but describe a different manuscript. See section 3.

## Evidence labels

| Label | Meaning |
|---|---|
| **[V]** | Verified in this session by reading the file, header or artifact named |
| **[R]** | Reported by a committed repository document or result file; not re-run here |
| **[P]** | Taken from a published external source; not verified against local data |
| **[I]** | Inferred from the evidence; could be wrong |

Recommendations are kept out of this document. They are in the research plan.

**Update, 14 December 2026.** Sections 1 to 10 describe the state when planning ended, before any ANPHY-Sleep file was on disk. Six participants were downloaded and audited afterwards, at the investigator's request. Section 11 records what was found. Statements in sections 4 and 9 that it supersedes are marked "superseded".

## 1. Session record

| Item | Value |
|---|---|
| Date | Planning request at 23:38 on 13 December 2026, local time (UTC+8); documents finished about 00:10 on 14 December |
| Working directory | `/home/ronald/research` (not a git repository) |
| Repository root | `/home/ronald/research/embedding-dynamic`, branch `main`, commit `829bbb5f66d9ce43c2f9857812c4f541a67a9742`, remote `git@github.com:ronaldlsr/embedding-dynamic.git` |
| How that commit arrived | Fast-forward `git pull` run in the investigator's terminal at 23:33 local time (UTC+8) on 13 December, five minutes before the planning request. No git write command was run by the planning session |
| Working tree before this session | Three modified, uncommitted files: `scripts/inspect_sleep_edf.py`, `src/data/sleep_edf.py`, `tests/test_sleep_edf_inspection.py`. Not touched |
| SleepFM-Clinical clone | `/home/ronald/research/sleepfm-clinical`, commit `2bcbae04c3592f61352addb7ac3d4193f0a3ca25` (6 March 2026), remote `https://github.com/zou-group/sleepfm-clinical.git` |
| Environment manager | uv 0.12.5; `.python-version` 3.12; `.venv` with Python 3.12.14, MNE 1.13.2, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, pytest |
| Machine | Linux 7.0.0-44, 16 CPU threads, 30 GB RAM, NVIDIA RTX 5060 Laptop GPU (8 GB), 165 GB free on `/`. `/tmp` is a 16 GB tmpfs |
| Instructions | No `AGENTS.md` anywhere under `/home/ronald/research`. No `docs/` directory existed before this one |

What was run, all read-only:

1. Directory listings and `du` on the three sibling directories.
2. Reading of source files, READMEs, CSV/JSON result tables and the real-data research note PDF.
3. A header-only parse of every local Sleep-EDFx file: the 256-byte fixed header and the per-signal header of 197 PSG and 196 hypnogram files. It compared each file size with the size the header implies and compared the start date and time fields of each PSG with its hypnogram. No signal samples were read.
4. `mne.read_annotations` on the 196 hypnogram files (a few kB each) to count stage labels and check the 30 s grid.
5. Loading of the committed `ruler.npz` files, a few `psi/*.npz` files in full, and the `stage` arrays of the committed psi files, to list shapes, NaN edges and stage counts.
6. `sha256sum` of the SleepFM base checkpoint.
7. Three web searches for public metadata on ANPHY-Sleep: one during reconnaissance, and two while writing these documents to confirm the citation, the data licence and the OSF record. Only the article text and the OSF overview page were read. No dataset file was downloaded and nothing was uploaded.
8. A power calculation with SciPy for the split sizes in the research plan. It used no data.

What was not run: the test suite, any embedding extraction, any model training, full SHA-256 verification of the 8.2 GB of recordings, and any package installation.

Later work in the same session (a download, an audit and a run of the test suite) is listed in section 11.1.

## 2. Repository architecture

### 2.1 Layout [V]

Parent directory `/home/ronald/research/` contains exactly three entries:

| Path | Size | Content |
|---|---|---|
| `embedding-dynamic/` | 396 MB (305 MB is `.venv`) | Code and result tables |
| `sleepfm-clinical/` | 102 MB | Upstream SleepFM-Clinical code and three checkpoints |
| `data/physionet.org/files/sleep-edfx/1.0.0/` | 8.2 GB | Sleep-EDF Expanded, raw |

Inside `embedding-dynamic/`:

| Folder | Role | Belongs to |
|---|---|---|
| `simulations/` | Level 1 calibration: simulators with known dynamics, observation maps, small trained encoders | Calibration manuscript |
| `real-data/` | SleepFM-Clinical embeddings, PCA16, NIS+ ruler and Kramers–Moyal fits on 111 public nights | Calibration manuscript; front end reusable |
| `level2/` | Known hidden state mixed into real tokens, passed through the frozen encoder and the real-data rulers | Calibration manuscript |
| `src/data/sleep_edf.py`, `scripts/inspect_sleep_edf.py`, `tests/` | Strict Sleep-EDF pairing, header parsing, annotation checks, one-recording inspection report; 56 test functions | Shared infrastructure |
| `artifacts/sleep_edf_inspection/` | Output of one inspection run on SC4001 (git-ignored) | Shared infrastructure |

### 2.2 Conventions [V]

- Each study folder is flat: scripts, a `README.md` with run order and results, sometimes `DESIGN.md`, plus `results/`, `figures/` and `evidence/` subfolders (`level2/`).
- Scripts in `real-data/` import each other by bare module name (`from channel_map import ...`) and are run from their own folder. `level2/` reaches them with `sys.path.insert(0, "../real-data")`.
- Paths and options are environment variables: `RD_OUT` (default `/tmp/rd`), `SLEEPFM_DIR` (default `/tmp/sleepfm-clinical/sleepfm`), `L2`/`L2_OUT` (default `/tmp/l2`), `TRAIN`, `NORM`, `CENTER`, `SEEDS`, `Q1_SEEDS`, `N_PAIRS`, `THREADS`.
- Recordings, embeddings and per-token PCA series are deliberately not stored in the repository (`README.md`, `.gitignore`). Small derived tables, rulers and per-token scalar readouts are committed.
- `pyproject.toml` sets `package = false`; tests run with `pythonpath = ["."]`.

### 2.3 Environment gap [V]

`pyproject.toml` declares only `matplotlib`, `mne`, `numpy` and a `pytest` dev group. `uv.lock` has 34 packages and none of torch, pandas, nisplus, einops, loguru, h5py or scikit-learn. The modules that need them:

| Needed by | Packages |
|---|---|
| `real-data/embed.py` and upstream `models/models.py` | torch, einops, loguru |
| `real-data/run_stage2.py`, `research_stage2.py`, `seed_audit.py`, `metadata.py` | pandas (and xlrd for `metadata.py`) |
| `real-data/nis.py`, `level2/readouts.py` | nisplus, torch |

`real-data/setup.sh` installs most of these with unpinned `pip install` and does not install `nisplus`. The versions used to produce the committed results are not recorded anywhere in the repository. `simulations/README.md` names Python 3.14 with pandas 3.1, so the committed results came from at least one other environment [I]. `simulations/build_note.py` and `level2/readout_diagnostics.py` contain paths under `/home/user/workspace/...`, which is consistent with the runs having been made on a different machine [I].

**Consequence:** the embedding, ruler and Level 2 code cannot run in the current `.venv`. Only the Sleep-EDF inspection code can.

## 3. Manuscript identity and numbering [V]

- "Paper 2" in this repository is the calibration study:
  - `simulations/diffusion-suite/Diffusion-suite-report.md`: "Paper 2, 'Embeddings as Instruments', calibration ladder".
  - `simulations/diffusion-suite/run_suite.py` and `simulations/observation-maps/run_maps.py` docstrings: "Paper 2, step 0b/0c".
  - `level2/evidence/audit_level2_numbers.md` audits `paper-2/manuscript/sections/04b_methods_level2.md` and `06b_results_level2.md`.
  - Both research notes carry the series title "Embeddings as Scientific Instruments".
- The `paper-2/manuscript/` tree those files refer to is not in this checkout. No manuscript text, title page or proposal document is local, so manuscript titles could only be read from the notes and reports above.
- No file in the repository mentions a physiology manuscript, ANPHY, slow waves or high-density EEG (searched, excluding `.venv` and `.git`).

**Conflict:** the requested filenames `paper2_physiology_*` attach the number 2 to the physiology study, while the repository uses it for the calibration study. Nothing was renamed. A decision is listed in `paper2_physiology_open_questions.md`.

## 4. Local data and artifact inventory

### 4.1 Summary

| Resource | Present locally? | Raw | Annotations | Derived |
|---|---|---|---|---|
| Sleep-EDFx cassette (SC) | Yes | 153 PSG | 152 hypnograms | psi for 2 nights only |
| Sleep-EDFx telemetry (ST) | Yes | 44 PSG | 44 hypnograms | psi for all 44 nights |
| CAP Sleep Database | **No** | none | none | psi, stage and A-phase per token for 65 of 108 nights |
| ANPHY-Sleep | **No** at the end of planning. Superseded: 6 of 29 participants now local (section 11) | 6 recordings | 6 staging files | Gate 0 audit tables |
| SleepFM embeddings (512-d) | **No** | | | `/tmp/rd` does not exist |
| PCA16 per-token series | **No** | | | only the projection matrices in `ruler.npz` |
| Trained PCA and NIS+ rulers | Yes | | | five run folders under `real-data/` |
| Electrode-position files | **No** at the end of planning. Superseded: the ANPHY average positions file is local (section 11) | | | |
| Artifact annotations | **No** at the end of planning. Superseded: the ANPHY artifact matrices are local but not yet readable (section 11) | | | |
| Simulation and calibration outputs | Yes (tables and figures) | | | per-record signals and readouts under `/tmp/l2` do not exist |

### 4.2 Sleep-EDF Expanded [V unless marked]

Path: `/home/ronald/research/data/physionet.org/files/sleep-edfx/1.0.0/`. Format: EDF for PSG, EDF+C annotation files for hypnograms.

| Property | Cassette (`sleep-cassette/`, 7.1 GB) | Telemetry (`sleep-telemetry/`, 1.1 GB) |
|---|---|---|
| PSG files | 153 | 44 |
| Hypnogram files | 152; `SC4262` has no local hypnogram | 44 |
| Subjects | 78 (75 with two nights, 3 with one) | 22, two nights each |
| Channels and native rates, identical in every file | `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal` at 100 Hz; `Resp oro-nasal`, `EMG submental`, `Temp rectal`, `Event marker` at 1 Hz | `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`, `EMG submental` at 100 Hz; `Marker` at 10 Hz |
| Record duration | 17.0 to 24.0 h, median 23.0 h | 7.5 to 10.7 h, median 8.6 h |
| Prefilter text in header | `HP:0.5Hz LP:100Hz [enhanced cassette BW]` on EEG and EOG; EMG is `HP:16Hz Rectification LP:0.7Hz` (an envelope) [R: `artifacts/sleep_edf_inspection/channels.csv`, SC4001] | `LP:800Hz HP:0.03Hz` on all four signals (ST7011) |
| File size equals header-implied size | 153 of 153 | 44 of 44 |
| PSG and hypnogram header start times equal | 152 of 152 pairs | 44 of 44 pairs |
| Stage labels | `Sleep stage W/1/2/3/4/R/?`, `Movement time` (Rechtschaffen and Kales) | same, without `?` |
| Annotation grid | every duration a multiple of 30 s; first onset 0 s in every file | every duration a multiple of 30 s; first onset is 0 s in 18 files, 30 s in 14 and between 60 and 6,780 s in the other 12, so many records begin unscored |

Further facts:

- Identifiers: record `SC4ssn` or `ST7ssn` (subject `ss`, night `n`). `real-data/subjects.csv` lists 305 records with subject, night, age, sex, condition (`home`, `placebo`, `temazepam`, `lab`) and group.
- Provenance files present: `RECORDS` (197 PSG paths, all present locally), `RECORDS-v1`, `SHA256SUMS.txt` (398 lines), `SC-subjects.xls`, `ST-subjects.xls`, `index.html`. The directory layout is that of a PhysioNet mirror download [I]. File modification times are almost all 4 February 2024, which is earlier than the 1 December 2026 inspection report that found only 101 PSG files, so they are upstream timestamps and do not date the download [I].
- `SHA256SUMS.txt` lists `sleep-cassette/SC4262FC-Hypnogram.edf`, so that file exists upstream and is simply missing locally.
- Hash checks: only SC4001's PSG and hypnogram have been hashed against the manifest [R: `artifacts/sleep_edf_inspection/inspection_report.md`]. That report was generated on 1 December while the download was incomplete (it counts 101 PSG files) and is stale on counts.
- No licence or access text is stored locally. PhysioNet publishes this database as open access; the exact licence should be confirmed on the PhysioNet page before it is cited.
- Stage alignment: hypnogram onsets are seconds from the hypnogram file's own start; with equal header start times the offset to the PSG is 0 s. Cassette hypnograms can extend beyond the signal (SC4001: a `Sleep stage ?` interval from 79,500 to 86,400 s) [R].

**Adequacy.** Two bipolar EEG derivations along the midline. Adequate for rehearsing the pipeline and for non-spatial slow-wave measures (power, event rate, amplitude, a two-site anterior–posterior contrast). Not adequate for any regional or spatial-participation claim. Cassette EEG is high-pass filtered at 0.5 Hz in hardware, which attenuates the slow-oscillation band; cassette respiration and EMG are 1 Hz envelopes, which `real-data/README.md` flags as out of distribution for SleepFM.

### 4.3 CAP Sleep Database

- Raw recordings and scoring files: **absent** [V]. `real-data/records.csv` lists 108 CAP records as remote PhysioNet paths only.
- What exists: per-token `psi`, `pc1`, `psi_chunk`, `stage`, `aphase` for 65 nights in `real-data/stage2_cap_global_v3/psi/` and `real-data/stage2_cap_global_v3_nightcentred/psi/` [V]. The 65 are `n1`–`n16`, `nfle1`–`nfle3`, `nfle10`–`nfle39`, `ins1`–`ins9`, `narco1`–`narco5`, `brux1`–`brux2`. No RBD, PLM or SDB night was extracted.
- Channel labels, sampling rates and the modalities present per CAP night were recorded in `manifest.csv`, built from logs in `/tmp/rd/log`. Neither exists now [V]. Which CAP nights contributed RESP or EKG blocks to the ruler is therefore unknown.
- `real-data/metadata.py` treats each CAP record as its own subject [V]. This has not been checked against the CAP documentation.
- Extraction of the remaining 194 nights "was stopped so that the analysis could run on what was available" [R: `real-data/Real-data-research-note.pdf`].

**Adequacy.** No CAP analysis that needs signals or embeddings can be run. The frozen rulers fitted on CAP can still be applied to new data.

### 4.4 ANPHY-Sleep

**Absent locally** when this section was written [V]; see section 11 for the six participants downloaded since. The following is from the data descriptor (Wei et al., *Scientific Data* 2024, [doi:10.1038/s41597-024-03722-1](https://www.nature.com/articles/s41597-024-03722-1)) and the [OSF record](https://doi.org/10.17605/OSF.IO/R26FH) [P]:

| Property | Published value |
|---|---|
| Participants | 29 healthy adults, 13 female, age 20 to 44; one overnight recording each; recorded at the Montreal Neurological Institute |
| Signals (descriptor Table 1) | 83 scalp EEG (10–10 system), 4 EOG, 3 EMG (chin, left leg, right leg), 1 ECG, all at 1000 Hz, 16-bit, physical range −8000 to 8000. Superseded for the peripheral channels: the files hold 2 EOG, 6 EMG electrodes and 2 ECG (section 11.3) |
| Respiratory signals | Airflow, effort and SpO2 sensors were applied, but the shared data types are EEG, EOG, EMG and ECG only (descriptor Table 2) |
| Format | EDF+D, one file per participant folder. Superseded: the six files inspected are EDF+C (section 11.3) |
| Staging | AASM, 30 s epochs, one board-certified technologist, scored "using a mastoid reference montage, EOG, and chin EMG"; text file with label, start time and duration |
| Artifact information | A channels × epochs 0/1 matrix from "High-Density-SleepCleaner". Zero means artifact *or* not in the sleep stage of interest |
| Reported quality | 98.1% ± 1.7% good channels, 81.5% ± 9.8% good epochs. A channel was "poor" if fewer than 97% of sleep epochs were artifact-free; an epoch was "bad" if any single channel had an artifact |
| Electrode positions | One file of average co-registered positions (`Co-registered average positions.pos`) |
| Participant table | An xlsx file with sex, age and sleep measures per participant |
| Licence of the data | CC0 1.0 Universal, as shown on the OSF record. The article itself is CC BY-NC-ND 4.0 |
| Distribution | The descriptor names one compressed file, `ANPHY-Sleep.zip`. The OSF activity log also shows per-participant archives named `EPCTLnn.zip` |

**Possible change since publication (superseded).** The OSF activity log shows `EPCTL08.zip` removed on 25 March 2026. This document first concluded that the cohort might be 28. That was wrong: the OSF file listing shows all 29 archives, with `EPCTL08.zip` last modified on 30 October 2026 [V, section 11.2].

Unknown when this section was written, and answered for six participants in section 11: exact channel labels, the recording reference, whether mastoid electrodes are among the shared channels (the scoring montage suggests they were recorded [I]), the hardware filters, whether the EDF+D files contain real gaps, the staging text format, and the stages the artifact matrix covers.

Size estimate [I]: 91 channels × 1000 Hz × 2 bytes × about 7.5 h is about 4.9 GB per night and about 140 GB for 29 nights uncompressed. The archive sizes are not known. Free disk is 165 GB.

### 4.5 SleepFM-Clinical [V]

Path: `/home/ronald/research/sleepfm-clinical/`. Licence file: CC BY-NC 4.0.

| File | Size | Use here |
|---|---|---|
| `sleepfm/checkpoints/model_base/best.pt` | 19,444,020 bytes; sha256 `ffc9fc10233ebc4d0aae71abce87070db51b8bac6e4b16a5c1b4401a5f73f799` | The frozen encoder |
| `sleepfm/checkpoints/model_base/config.json` | | Architecture and channel caps |
| `sleepfm/checkpoints/model_diagnosis/`, `model_sleep_staging/` | 7.2 MB, 9.4 MB | Not used by this repository |
| `sleepfm/configs/channel_groups.json` | | Exact-label lists: BAS 517, RESP 149, EKG 52, EMG 249 |
| `sleepfm/configs/dataset_split.json` | | Lists MESA, MrOS and SHHS file paths only |
| `notebooks/demo_data/` | | Synthetic demo PSG |

The original (2024) SleepFM code is not present locally and was not examined. Nothing in this document applies to it.

### 4.6 Committed rulers and readouts [V]

| Run folder under `real-data/` | Ruler cohort | Centring | Saved NIS+ seed | Per-token psi | Notes |
|---|---|---|---|---|---|
| `stage2_cap_global_v3/` | 65 CAP nights | none | `nis_q1_seed1.pt` | 111 nights | psi is dominated by a per-recording offset |
| `stage2_cap_global_v3_nightcentred/` | 65 CAP nights | each night's mean embedding subtracted | `nis_q1_seed2.pt` | 111 nights | Has `seed_audit.*` |
| `stage2_st_global/`, `stage2_st_global_v2/`, `stage2_st_pc/` | 44 telemetry nights | none | `nis_q1_seed0.pt` | none | Pilots |

- `ruler.npz` holds `mu` (512), `C` (16 × 512), `zm` (16), `zs` (16, all equal to the PC1 SD) and `var16`, all float64.
- Each NIS+ file is a 90 kB `state_dict` for `NISPlusNN(x_dim=16, h_dim=1, hidden_dim=64)`.
- Each `psi/<record>.npz` holds `stage` and `aphase` (int8) and `psi`, `pc1`, `psi_chunk` (float32), one value per 5 s token. The first 30 and last 29 tokens of `psi` are NaN.
- The 111 nights are 44 telemetry, 65 CAP, `SC4001` and `SC4002`.
- Scored time in those files: telemetry N2 165 h and N3 53 h; CAP N2 202 h and N3 126 h. Per telemetry night the median is 446 N2 epochs and 153 N3 epochs; three telemetry nights have fewer than 20 N3 epochs.

### 4.7 Calibration outputs [V]

`simulations/` and `level2/results/` hold result tables and figures. The Level 2 signals, embeddings and per-token readouts were in `/tmp/l2`, which no longer exists.

## 5. SleepFM pipeline audit

### 5.1 What the repository implements [V]

| Step | Implementation | Symbol |
|---|---|---|
| File reading | Custom tolerant EDF reader: memory-maps data records, ignores EDF+ discontinuity information, reads each channel at its native rate | `real-data/prepare.py::EDF` |
| Channel selection | Explicit map for the five Sleep-EDFx labels; regular-expression rules for everything else; at most 10 BAS, 7 RESP, 2 EKG, 4 EMG. BAS slots are filled referential EEG first, then EOG, then other EEG, in file order | `real-data/channel_map.py::modality`, `bas_priority`, `select_channels` |
| Cropping | Cassette: 30 min before first to 30 min after last sleep epoch. Telemetry: none. CAP: from first scored epoch | `prepare.py::crop_edfx_cassette`, `load_record` |
| Filtering and resampling | If native rate > 128 Hz: 4th-order Butterworth low-pass at 64 Hz applied forward and backward. Then linear interpolation to 128 Hz. 100 Hz signals are interpolated up without filtering | `prepare.py::resample` |
| Normalisation | z-score per channel over the whole cropped record, stored float16 | `prepare.py::resample` |
| Stage labels | One code per 5 s token: W 0, N1 1, N2 2, N3 3 (S3 and S4 merged), R 4, MT 5, unscored −1 | `prepare.py::STAGE_CODE`, `EDFX_STAGE`, `CAP_STAGE` |
| Tokens | 5 s = 640 samples. Token `i` covers `[t_start + 5i, t_start + 5i + 5)` s from the EDF start | `prepare.py::TOKEN_S`, `embed.py::PATCH` |
| Per-token features | Convolutional tokenizer per channel, then attention pooling over the channels of one modality to 128-d | `embed.py::token_features` |
| Context | Positional encoding, LayerNorm and the 6-layer transformer over 60 consecutive tokens | `embed.py::contextualise` |
| Readouts | `centre`: window slid by one token, token at window index 30 kept. `chunk`: non-overlapping 60-token windows from record start | `embed.py::embed_record` |
| Output | Four 128-d blocks concatenated in the order BAS, RESP, EKG, EMG; float16; NaN where no full window exists | `embed.py::embed_record` |
| Missing modality | The block is set to 0.0 | `embed.py::embed_record` |
| Cache | `$RD_OUT/emb/<record>.npz` with `centre`, `chunk`, `stage`, `aphase`, `t_start`; logs in `$RD_OUT/log/` | `real-data/run_pipeline.py::run` |

Checkpoint and configuration: `SetTransformer(1, 640, 128, 8, 6, pooling_head=8, dropout=0.0)` in eval mode, loaded with `weights_only=False`, `module.` prefix stripped (`embed.py::load_model`). Training configuration in `config.json`: dropout 0.3, `mode: leave_one_out`, `sampling_duration: 5` (minutes), `sampling_freq: 128`.

The model receives no channel identity. Attention pooling has no positional term across channels and ends in a mean, so the output does not depend on channel order.

### 5.2 Differences from the upstream SleepFM-Clinical path [V]

Upstream means `sleepfm/preprocessing/preprocessing.py`, `sleepfm/models/dataset.py` and `sleepfm/pipeline/generate_embeddings.py` in the local clone.

| Aspect | Upstream | This repository | Consequence |
|---|---|---|---|
| Channel-to-modality mapping | Exact label match against `channel_groups.json` | Rules; none of the five Sleep-EDFx labels is in the upstream lists | Mapping is the repository's own |
| Recording lacking a modality | Not indexed at all (`dataset.py::index_file_helper`) | Embedded; missing block is zero | Zero blocks never occurred in upstream embedding generation |
| Number of channels per modality | All matching channels, padded and masked per batch | Capped at 10/7/2/4 | Same caps as `config.json` |
| Single-channel modality | `AttentionPooling.forward` returns the plain mean when the mask has width 1, which depends on batch composition | Always takes that shortcut when a record has one channel in a modality | The attention layer is skipped for telemetry EMG and for cassette RESP and EMG |
| Reader | `mne.io.read_raw_edf`, one common sampling rate | Native rate per channel | Differs for mixed-rate files |
| z-score span | Whole file | Cropped night | Differs for cassette |
| Temporal readout | Non-overlapping 5 min chunks | Sliding window, centre token; chunk readout also saved | The centre-token readout does not exist upstream |
| Device and precision | CUDA, float32, `DataParallel` | CPU, float32 inference, float16 storage | |

`real-data/README.md` states that the factorised computation matches a full forward pass on each window to within 0.002 [R]. `embed.py::reference_forward` exists for that check; no test output is committed.

### 5.3 Throughput [R]

- `real-data/README.md`: about 2 min per night per worker on 2 CPU cores; about 5 to 6 h for all 305 nights; about 4 GB of embeddings.
- `level2/README.md`: about 100 min on two CPU cores to regenerate the Level 2 signals and embeddings (124 synthetic and 24 composed records).
- Per-record timings were in `/tmp/rd/log` and are gone. Nothing has been timed on this machine and no GPU timing exists.

### 5.4 Temporal support of each value [V]

Let `τ_i = t_start + 5i` be the start of token `i`, in seconds from the EDF start.

| Quantity | Nominal timestamp | Raw-input support |
|---|---|---|
| Token `i` | `τ_i` is the token **start** | `[τ_i, τ_i + 5)` |
| Stage of token `i` | start of the token | the 30 s scoring epoch containing it |
| `centre` embedding, psi, pc1 at token `i` | `τ_i` | tokens `i−30` to `i+29`: `[τ_i − 150, τ_i + 150)` |
| `chunk` embedding at token `i` | `τ_i` | the 5 min chunk containing it: `[t_start + 300·⌊i/60⌋, + 300)` |
| Mean of the six centre tokens of a 30 s epoch starting at `T` | `T` | `[T − 150, T + 175)` |

Three further dependencies reach beyond that window:

1. Per-channel z-scoring uses the mean and SD of the whole cropped night.
2. The low-pass filter is zero-phase (`filtfilt`), so it is non-causal over a fraction of a second.
3. With `CENTER=night`, the mean embedding of the whole night is subtracted before projection.

`t_start` was stored only in the embedding files, which are gone. For Sleep-EDFx it can be recomputed: 0 s for telemetry, and from `crop_edfx_cassette` applied to the hypnogram for cassette. For CAP it depends on the scoring text file, which is not local.

## 6. Learned ruler audit

### 6.1 How a ruler is fitted [V: `real-data/run_stage2.py`]

1. Optional centring: subtract each record's mean centre embedding (`CENTER=night`).
2. PCA on all valid centre tokens of the ruler cohort; keep 16 components (`mu`, `C`).
3. Scale: subtract the cohort mean of each PC (`zm`); divide every PC by the PC1 SD (`NORM=global`, stored as `zs`).
4. Split the cohort's records 80/20 with `default_rng(0)`; draw lag-1 token pairs from the 80%.
5. NIS+ (`real-data/nis.py::train`): `nisplus` package defaults, hidden width 64, tanh output, 10 + 10 epochs, KDE inverse-density weights on a 4,000-point subsample.
6. q-scan over `{1, 2, 3, 4, 6, 8, 12, 16}` with 3 seeds; two extra seeds at q = 1.
7. Orientation: a seed's sign is +1 if the mean of its raw output over the cohort's wake tokens is positive, else −1.
8. Seed selection: the medoid, that is, the seed with the largest summed |r| to the other seeds on the 20% validation tokens. Collapsed seeds are not excluded from this step.
9. Standardisation: one pooled mean and SD of the oriented readout over the ruler cohort.

### 6.2 The two CAP rulers [V: `summary.json`, `seed_audit.*`, `research/research_summary.json`]

| Property | `stage2_cap_global_v3` | `stage2_cap_global_v3_nightcentred` |
|---|---|---|
| Nights in PCA | 65 CAP (16 no pathology, 33 NFLE, 9 insomnia, 5 narcolepsy, 2 bruxism) | same |
| PCA16 explained variance | 0.572 | 0.512 |
| Common scale `zs` | 7.008 | 6.353 |
| Saved seed; seeds agreeing with it (absolute r > 0.8) | seed 1; 4 of 5 | seed 2; 2 of 5 |
| q\* from the run summary | 1 | 8 (one q = 1 seed collapsed; the research note reports q\* = 1 on the SD-normalised curve after excluding it) |
| Pooled psi mean, SD | 0.0211, 0.3546 | −0.2312, 0.4214 |
| r(psi, PC1) on validation tokens | 0.803 | 0.063 |
| Between-night share of psi variance | 0.988 | 0.004 |
| Stage η² of psi, median per night: CAP / telemetry / cassette | 0.24 / 0.25 / 0.28 | 0.41 / 0.37 / 0.27 |
| Wake minus N3, within-night SD: CAP / telemetry / cassette | −0.26 / 0.31 / 1.12 | 1.89 / 2.00 / 1.34 |

Separate eight-seed audit of the night-centred ruler (`seed_audit.py`, run separately from the main run): one seed collapsed (range fraction 0.014); the other seven agree with |r| from 0.71 to 0.98.

### 6.3 Applying a ruler to a new recording [V: `level2/readouts.py::apply_real`]

```
e'   = e − mean(e over the night)            # night-centred ruler only
z    = ((e' − mu) · Cᵀ − zm) / zs            # 16-d, float32
psi  = (s_psi · NIS(z) − m_psi) / sd_psi
pc1  = (s_pc1 · z[0] − m_pc1) / sd_pc1
```

`level2/results/readouts_info.json` records that this reproduced the stored psi for `ST7011` and `n1` under both rulers to within 1.5e-4, and pc1 to within 3e-11 [R].

So the ruler can be applied unchanged to a new dataset. The saved artifacts are not sufficient on their own:

| Needed constant | Where it is | Gap |
|---|---|---|
| `mu`, `C`, `zm`, `zs` | `ruler.npz` | none |
| NIS+ weights | `nis_q1_seed{1,2}.pt` | Architecture arguments are only in code; `nisplus` version unrecorded |
| Orientation sign `s_psi`, `s_pc1` | Not in the run folder. Hardcoded as `REAL_SIGN` in `level2/readouts.py` (psi −1 for both rulers; pc1 −1 uncentred, +1 night-centred) | Must be carried by hand |
| Pooled mean and SD | `summary.json::pooled_readout_mean_sd` | Rounded to four decimals |
| Number of training pairs | Not in `summary.json`. Code default 50,000; the research note says 100,000 | Unrecorded |
| Other trained seeds | Not saved | Seed sensitivity needs the CAP embeddings again |
| Encoder checkpoint hash and SleepFM commit used for the 111 nights | Not recorded | Only a regression test can confirm the local checkpoint matches |
| CAP channel selection per night | Lost with `manifest.csv` | Unknown |

### 6.4 Behaviour that matters for a physiology study [R]

- Uncentred psi mostly identifies the recording. All 44 telemetry nights sit near −2.4 with a within-night SD of 0.07 (`Real-data-research-note.pdf`, section 2).
- Night-centred psi orders wake above N3 in all three datasets and is slow (median relaxation time 356 s on CAP and 161 s on telemetry at lag 5 s).
- Night-centring removes genuine between-night level differences, so it supports within-night questions only.
- psi is a tanh-bounded output. Level 1 and Level 2 show that the bound produces a negative fitted d2 regardless of the true dynamics (`level2/README.md`).
- Level 2: the frozen night-centred ruler recovered a synthetic hidden state with median |r| 0.74; the frozen uncentred ruler gave 0.11 (`level2/evidence/readouts_notes.md`). That hidden state drives a mixture of real wake and N3 tokens taken from four telemetry nights (`level2/make_sources.py`). It is evidence about a wake-to-N3 mixture, not about slow-wave topography.

## 7. Leakage and provenance

| Question | Finding | Evidence |
|---|---|---|
| Do both nights of one participant stay in one split? | Not enforced. `run_stage2.py` and `seed_audit.py` split by record. For CAP rulers each record is treated as one subject. For telemetry rulers (`TRAIN=st`) the two nights of a subject can fall on both sides | [V] `run_stage2.py` lines 86 to 89 |
| Does dimensionality reduction use evaluation data? | Yes, within the ruler cohort. PCA, `zm`, `zs`, the wake orientation and the pooled standardisation use all 65 CAP nights, including the 13 NIS+ validation nights. Telemetry and cassette nights are not used in fitting either CAP ruler | [V] `run_stage2.py` lines 63 to 72, 140 to 144, 175 to 176 |
| Is any step per-recording and therefore transductive on a new recording? | Yes: the per-channel z-score and, for the night-centred ruler, the night-mean subtraction. Both are label-free and use only that recording | [V] `prepare.py::resample`, `run_stage2.py::_load` |
| Was a ruler selected using the intended physiological target? | No slow-wave quantity exists anywhere in the repository. Design choices were made using stage labels, cross-seed stability, cross-dataset stage ordering and effective information. Temazepam contrasts were examined on every ruler variant | [V] `STAGE2_PILOT.md`, `seed_audit.py`; [R] research note |
| Do contextual windows cross split boundaries? | Not across records: windows are built inside one record. Within a record every window overlaps its neighbours, and lag-1 training pairs share 59 of 60 context tokens | [V] `embed.py::embed_record` |
| What does the nominal timestamp mark? | The **start** of a 5 s token whose raw support is centred on that start (section 5.4) | [V] |

Dataset exposure to date:

| Cohort | Used for | Exposure level |
|---|---|---|
| CAP, 65 nights | PCA and NIS+ fitting, seed audit, A-phase and diagnosis analyses | Ruler-fitting data |
| Sleep-EDFx telemetry, 44 nights | Pilot rulers; choice of PC scaling and EI normalisation; motivation for night-centring; temazepam tests on every ruler; four nights are the Level 2 token sources | Fully exposed for development; never in a CAP-ruler fit |
| Sleep-EDFx cassette, `SC4001`, `SC4002` | Projected onto the CAP rulers; `SC4001` header-inspected | Lightly exposed |
| Sleep-EDFx cassette, other 151 nights | Never embedded | Unexposed to this pipeline |
| ANPHY-Sleep | Nothing | Unexposed |
| SleepFM pretraining | Cannot be established locally. The local split file lists MESA, MrOS and SHHS only; the upstream README describes about 65,000 participants from several cohorts | Unknown for every cohort above |

Terminology that follows from this:

- The 13 CAP validation nights were held out from NIS+ training only. They were not held out from PCA or scaling.
- Telemetry and cassette projections are "frozen-ruler transfer". The parameters were fitted elsewhere, but the ruler's design was chosen while looking at telemetry.
- No existing analysis in the repository is held out at the participant level in the sense the physiology plan requires.

## 8. Verified reusable components

| Component | Path | Reusable for | Caveat |
|---|---|---|---|
| Strict Sleep-EDF pairing, header parsing, annotation checks | `src/data/sleep_edf.py` | Gate 0 file audits on Sleep-EDFx | Sleep-EDF naming only; the inspection script rejects EDF+D |
| Tolerant EDF reader and SleepFM preprocessing | `real-data/prepare.py` | Branch A on any contiguous EDF | Ignores EDF+D gaps; no re-referencing; stage parsers exist for Sleep-EDFx and CAP only |
| Channel mapping | `real-data/channel_map.py` | Sleep-EDFx as is | Its EEG rule matches a letter followed by a digit (`F3`, `C4`) and misses 10–10 labels such as `FC1`, `CP2`, `AF3`, `POz`. With 83 channels the first ten in file order would be taken. ANPHY needs an explicit list |
| Frozen encoder wrapper | `real-data/embed.py` | Branch A | Needs torch, einops, loguru; set `SLEEPFM_DIR` to the local clone |
| Local-file loading pattern | `level2/make_sources.py::pools` | Shows `load_record` used on local telemetry files | `run_pipeline.py::run` itself downloads from S3 and deletes the EDF |
| Ruler application | `level2/readouts.py::apply_real`, `real_ruler` | Frozen psi and PC1 on new embeddings | Signs hardcoded; returns `z` (PCA16) as well |
| Ridge with leave-one-record-out penalty choice | `level2/readouts.py::ridge_fit` and the loop around it | Pattern for the multidimensional readout | Written inline, not as a function with tests |
| Stage statistics, η², Benjamini–Hochberg | `real-data/research_stage2.py`, `seed_audit.py::stage_stats` | Descriptive checks | Script-level code |
| Clock-artefact check | `real-data/reduce.py::phase_r2` | Confirms the centre readout has no 5 min periodicity | |
| Kramers–Moyal fits | `real-data/km_real.py` | Not needed for the physiology study | Calibration manuscript |

Not present anywhere in the repository: slow-wave detection, spectral power, artifact detection, electrode geometry, re-referencing, cross-validated regression utilities, permutation or bootstrap utilities.

## 9. Missing resources

| Missing | Blocks | To obtain |
|---|---|---|
| ANPHY-Sleep recordings, staging, artifact matrix, electrode positions | Every spatial target and Gates 0 to 2 as designed | Download from OSF (open, CC0). Superseded in part: shared files and 6 of 29 participants are local; the other 23 archives total 70.5 GB (section 11) |
| A reader for the ANPHY artifact matrices (MATLAB v7.3) | Comparison with the dataset's artifact flags | Add `h5py` through uv |
| A runnable environment for the encoder and ruler | Branch A on any dataset | Add torch, pandas, nisplus, einops, loguru through uv and pin versions |
| 512-d embeddings and PCA16 series for any night | The multidimensional readout; regression test of psi | Re-extract; telemetry can be done from local files |
| CAP raw data or CAP embeddings | NIS+ seed sensitivity on the CAP ruler; any re-fit of the CAP ruler | Download CAP from PhysioNet and re-embed 65 nights |
| Ruler sidecar constants (sign, unrounded pooled statistics, versions) | Reproducible transfer without reading `level2/` source | Write a sidecar file; does not alter existing artifacts |
| `SC4262` hypnogram | One cassette night | One small file from PhysioNet |
| Persistent cache location | Anything that takes hours to regenerate | A directory outside `/tmp` |
| Physiology feature code | Branch B | New code |
| Local manuscript files for the calibration paper | Cross-checking titles and claims | Not in this checkout |

## 10. What local data can and cannot support while ANPHY is absent

Written before the partial download. With six development participants local, Branch B development (Gate 1 work) is no longer blocked by data; it is blocked by the open decisions on reference and channels.

Can be done with what is on disk, once the environment is in place:

1. Re-extract telemetry embeddings from local files and test that psi matches the 44 committed telemetry series under both CAP rulers. This is the only available check that the local checkpoint, code and library versions reproduce the published readouts.
2. Build and test timestamp and support bookkeeping for Branch A.
3. Build and unit-test the slow-wave detector on synthetic signals and on the two Sleep-EDFx derivations.
4. Rehearse the analysis table, the nested models and the nulls on Sleep-EDFx with non-spatial targets.

Blocked without ANPHY:

- The primary target (spatial participation), regional power, spatial weights, valid-electrode rules and every high-density claim.
- Gate 1 reliability estimates for the real target and Gate 2.

Substituting Sleep-EDFx for ANPHY would change the study into a two-derivation, non-spatial one. The research plan treats that as a separate fallback with its own, narrower claims.

## 11. ANPHY-Sleep after a partial download (added 14 December 2026)

Full detail, tables and the list of commands are in `physiology/results/gate0/gate0_partial_report.md`. Evidence files are in the same folder. This section states the facts only.

### 11.1 What was run

1. One request to the public OSF API for the file listing of node `r26fh` (`physiology/osf_listing.py`).
2. A seeded ordering of the 29 identifiers, written to `physiology/results/gate0/split.json` at 16:16:35 UTC on 13 December, before any participant file was downloaded (`physiology/make_split.py`).
3. Download of five shared files and the six development archives to `/home/ronald/research/data/osf.io/r26fh/`, 18.2 GB of archives, each verified by size and SHA-256 against the OSF listing and set read-only (`physiology/fetch.py`). Extraction beside the archives. 47.8 GB on disk in total. Nothing was uploaded.
4. A header, timeline, staging and signal spot-check audit of the six (`physiology/audit_anphy.py`, using the new `src/data/edf_segments.py`). Signal reading: the annotation signal, 20 windows of 30 s per night for every signal, and two whole-night EEG channels per participant.
5. The same stage-alignment scan on Fpz-Cz of the 44 local Sleep-EDFx telemetry nights, as a calibration (`physiology/alignment_calibration.py`).
6. The test suite: 79 passed, of which 72 existed before and 7 are new (`tests/test_edf_segments.py`).

Not run in that pass: any package installation, any embedding extraction, any slow-wave detection (for what followed, see 11.7). No evaluation participant's archive was downloaded. The participant table, which lists sex, age and sleep-stage minutes for all 29, was read. Nothing was committed.

### 11.2 OSF storage [V]

34 files: 29 participant archives of 2.48 to 3.95 GB (88.7 GB in total) and `Readme.txt`, `Code.zip`, `Details information for healthy subjects.csv`, `Co-registered average positions.pos`, `Artifact matrix.zip`. One archive is named `EPCTL01-2025.zip`.

### 11.3 The six development recordings [V unless marked]

Participants: EPCTL14, EPCTL03, EPCTL10, EPCTL21, EPCTL27, EPCTL09.

| Property | Found |
|---|---|
| Layout | One folder per participant with `<id>.edf` (4.3 to 5.3 GB) and `<id>.txt` |
| Format | EDF+C, 1 s data records, one contiguous segment, 6.4 to 7.9 h. File size equals the header-implied size. Exporter field `AnyWave_EDF+_exporter` |
| Signals | 94: 83 EEG (uV, ±8000); `ChEMG1`, `ChEMG2`, `RLEG-`, `RLEG+`, `LLEG-`, `LLEG+`, `EOG2`, `EOG1` (unit field `?`, ±10000); `ECG2`, `ECG1` (uV); `EDF Annotations`. All data signals at 1000 Hz |
| Labels | Same set and order in all six after removing case and a `-Ref` suffix that EPCTL21 carries on 72 EEG labels. `CP5` is stored at index 92. No `A1`, `A2`, `M1` or `M2` |
| Header filter text | Empty for every signal |
| Header dates | 20 or 21 December 2023 in all six; not plausible as recording dates [I] |
| Stored reference | C3 and C4 correlate at −0.998 to −0.999 and the SD of their sum is 5 to 7% of the SD of C3. Consistent with a recording reference of (C3 + C4)/2 [I]. Every file has an `A1+A2 OFF` annotation at 0.753 s |
| 60 Hz | Share of variance within 59–61 Hz below 2% in all six for 26 channels (the clinical 10–20 set, F9, F10, T9, T10, P9, P10, SO1, SO2, Zy2); median of 10% or more for 54 channels, including TP9 and TP10 (6 to 53%). After `prepare.resample` the median EEG share is 4 to 50% across participants. Chin difference: 1 to 82% |
| Gross faults | No EEG channel flat or railed in any spot window |
| Peripheral pairs | The two electrodes of each leg correlate at 0.82 to 0.9995, so each is unipolar |
| Reader check | The new reader and MNE agree to 1e-12 µV on the stretch compared |

### 11.4 Staging [V]

- Tab-separated text with CRLF: label, onset in seconds, duration 30. Onsets on a 30 s grid from 0. Labels `W`, `N1`, `N2`, `N3`, `R`, and `L` for the unscored stretches at both ends.
- N1, N2, N3 and R minutes equal the participant table for all six. Total recording time differs by 0.5 min for EPCTL21.
- The staging file ends from 8 s before to 27 s after the end of the EDF.
- N3 in the six: 51.5 to 107.5 min. In the participant table for all 29 [P]: 48.6 to 108.0 min.
- Alignment scan (η² of 0.5–4 Hz power by stage against a shift of the staging): best shifts +10 to +35 s in all six; −30 s is worse than 0 in all six; 0 and +30 s are each better in three. On 44 Sleep-EDFx telemetry nights with a known zero offset the same scan gave a median of −5 s, with 6 of 44 at +10 s or more. The offset is therefore known only to within about one epoch.

### 11.5 Positions and artifact matrices [V]

- Positions file: 83 labels with three coordinates, old-style T3, T4, T5, T6; all match EDF labels after case folding. P9 lies 2.7 cm from TP9 and P10 3.8 cm from TP10.
- Artifact matrices: one MATLAB v7.3 file per participant, with inconsistent file names. Unreadable in the current environment (no `h5py`). Their content has not been seen.

### 11.6 Corrections to earlier sections

| Earlier statement | Correction |
|---|---|
| 4.4: the cohort may be 28 | 29 archives are on OSF |
| 4.4: format EDF+D | EDF+C and contiguous in the six inspected |
| 4.4: 4 EOG, 3 EMG, 1 ECG | 2 EOG, 2 chin and 4 leg electrodes, 2 ECG |
| 4.4: mastoid electrodes probably recorded | None is stored |
| 4.4: participant table is an xlsx file | A csv file on OSF |
| 4.4: about 140 GB uncompressed, archive size unknown | Archives 88.7 GB; the six extracted recordings are 29.5 GB, which extrapolates to about 143 GB for 29 [I] |
| 8: `real-data/prepare.py` ignores EDF+D gaps | Still true of the code; not a problem for the six files inspected |

### 11.7 After the packages were installed (added 14 December 2026, second pass)

Detail in the Gate 0 report, sections 3.9 to 3.11.

1. **Environment** [V]. `uv add torch einops loguru pandas nisplus h5py`: torch 2.15.0 (default wheel, CUDA-capable, run on CPU), einops 0.8.2, loguru 0.8.0, pandas 3.1.2, nisplus 0.1.0, h5py 3.16.0. Versions already present did not change. `pyproject.toml` and `uv.lock` are modified and uncommitted. Section 2.3's statement that the encoder and ruler cannot be imported no longer holds.
2. **Checkpoint and encoder** [V]. The base checkpoint loads strictly. A full SleepFM forward pass equals the repository's sliding readout to within float16 resolution on four windows of ST7011.
3. **Telemetry regression** [V]. Embeddings of the 44 telemetry nights re-extracted from local files, passed through both CAP rulers, match the committed `psi`, `pc1` and `psi_chunk` series: same token counts, stages and missing pattern; largest absolute difference 2.6e-4. Median 17 s per night on 8 CPU threads. The signs recorded in `level2/readouts.py::REAL_SIGN` are confirmed by this.
4. **Artifact matrices** [V, six development participants]. 83 channels by epochs plus a stage vector. Inside the scored night a zero means artifact; all `L` epochs are zero. The stage vector swaps the wake and REM codes in EPCTL10. No channel labels; column order not established.
5. **Branch A on the six development nights** [V, descriptive]. Night-centred ruler: stage η² of ψ 0.34 to 0.38 (median over participants) under five front ends, against 0.41 on CAP and 0.37 on telemetry (section 6.2); wake highest in all six. Uncentred ruler: ψ near −2.25 in every stage. ψ is insensitive to the reference site (r 0.96 to 0.99) and sensitive to a 60 Hz notch (r 0.87 to 0.91). Median 37 s per night.
6. **SleepFM preprocessing** [V]. `sleepfm/preprocessing/preprocessing.py` contains a low-pass, resampling and standardization, and no notch filter.
7. **Cache** [V]. `/home/ronald/research/cache/physiology/`, 0.8 GB: `emb/` for telemetry, `anphy/<variant>/emb/` for the development nights.
8. Tests: 96 passed, of which 72 existed before this work.

