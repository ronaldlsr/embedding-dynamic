# Real-data pipeline: SleepFM embeddings of Sleep-EDFx and CAP SleepDB

This folder rebuilds the front end of the pipeline in Liu et al. ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.11.25.26368940v1.full)) on the two public PhysioNet datasets they used: [Sleep-EDFx](https://physionet.org/content/sleep-edfx/1.0.0/) and [CAP Sleep Database](https://physionet.org/content/capslpdb/1.0.0/). It ends at the shared 16-PC state. The NIS+ bottleneck and Kramers–Moyal steps come next.

## Data

| Dataset | Records | Signals used | Notes |
|---|---|---|---|
| Sleep-EDFx cassette (SC) | 153 nights, 78 healthy subjects, 25–101 y | EEG Fpz-Cz, Pz-Oz, EOG (100 Hz); oro-nasal airflow and submental EMG (1 Hz) | Records span about 22 h; cropped to 30 min before first sleep to 30 min after last. No ECG |
| Sleep-EDFx telemetry (ST) | 44 nights, 22 subjects with mild difficulty falling asleep | EEG Fpz-Cz, Pz-Oz, EOG, submental EMG (100 Hz) | Temazepam vs placebo crossover (`subjects.csv`). No ECG or respiration |
| CAP SleepDB | 108 nights: 16 without pathology, 40 NFLE, 22 RBD, 10 PLM, 9 insomnia, 5 narcolepsy, 4 SDB, 2 bruxism | EEG, EOG, chin and leg EMG, ECG, airflow, effort, SpO2 (1–512 Hz) | CAP A-phases (A1–A3) stored per token |

## Pipeline

1. `channel_map.py`: maps labels to BAS (EEG + EOG), RESP, EKG and EMG. The SleepFM channel lists do not contain the Sleep-EDFx labels and most CAP labels, so the mapping is by rule. At most 10, 7, 2 and 4 channels per modality, as in the model config.
2. `prepare.py`: a small tolerant EDF reader (several CAP files fail strict checks on file size or digital range; truncated files are read up to their last full record), then SleepFM preprocessing. 4th-order Butterworth low-pass at 64 Hz above 128 Hz, linear interpolation to 128 Hz, z-score per channel over the cropped night, float16. Stages per 5-s token (S3 and S4 merged into N3).
3. `embed.py`: SleepFM-Clinical base model, frozen. Each 5-s token goes through the tokenizer and channel pooling once; the 6-layer transformer then runs on every 60-token window at 5-s stride and keeps the centre token (index 30). This is the same as running the full model on each window (checked: maximum difference 0.002, float16 rounding). The non-overlapping 5-min readout (`chunk`) is also saved, for the clock-artefact check. A missing modality is zero in embedding space, as in Liu et al.
4. `run_pipeline.py`: streams one record at a time from PhysioNet's open S3 mirror, saves `emb/<record>.npz` and deletes the raw EDF. Resumable.
5. `reduce.py`: shared PCA over all centre embeddings, 16 PCs per record, clock-artefact R² and PC1 variance by stage.
6. `metadata.py`: `subjects.csv` with age, sex, temazepam/placebo condition and CAP diagnosis group.
7. `pilot_telemetry.py`: first look at the 44 telemetry nights (PCA on these nights only), written to `pilot_telemetry.csv` and `pilot_telemetry.json`.
8. `nis.py`: NIS+ training and EI on the 16-PC state, using the `nisplus` package (`pip install nisplus`). KDE weights use a 4,000-point reference subsample.
9. `km_real.py`: per-night Kramers-Moyal fits with Liu et al.'s bins and thresholds, plus jumps, potentials, density closure and NAW.
10. `run_stage2.py`: PCA16, NIS+ q-scan, 1-D psi, KM on psi, PC1 and chunk psi at lags 1, 2, 4 and 6, and temazepam-placebo tests. `TRAIN` selects the ruler cohort (st, cap, sc, all) and `NORM` the PC scaling (global or pc). `CENTER=night` subtracts each night's mean embedding before PCA (night-centred ruler).
11. `nis_identifiability.py`: cross-seed stability of the q = 1 coordinate under the two scalings.

12. `research_stage2.py <run_dir>`: temazepam tests by ruler, CAP diagnosis groups, jump enrichment at stage changes and A-phases, and between/within-night variance, written to `<run_dir>/research/`.
13. `seed_audit.py <run_dir>`: 8-seed agreement check of the q = 1 coordinate.
14. `make_figures_realdata.py` and `build_note_realdata.py`: figures in `figures/` and `Real-data-research-note.pdf`.

Stage 2 pilot results are in `STAGE2_PILOT.md`. The research run on the 111 nights available (CAP ruler, uncentred and night-centred) is written up in `Real-data-research-note.pdf`.

## First look: 44 telemetry nights

- 16, 32 and 128 PCs explain 69%, 83% and 99% of the embedding variance (Liu et al.: 60.4%, 76.3%, 95.5%).
- Clock artefact: token position within the 5-min chunk explains a median 13.4% of the variance of the 16 PCs with non-overlapping chunks and 0.6% with the sliding centre token.
- PC1 variance by stage (median per night): W 14.7, N1 11.7, R 6.6, N2 6.1, N3 3.9.
- Temazepam minus placebo, paired over 22 subjects: wake after sleep onset -6 min (16 of 22 lower, Wilcoxon p = 0.03); PC1 mean in N2 -1.6 (18 of 22 lower, p = 0.001) and in N3 -1.5 (17 of 21, p = 0.002); PC1 variance in sleep not different (p = 0.54).

PC1 is not yet the NIS+ order parameter, so these numbers only check that the embeddings carry stage and drug structure.

```bash
bash setup.sh && export SLEEPFM_DIR=/tmp/sleepfm-clinical/sleepfm
python run_pipeline.py list
THREADS=1 python run_pipeline.py run 0 2 &   # two workers on 2 cores
THREADS=1 python run_pipeline.py run 1 2 &
python run_pipeline.py manifest
python reduce.py fit && python reduce.py project && python reduce.py check
```

Speed on 2 CPU cores: about 2 min per night per worker, about 5–6 h for all 305 nights. The embeddings take about 4 GB (float16, centre and chunk) and are not stored in the repository.

## Choices that differ from, or are not fixed by, Liu et al.

- Window placement. Liu et al. describe each token as encoded "alongside its preceding 5 min receptive context" and also keep "only the centre token" of a sliding window. We use the centre-token reading (tokens t-30 to t+29) and leave the causal version as a variant.
- Channel mapping and the Sleep-EDFx crop are ours. The SC airflow and chin EMG are 1-Hz envelopes, not raw signals, so those modalities are out of distribution for SleepFM.
- PCA is fitted once across all three datasets; Liu et al. fit it on their primary hospital cohort.
- NIS+ settings (architecture, PC scaling, epochs) are not given by Liu et al. We use the `nisplus` defaults and a common PC scale, because per-PC z-scoring made the 1-D coordinate unstable across seeds.

SleepFM-Clinical code and weights are under CC BY-NC 4.0 and are fetched by `setup.sh`, not redistributed here.
