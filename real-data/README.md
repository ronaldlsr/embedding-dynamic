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
2. `prepare.py`: SleepFM preprocessing. 4th-order Butterworth low-pass at 64 Hz above 128 Hz, linear interpolation to 128 Hz, z-score per channel over the cropped night, float16. Stages per 5-s token (S3 and S4 merged into N3).
3. `embed.py`: SleepFM-Clinical base model, frozen. Each 5-s token goes through the tokenizer and channel pooling once; the 6-layer transformer then runs on every 60-token window at 5-s stride and keeps the centre token (index 30). This is the same as running the full model on each window (checked: maximum difference 0.002, float16 rounding). The non-overlapping 5-min readout (`chunk`) is also saved, for the clock-artefact check. A missing modality is zero in embedding space, as in Liu et al.
4. `run_pipeline.py`: streams one record at a time from PhysioNet's open S3 mirror, saves `emb/<record>.npz` and deletes the raw EDF. Resumable.
5. `reduce.py`: shared PCA over all centre embeddings, 16 PCs per record, clock-artefact R² and PC1 variance by stage.
6. `metadata.py`: `subjects.csv` with age, sex, temazepam/placebo condition and CAP diagnosis group.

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

SleepFM-Clinical code and weights are under CC BY-NC 4.0 and are fetched by `setup.sh`, not redistributed here.
