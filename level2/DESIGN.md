# Level 2 calibration: design

Level 1 passed a known hidden state through hand-written observation maps. Level 2 passes it through the real chain:
known hidden state → multichannel signal → frozen SleepFM-Clinical encoder → 512-d embedding → rulers → Kramers–Moyal and transition-operator readouts.

## Scope and limits

- The encoder is not retrained (CPU only). The proposal's Level 2 trains an encoder family on the synthetic signals; here the released SleepFM-Clinical base model is used frozen.
- Signals are not synthesised from a generative model. They are mixed from real wake and N3 tokens of four Sleep-EDFx telemetry placebo nights that are already in the 111-night set.
- The hidden state is one-dimensional and enters every channel the same way.

## Generator (`make_sources.py`, `make_corpus.py`)

- Source nights: ST7011, ST7022, ST7041, ST7052 (placebo). Preprocessing as in `real-data/prepare.py` (128 Hz, z-score per channel). Channels: EEG Fpz-Cz, EOG, EEG Pz-Oz (BAS), submental EMG. RESP and EKG absent (zero embedding blocks, as in telemetry nights).
- Pools: 5-s tokens scored wake (W) and N3 (D); top 2% RMS dropped; each pool scaled to unit RMS per channel.
- Hidden state x: Level 1 simulators (`diffusion-suite/run_suite.py`), one value per token, 0.02 time units per token (1 time unit = 250 s). Record = 6,000 tokens (8.33 h, 120 time units). For S1 the slowest timescale is 17.6 units (4,400 s), so one record spans about 7 of them and within-record variance is below the stationary value; pooled fits over the 8 evaluation records span about 55.
- Mixing: w = 1/(1 + exp(−1.5 x)); token = cos(πw/2)·W_i + sin(πw/2)·D_j, with i and j drawn at random per token and shared across channels; z-score per channel over the record.
- Random draws carry no temporal order, so all temporal dependence in the signal comes from x.
- Each record uses one source night (record index mod 4), which gives a between-record offset as in real data.

## Corpus (`manifest.csv`, 124 records)

| Group | Hidden state | Records | Purpose |
|---|---|---|---|
| S1 | double well, D = 0.125 | 12 | base system |
| N0 | OU, D = 0.5 | 12 | single-well null |
| S2 | multiplicative noise, d2 = 0.1 | 12 | state-dependent noise |
| S3 | double well + jumps, rate 0.05, SD 0.8 | 12 | jumps |
| N0m | OU with the S1 variance | 8 | matched reference for calibration |
| IID | S1 values in random order | 8 | no-dependence null |
| CONST | x = 0 | 4 | no-state null |
| S1lo, S1hi | D = 0.0833, 0.25 | 8 + 8 | known anchor and trend |
| S2lo, S2hi | d2 = 0, 0.2 | 8 + 8 | trend |
| S3lo, S3hi | rate 0.025, 0.1 | 8 + 8 | trend |
| S1fast | S1 at 0.1 time units per token (1 unit = 50 s) | 8 | faster dynamics against the 5-min context: slowest timescale 880 s (4,400 s in S1), within-well relaxation 25 s (125 s in S1) |

Composed without new encoding (BAS and EMG are encoded separately):

- One-modality: BAS block from an S1 record, EMG block from a CONST record (and the reverse).
- No shared driver: BAS block from one S1 record, EMG block from another S1 record.

## Data format

`/tmp/l2/emb/<record>.npz`: `centre` (6000, 512) float16, blocks BAS 0–127, RESP 128–255 (zero), EKG 256–383 (zero), EMG 384–511; `x` (6000,) float32; `jumps` (5999,) int32 (true jumps between token t and t+1). `manifest.csv` gives group, seed, source, system parameters, dt per token.

## Readouts

| Name | Definition |
|---|---|
| truth | x itself (direct observation; Level 1 baseline at the same record length) |
| oracle | ridge regression of the embedding on x, trained on held-out S1/N0 records |
| pc1_syn | PC1 of a 16-component PCA fitted on the synthetic corpus, uncentred and record-centred |
| psi_syn | NIS+ q = 1 on the synthetic PCA16 (seeds, q-scan) |
| psi_real | frozen real-data rulers applied unchanged: `stage2_cap_global_v3` and `stage2_cap_global_v3_nightcentred` |
| pc1_real | PC1 of the real-data ruler's PCA16 |

## Evaluation

- Fidelity: |corr| with x per record and pooled; share of between-record variance.
- KM at lags 1, 2, 4, 6 tokens: drift cubic, barrier, D, d2 sign, relaxation time and its growth with lag, |z| > 3 flags against true jumps.
- Transition-operator timescale (`run_maps.msm_t2`) against the exact value (`exact_t2`).
- Classification against truth: single well vs double well, additive vs multiplicative, jumps vs none; ratios to the direct baseline; nulls.
- Calibration as in Level 1: OU reference with matched variance through the same chain; known anchor (S1 D levels).
