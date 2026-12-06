# Level 2 calibration through the frozen encoder

A known hidden state is mixed into multichannel signals, encoded by the released SleepFM-Clinical model without retraining, and read out with the same rulers and estimators used on the 111 real nights. Design and limits are in `DESIGN.md`.

## Run order

| Step | Script | Output |
|---|---|---|
| 1 | `make_sources.py` | wake and N3 token pools from four Sleep-EDFx telemetry placebo nights |
| 2 | `make_corpus.py` | 124 synthetic records and embeddings (`manifest.csv`) |
| 3 | `compose.py` | 24 composed records: one modality only, no shared driver (`manifest_composed.csv`) |
| 4 | `readouts.py`, `readout_diagnostics.py` | oracle, PC1 and ψ readouts; fidelity tables |
| 5 | `evaluate.py` | drift, noise, jump, timescale, trend and calibration tables |
| 6 | `mechanism_check.py` | surrogate test of the lag growth and the sign of d2 |
| 7 | `make_figures_level2.py` | four figures in `figures/` |

Signals, embeddings and per-token readouts (about 1 GB) are not stored here. Steps 1–3 regenerate them from the public recordings and the released encoder (about 100 minutes on two CPU cores).

## Main results (medians over 8 evaluation records per group)

| Question | Result |
|---|---|
| Does the encoder carry the state? | Ridge readout of the embedding: r = 0.92 with the hidden state |
| Do label-free readouts find it? | PC1: 0.04–0.05 in all four variants. NIS+ on record-centred data: 0.80. Frozen night-centred real ruler, no refitting: 0.74. Frozen uncentred real ruler: 0.11 |
| Between-record offsets | 93.6% of the variance of uncentred synthetic ψ lies between records (98.8% on real nights) |
| Double well | True state: 8/8 records, barrier/D 2.04 (exact 2). Ridge readout: 7/8 at 0.63, and 3/8 false calls on single-well records. Night-centred real ψ: 1/8 |
| Sign of d2 | Night-centred real ψ: negative in 8/8 records of every dynamic group, including true d2 > 0, and in 7/8 records with no temporal dependence |
| Relaxation time against lag | Lag-6 to lag-1 ratio 4.2–4.5 in all 14 groups through the real ruler; 0.8–1.1 for the true state |
| Jumps | Hit rate 0 for every encoder readout except one that flagged 61% of increments |
| Transition-operator timescale, lag 150 s | Ridge readout 0.79 of exact (double well), 1.74 times exact (single well); night-centred real ψ 0.20 and 0.89 |
| Ordering across true levels | Kept only by the uncentred true state |
| Calibration | OU reference: barrier/D 1.04 against exact 2; known anchor does not restore ordering |
| Per-record centring alone | Cuts barrier/D of the true state from 2.04 to 0.73 on 8.33-h records |
| Mechanism | Noise with the autocorrelation of the readout residual reproduces the lag growth; a bounded output reproduces negative d2 |

## Folders

- `results/`: all tables behind the numbers above (`km_records.csv` has one row per record, readout, estimator and lag)
- `figures/`: four figures and `captions.md`
- `evidence/`: generator audit, readout notes, evaluation notes, number audit (116 items)

## Limits

- The encoder was not retrained and is one encoder; the proposal's Level 2 trains an encoder family on synthetic signals.
- Signals are mixtures of real wake and N3 tokens from four nights, not a generative model. Respiratory and cardiac blocks are zero.
- The hidden state is one-dimensional. Eight records per group.
- The surrogate shows what is sufficient for the two signatures. It does not show what produces them on real nights.
