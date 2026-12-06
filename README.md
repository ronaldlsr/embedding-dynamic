# embedding-dynamic

Code and result tables for calibrating dynamical readouts (Kramers–Moyal coefficients, jumps, transition-operator timescales) of learned sleep representations.

| Folder | Content |
|---|---|
| `simulations/` | Level 1: simulators with known dynamics, direct observation, hand-written observation maps, small trained encoders, calibration |
| `real-data/` | Replication of the SleepFM-Clinical, PCA16 and NIS+ pipeline on 111 public nights (Sleep-EDFx telemetry, CAP) |
| `level2/` | Level 2: known hidden states passed through the frozen SleepFM-Clinical encoder and the real-data rulers |

Each folder has its own README with the run order and main results. Recordings, embeddings and per-token readouts are not stored here; the scripts regenerate them from public data and the released encoder.
