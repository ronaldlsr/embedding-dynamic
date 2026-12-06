# Simulations: Kramers–Moyal calibration (Level 1)

Python 3.14, numpy 2.5, scipy 1.18, pandas 3.1, matplotlib 3.11. The encoder check also needs torch (CPU). The note builder needs reportlab 5.1. Keep the folder layout: scripts import each other by relative path.

| Folder or file | Contents | Run |
|---|---|---|
| ou-benchmark/ | Step 0: Ornstein–Uhlenbeck recovery (seeds 4100–4131) | see OU-recovery-report.md |
| diffusion-suite/ | Step 0b: double well, state-dependent noise, jump-diffusion, nulls (seeds 5100–5131); direct observation | `python run_suite.py` (about 4 min), `python make_liu_figs.py` |
| observation-maps/ | Step 0c: observation maps, 64-d lifts with PCA, transition-matrix timescale | `python run_maps.py` (about 6 min), `python make_map_figs.py` |
| observation-maps/trend_check.py | Does the ordering across true noise levels survive the maps (S1, 5 maps) | `python trend_check.py` |
| observation-maps/encoder_check.py | 1-D bottleneck MLP autoencoder vs PC1 on the lifts, 5 initialisation seeds | `python encoder_check.py` (about 15 min on 2 cores) |
| observation-maps/trend_check2.py | Step 0e: trend check on S2 (d2 = 0, 0.1, 0.2) and S3 (jump rate 0.025, 0.05, 0.1), 5 maps | `python trend_check2.py` (about 5 min) |
| observation-maps/encoder_check2.py | Step 0e: encoder variants (MLP autoencoder with 1-, 3-, 6-frame input, slowness penalty, linear autoencoder, PC1), 5 initialisations, plus OU references | `python encoder_check2.py` (about 1.5 h on 2 cores); or split, e.g. `python encoder_check2.py 1 PNL` and `python encoder_check2.py 1 PNUI2`, then `python encoder_check2.py merge` |
| observation-maps/calibration.py | Step 0e: OU null-reference and known-anchor calibration for the maps and the frozen encoders | `python calibration.py` (after the two scripts above) |
| observation-maps/make_part4_figs.py | Figures 11–13 | `python make_part4_figs.py` |
| Level-1-combined-summary.csv | Medians from steps 0, 0b and 0c | |
| build_note.py, Research-update-note.pdf | Note builder and the note (steps 0 to 0e) | |

The trend and encoder checks are Part 3 and Figures 9 and 10 of the note; make_trend_fig.py draws Figure 10 and make_encoder_diagram.py draws Figure 9 (the autoencoder structure).

## Encoder check, S1 with true noise D = 0.0833, 0.125, 0.25 (barrier/D = 3, 2, 1; exact slowest timescale 49.7, 17.6, 5.3)

Median over 16 seeds, then over 5 autoencoder initialisations (min to max across initialisations in brackets). Single-frame input, encoder trained once on pooled frames and frozen; output sign and scale fixed from the latent.

| Lift | Readout | barrier/D | slowest timescale (lag 2.4) | d2 (truth 0) |
|---|---|---|---|---|
| tanh lift | PC1 | 2.9, 1.7, 0.7 | 35.1, 15.7, 5.2 | -0.06, -0.09, -0.16 |
| tanh lift | autoencoder | 6.2 (5.9–6.7), 3.8 (3.7–3.9), 1.8 (1.7–1.9) | 35.1, 15.7, 5.2 (spread under 0.5%) | +0.11 to +0.15 |
| strong nuisance | PC1 | no double well | 0.66 (follows the nuisance) | 0.01 |
| strong nuisance | autoencoder, 5 initialisations | no double well in any | timescale 16.7, 11.3, 16.0, 0.66, 11.4 at D = 0.0833; correlation with latent 0.01 to 0.31 | -0.3 to +5.2 |

Raw data: observation-maps/encoder_check.csv (per seed) and encoder_check_medians.csv.

## Part 4 (step 0e) in brief

- Trend on S2 and S3: fitted d2 rose with the true d2 under all five maps (tanh(x) kept it negative at every level). The S3 threshold flag rate did not follow the jump rate even under direct observation (0.12, 0.11, 0.12 per unit). The timescale fell with the jump rate under every map.
- Encoder variants on S1: with strong fast nuisance, 0 of 5 single-frame autoencoders found the latent, while 5 of 5 did with 3- or 6-frame input or with the slowness penalty. On the tanh lift, barrier/D ranged from 0.4 to 1.9 times the truth across variants, and the timescale agreed within 2%.
- Calibration: treating one level as known cut the median error of barrier/D from a factor of 1.6 to 8% across maps and from 26% to 9% within frozen encoders. An OU null reference fixed S2 but failed for the double well and for jumps.

Raw data: trend_check2.csv, latent_var.json, encoder_check2.csv (and the per-part files encoder_check2_PN*.csv), encoder_check2_medians.csv, calibration_refs.csv, calibration.csv, calibration_summary.csv.
