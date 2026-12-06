# Level 2 readouts: notes

Script: `level2/readouts.py` (run with THREADS=2 after encoding finished; log in /tmp/l2/readouts.log). Outputs: /tmp/l2/readouts/<record>.npz (148 records), `results/fidelity.csv`, `results/readouts.csv`, `results/readout_summary.csv`, `results/nis_qscan_syn.csv` (plus `_rc` and uncentred per-centring copies), `results/readouts_info.json`. Every number below is read from these files or from the run log.

## Records and splits

- 148 records: 124 from `manifest.csv` and 24 composed records (ONEBAS, ONEEMG and NOSHARED, 00-07) from `manifest_composed.csv`.
- Training (fitted readouts only): S1, N0, S2 and S3 with index 08-11, 16 records. Evaluation: 132 records. CONST records have x identically 0, so r is undefined there. All evaluation summaries exclude CONST.
- For ONEEMG records, x is the S1 state that drives the EMG block (as set by compose.py). For NOSHARED records, x is the state of the BAS-source S1 record.

## Frozen real rulers reproduce the real pipeline

The rulers were applied as z = ((e − mu)·Cᵀ − zm)/zs, then psi = (sign·NIS(z) − pool mean)/pool SD and pc1 = (sign·z₁ − pool mean)/pool SD. The pooling constants come from `summary.json` "pooled_readout_mean_sd". For the night-centred ruler, each record's mean embedding (nanmean over fully finite rows) was subtracted first, as with CENTER=night. To check this, I recomputed psi and pc1 for two real nights from /tmp/rd/emb and compared them with the stored `stage2_*/psi` outputs (`real_check` in readouts_info.json):

| Ruler | Night | Tokens | max abs diff psi | max abs diff pc1 |
|---|---|---|---|---|
| stage2_cap_global_v3 | ST7011 | 6493 | 1.5e-4 | 0 |
| stage2_cap_global_v3 | n1 | 6823 | 7.1e-5 | 2.9e-11 |
| stage2_cap_global_v3_nightcentred | ST7011 | 6493 | 1.2e-4 | 1.5e-11 |
| stage2_cap_global_v3_nightcentred | n1 | 6823 | 1.3e-4 | 1.5e-11 |

The psi differences are at the level expected from float32 storage. psi_real and pc1_real are therefore the published real-data readouts applied unchanged, apart from a final sign flip for orientation.

## Readout fidelity

Orientation: each readout was multiplied by a sign so that its pooled correlation with x over the training records is positive (`sign` in readouts_info.json and `sign_applied` in readouts.csv). For the real rulers, this sign is applied on top of the real pipeline's wake-positive sign. "Between share" is the fraction of a readout's variance, over evaluation records excluding CONST, that lies between record means. For comparison, x itself has a between share of 0.162 (0.201 on training).

| Readout | median abs r (eval) | min abs r | pooled r (eval) | records r > 0 / r < 0 | between share (eval) | sign |
|---|---|---|---|---|---|---|
| oracle | 0.922 | 0.013 | 0.902 | 143 / 1 | 0.182 | +1 |
| oracle_bas | 0.919 | 0.001 | 0.894 | 141 / 3 | 0.186 | +1 |
| oracle_emg | 0.680 | 0.017 | 0.617 | 141 / 3 | 0.220 | +1 |
| pc1_syn | 0.044 | 0.002 | 0.024 | 94 / 50 | 0.006 | +1 |
| pc1_syn_rc | 0.044 | 0.000 | 0.024 | 95 / 49 | 0.000 | +1 |
| psi_syn | 0.795 | 0.202 | 0.086 | 72 / 72 | 0.936 | +1 |
| psi_syn_rc | 0.801 | 0.135 | 0.786 | 144 / 0 | 0.030 | −1 |
| psi_real | 0.107 | 0.000 | −0.012 | 73 / 71 | 0.197 | +1 |
| pc1_real | 0.050 | 0.001 | 0.026 | 93 / 51 | 0.014 | −1 |
| psi_real_nc | 0.742 | 0.037 | 0.666 | 144 / 0 | 0.002 | −1 |
| pc1_real_nc | 0.039 | 0.002 | 0.022 | 90 / 54 | 0.000 | +1 |
| diag_pcbest_real (PC4) | 0.731 | 0.137 | 0.543 | 144 / 0 | 0.535 | +1 |
| diag_pcbest_real_nc (PC2) | 0.765 | 0.024 | 0.666 | 142 / 2 | 0.000 | +1 |

The r > 0 / r < 0 counts cover the 144 non-CONST records, training included. The other columns are from readout_summary.csv.

Median signed r by group, selected readouts (fidelity.csv):

| Group | oracle | oracle_bas | oracle_emg | psi_syn_rc | psi_real_nc | psi_real |
|---|---|---|---|---|---|---|
| S1 | 0.96 | 0.96 | 0.82 | 0.93 | 0.83 | 0.01 |
| N0 | 0.90 | 0.89 | 0.64 | 0.78 | 0.69 | −0.01 |
| S2 | 0.90 | 0.89 | 0.62 | 0.76 | 0.67 | −0.03 |
| S3 | 0.96 | 0.96 | 0.81 | 0.94 | 0.85 | 0.06 |
| IID | 0.76 | 0.75 | 0.13 | 0.33 | 0.09 | −0.18 |
| ONEBAS | 0.96 | 0.96 | 0.04 | 0.92 | 0.80 | −0.30 |
| ONEEMG | 0.35 | 0.00 | 0.83 | 0.59 | 0.36 | 0.33 |
| NOSHARED | 0.96 | 0.96 | 0.19 | 0.91 | 0.79 | −0.15 |

## Oracle ridge

The penalty was chosen by leave-one-record-out over the 16 training records (`oracle` in readouts_info.json). Leave-one-record-out r is flat for alphas from 0.01 to 1000.

| Readout | alpha | LORO r |
|---|---|---|
| oracle | 100 | 0.894 |
| oracle_bas | 100 | 0.889 |
| oracle_emg | 1000 | 0.632 |

## Synthetic NIS+ (run_stage2 settings)

The PCA16 explains 0.700 of the training variance uncentred and 0.683 record-centred. NIS+ was trained on 50,000 lag-1 pairs from 13 records. The three validation records were N0_10, S2_11 and N0_11 (rng 0 permutation, n_val = max(2, 16 // 5) = 3), giving 17,820 validation pairs. The q-scan ran over nis.QS = 1, 2, 3, 4, 6, 8, 12, 16 with 3 seeds each. Delta-eff is effective information relative to q = 16, as mean (SD) over seeds; collapsed latents with range_frac ≤ 0.05 are excluded.

| q | uncentred delta_eff (range-norm) | uncentred delta_eff (SD-norm) | record-centred delta_eff (range-norm) | record-centred delta_eff (SD-norm) |
|---|---|---|---|---|
| 1 | 0.235 (0.869) | 2.253 (0.175) | 0.521 (0.685) | 1.527 (0.169) |
| 2 | 0.032 (0.243) | 1.000 (0.412) | −0.054 (0.244) | 1.273 (0.012) |
| 3 | 0.158 (0.544) | 0.936 (0.243) | 0.331 (0.145) | 0.555 (0.263) |
| 4 | 0.363 (0.050) | 0.942 (0.148) | 1.135 (0.379) | 1.026 (0.102) |
| 6 | 0.424 (0.131) | 1.044 (0.031) | 0.655 (0.086) | 0.636 (0.249) |
| 8 | 0.334 (0.403) | 0.768 (0.157) | 0.734 (0.246) | 0.503 (0.025) |
| 12 | −0.087 (0.069) | 0.292 (0.069) | 0.364 (0.422) | 0.340 (0.154) |
| 16 | 0.000 (0.073) | 0.000 (0.045) | 0.000 (0.104) | 0.000 (0.169) |

q* is not stable across normalisations. Uncentred: q* = 6 range-normalised, 1 SD-normalised, 1 raw. Record-centred: q* = 4 range-normalised, 1 SD-normalised, 4 raw. One record-centred run (q = 2, seed 1, range_frac 0.0075) collapsed and was excluded. The q = 1 seed-to-seed spread of range-normalised delta_eff is large (SD 0.869 uncentred and 0.685 record-centred), so this q-scan does not identify a single preferred dimension. The q = 1 readout was used regardless, as specified.

Cross-seed agreement (5 seeds at q = 1, validation records):
- Uncentred: the medoid is seed 3, and 5/5 seeds have |r| > 0.8 with it. Pairwise r: −0.978, 0.984, 0.986, −0.886, −0.971, −0.972, 0.842, 0.993, −0.889, −0.895. The latent is reproducible up to sign; the signs shown are those after orientation on the training records.
- Record-centred: the medoid is seed 0, and 5/5 seeds agree. Pairwise r ranges from 0.877 to 0.994, all positive.
- Correlation of the medoid psi with PC1 on the validation records: 0.055 uncentred, −0.01 record-centred.

## Surprising or notable

1. The uncentred synthetic psi mostly encodes the source night. Its between share is 0.936, and its within-record correlation with x has a sign fixed by the source night. The median r is −0.68 on ST7011 sources, 0.87 on ST7022, 0.80 on ST7041 and −0.79 on ST7052 (30 records each), which gives exactly 72 positive and 72 negative records. Median |r| (0.795) is therefore high, but pooled r is 0.086 and the sign is not usable without knowing the source. Record centring removes this effect: psi_syn_rc has a between share of 0.030, r > 0 on all 144 records, and a median r of 0.79 to 0.80 for every source. The seed-level sign disagreement above has the same cause: the pooled orientation rule cannot fix a sign that differs between records.
2. The frozen uncentred real ruler (psi_real) does not track x. Median |r| is 0.107 and pooled r is −0.012, with signs split 73 / 71. On the synthetic records it is also saturated and off-scale in CAP units: median within-record SD is 0.054 and median mean is −2.36 (pc1_real median mean is −1.91). This agrees with the lead's pilot.
3. The frozen night-centred real ruler (psi_real_nc) transfers. Median |r| is 0.742, pooled r 0.666, r > 0 on all 144 records and between share 0.002, without any refitting on synthetic data. It is weaker on IID (0.09) and ONEEMG (0.36).
4. No PC1 readout tracks x: synthetic or real, centred or not, median |r| is 0.04 to 0.05. In the real uncentred ruler, x lies mainly on PC4 (training |r| 0.529); in the night-centred ruler, on PC2 (0.672). The diag_pcbest readouts select the PC using x, so they are not label-free. The uncentred PC4 also carries record offsets (between share 0.535).
5. The composed records behave as built. On ONEEMG, the BAS oracle has r 0.00 and the EMG oracle 0.83. On ONEBAS, the EMG oracle has r 0.04. On NOSHARED, the BAS-driven readouts follow the BAS x (oracle 0.96) and the EMG oracle does not (0.19). Label-free readouts on ONEEMG are weaker: psi_syn_rc 0.59 and psi_real_nc 0.36, against 0.83 for the EMG oracle. This suggests both rely mainly on the BAS block.
6. EMG-only information is weaker than BAS. oracle_emg has a leave-one-record-out r of 0.632 and a median evaluation r of 0.680, against 0.889 and 0.919 for BAS. Its record means also split by source (median mean 0.32 / 0.31 for ST7011 / ST7022 and −0.40 / −0.39 for ST7041 / ST7052). The generator audit notes inverted EMG polarity in ST7041, which may be related; I have not checked this.
7. The minimum |r| for the oracles is near 0 (0.013 / 0.001 / 0.017). These minima come from the composed records, where one block is uninformative by construction. The full oracle reaches r = −0.013 on ONEEMG_07, so it relies mostly on the BAS block. Outside the composed records, the lowest values are on IID_06: oracle 0.689, oracle_bas 0.678 and oracle_emg 0.084.
