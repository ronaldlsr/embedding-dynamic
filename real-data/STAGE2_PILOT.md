# Stage 2 pilot: NIS+ and Kramers–Moyal on the 44 telemetry nights

Ruler fitted on the 22 temazepam/placebo pairs of Sleep-EDFx telemetry (TRAIN=st). This is a pilot: Liu et al. fit the ruler on another cohort and project Sleep-EDFx onto it, which we will do with CAP once extraction finishes.

```
TRAIN=st NORM=global python run_stage2.py   # stage2_st_global/
TRAIN=st NORM=pc     python run_stage2.py   # stage2_st_pc/ (per-PC z-score; mixture fit before the bounded fix)
python nis_identifiability.py               # nis_identifiability.json
```

NIS+ uses the `nisplus` package with its defaults: MLP encoder with tanh output, residual forward and backward dynamics, stage 1 then stage 2 with KDE inverse-density weights. Each model was trained on 50,000 lag-1 pairs from 35 nights for 10 + 10 epochs, and EI was evaluated on 9 held-out nights.

## Bottleneck

| Check | Per-PC z-score | Common scale (PC1 SD) |
|---|---|---|
| q* (argmax mean Δeff, 2 seeds) | 12 | 8 |
| Δeff(1) | 0.32 | 0.37 |
| psi cross-seed abs r, mean (min), 4 seeds | 0.49 (0.13) | 0.80 (0.57) |
| abs r(psi, PC1) | 0.47 | 0.82 |

- With these settings, q* = 1 is not reproduced. The EI estimate is dominated by its noise term, which varies by up to 1.3 nats between seeds at the same q.
- The 1-D coordinate is not identifiable when each PC is z-scored. With per-PC scaling, seed 0 picked an N3 axis (r = −0.6 with PC3) rather than wake–sleep. A common scale helps, but two seeds can still disagree; the main run's seeds 0 and 1 had r = −0.09.
- Liu et al. do not give the NIS+ architecture, scaling or training settings, so this is the main open reproduction item.

## Kramers–Moyal (lag 1 = 5 s, per night, medians over 44 nights)

| Readout | d2 | Nights with d2 < 0 | Wells | Closure R² | Kurtosis ratio |
|---|---|---|---|---|---|
| PC1 (centre) | 0.0006 | 36% | 1 | 0.96 | 1.6 |
| psi (centre) | −0.0010 | 84% | 1 | 0.28 | 3.3 |
| psi (chunk) | −0.0004 | 66% | 1 | 0.20 | 4.5 |

- The tanh-bounded psi gives negative d2 in most nights, as the Step 0b simulations predicted for a saturating readout. PC1 does not.
- Every night fits a single well, so the barrier is 0. Well depth is reported as the V_eff confinement depth.
- Centre tokens close better than chunk tokens (0.28 versus 0.20 for psi), the same direction as Liu (0.80 versus 0.32). The absolute level is much lower, and the linear PC1 readout closes at 0.96.
- On psi, the Gaussian + asymmetric-Laplace mixture π is unstable (median 0.17–0.49 across lags), so mixture jump rates on psi are not interpretable.

## Temazepam − placebo (22 pairs, Wilcoxon)

| Measure | Readout | Median Δ | Lower | p (one-sided, less) | Liu et al. |
|---|---|---|---|---|---|
| NAW ≥ 60 s | hypnogram | −2 | 14/22 | 0.012 (two-sided 0.024) | −2, p = 0.018 |
| Mixture jump rate /h | PC1 | −8.4 | 14/22 | 0.029 | 5.63 → 4.71, p = 4.9e-5 |
| Relaxation time s | PC1 | −4.0 | 15/22 | 0.014 | n/a |
| Well depth V_eff | PC1 | +0.11 | 11/22 | 0.82 | unaffected, p = 0.82 |
| d0 | PC1 | +0.0017 | 6/22 | 0.94 | unaffected, p = 0.48 |
| Thresholded jump rate /h | psi, lag 1 / 4 | −5.8 / −10.7 | 12 / 16 | 0.15 / 0.010 | n/a |
| Thresholded jump rate /h | psi, per-PC run, lag 1 | −13.4 | 18/22 | 0.0005 | n/a |
| Well depth V_eff | psi, lag 4 | −2.6 | 15/22 | 0.006 | unaffected |
| d2 | psi, all lags | +0.0005 to +0.0009 | 3–5 | two-sided ≤ 0.001 | n/a |

- Replicated: the NAW effect, the direction of the jump-rate fall, and the null well-depth effect on PC1.
- Not replicated at Liu's strength: our best jump-rate p values are 0.01–0.03, against their 4.9e-5. Absolute rates differ (68/h on PC1) because the jump scale depends on the readout.
- Readout and lag dependent: on psi, the jump-rate and well-depth contrasts change with seed, scaling and lag. The d2 contrast is consistent (temazepam less negative), but on a bounded readout d2 carries saturation, so it is not read as a physiological effect.
- Spearman Δπ versus ΔNAW: −0.09 on psi (Liu: 0.09).
