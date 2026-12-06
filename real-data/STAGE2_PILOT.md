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

## Rerun with a normalized order parameter (stage2_st_global_v2)

The first q-scan normalized only the 16 PC inputs. The latent h was left in the tanh box, and the package EI uses the absolute prediction error and a Jacobian averaged over the whole [-1, 1]^q. `nis.dei_normalized` adds two scale-free versions, and the scan was rerun with 3 seeds:

- range-normalized: each latent is mapped so that its 1–99 % data range is [-1, 1]; the noise term uses the rescaled error with the KDE weights, and the Jacobian is averaged over the occupied box;
- SD-normalized: the error is divided by the latent's data SD, unweighted, with the same Jacobian term.

Before the Kramers-Moyal fits, psi and PC1 are also standardized with one pooled mean and SD over the training nights (a fixed ruler, not per night).

| q | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Fraction of tanh range used | 0.89 | 0.88 | 0.85 | 0.81 | 0.69 | 0.63 | 0.59 | 0.56 |
| Δeff raw (package) | 0.72 | 0.53 | 0.19 | −0.06 | 0.28 | 0.96 | 0.91 | 0 |
| Δeff range-normalized, mean ± SD | 1.19 ± 0.25 | 1.01 ± 0.19 | 0.66 ± 0.27 | 0.40 ± 0.42 | 0.75 ± 0.89 | 1.25 ± 1.07 | 1.13 ± 0.73 | 0 ± 0.28 |
| Δeff SD-normalized | 1.20 | 1.14 | 0.76 | 0.71 | 0.63 | 0.59 | 0.33 | 0 |

- Larger encoders use less of the tanh range, so the raw EI partly measured scale.
- After normalization, q = 1 is the best stable choice. The SD-normalized curve falls steadily with q, and q* = 1 as in Liu et al. The range-normalized means at q = 1 and q = 8 are tied, but q = 8 varies 4 times as much between seeds.
- The remaining noise comes from the inverse-density weights. A few high-weight points in sparse regions dominate the weighted error at high q.
- psi across 3 seeds: r = 0.94 between seeds 1 and 2, and about −0.1 between each of them and seed 0. So 2 of 3 seeds agree, and psi still needs a seed-selection or ensemble rule.

On the common scale (pooled SD units, lag 1, medians over 44 nights):

| Readout | Relaxation time s | D2 (constant) | d2 | Nights d2 < 0 | Closure R² |
|---|---|---|---|---|---|
| PC1 | 24 | 0.0079 | 0.0006 | 36% | 0.96 |
| psi | 389 | 0.0007 | −0.0010 | 84% | 0.30 |
| psi chunk | 205 | 0.0019 | −0.0004 | 66% | 0.29 |

- psi is the slow, low-noise coordinate. It relaxes about 16 times more slowly than PC1, with about a tenth of the noise, as expected from an EI-maximizing bottleneck.
- d2 is unchanged by the rescaling, because it is scale-invariant (D scales as s² and psi² as s²). The negative d2 on psi is therefore not a units effect; it reflects the tanh bound.
- The temazepam tests are almost unchanged, because one pooled ruler rescales every night equally. NAW and the PC1 results stand. On psi, d0 is lower under temazepam (17/22, one-sided p = 0.002), and the mixture π is still unstable.
