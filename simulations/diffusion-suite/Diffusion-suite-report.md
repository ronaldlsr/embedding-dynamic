# Step 0b: KM recovery on the Landau–Ginzburg ingredients (direct observation)

Paper 2, "Embeddings as Instruments", calibration ladder. Saved 6 December 2026. Step 0 (`../ou-benchmark`) calibrated the estimator on a single-well OU process. This step adds the three ingredients of the November 2026 preprint's model: a double well, state-dependent noise and Poisson jumps. It also adds two nulls, a constant-noise OU and a jump-free double well. The process is still observed directly, with no encoder, epoching or dimensionality reduction in between.

## Systems

All are written in Itô form, \(dx = f(x)\,dt + \sqrt{2D(x)}\,dW + dJ\), with \(f(x) = a x - b x^3\) and \(D(x) = d_0 + d_1 x + d_2 x^2\). With this convention the infinitesimal Kramers–Moyal coefficients are exactly \(f\) and \(D\) (plus \(\lambda s^2/2\) in \(D^{(2)}\) when jumps are present), so no noise-induced drift needs to be accounted for.

| ID | Role | Parameters | What it calibrates |
|---|---|---|---|
| N0 | Null: constant noise | OU, restoring rate 1, D = 0.5 (exact update, step-0 law) | False "state-dependent noise" |
| S1 | Double well, additive noise; also the jump-free null | a = b = 1 (barrier 0.25), D = 0.125, so barrier/D = 2 | Drift shape, barrier, switching |
| S2 | True state-dependent noise | Single well with restoring rate 1; d0 = 0.5, d1 = −0.1, d2 = 0.1 (the preprint's sign pattern) | Recovery of noise shape |
| S3 | Jump-diffusion | S1 plus compound-Poisson jumps, λ = 0.05, size ~ N(0, 0.8²) | Jump rate and size; detection |

Integration used Euler–Maruyama with 20 substeps per saved step (h = 0.001), a saved step of 0.02 and a burn-in of 20 time units. There were 32 PCG64 seeds (5100–5131) per system, each path lasting 1,000 time units. As in step 0, the analysis used nested prefixes of 50, 250 and 1,000 units and lags of 0.02, 0.1, 0.5 and 1. The KM estimators used 21 equal-width bins, and a bin needed at least 50 pairs to count. Drift was fitted with a cubic and diffusion with a quadratic, using the drift-corrected conditional variance. State dependence was tested with a nested F-test (quadratic vs constant). Jumps were flagged when the whitened residual exceeded 3, the preprint's rule. Jump rate and size were also estimated nonparametrically from the fourth and sixth moments.

## Generator checks

| Check | Measured | Reference |
|---|---|---|
| S1 stationary variance | 0.8497 | 0.8521 (numerical Boltzmann integral) |
| S2 stationary variance | 0.5586 | 0.5521 (Itô stationary density) |
| S1 mean residence, core −0.5 to +0.5 | 30.9 (≈1,000 events) | 31.7 exact mean first-passage time; 32.8 Kramers asymptotic |
| S3 realised jump rate | 0.0498 | 0.05 |
| Step size, coupled Brownian path, h vs h/2 (S1) | RMS path difference 0.0004 (path SD 0.86) | Should be ≪ path SD |
| Step size, coupled (S2) | RMS path difference 0.0019; variance 0.6825 vs 0.6822 | Same |

The step-size check integrates one Brownian path at both step sizes, so the difference measures discretisation error, not sampling scatter.

## Findings

### 1. Drift and barrier recovery depend on lag first, then on record length

For S1, at lag 0.02 and T = 1,000, the fitted linear and cubic coefficients were 0.957 ± 0.050 and −0.971 (truth 1 and −1). The median barrier was 0.236, against a true 0.25.

| Lag | Linear coefficient (truth 1) | Barrier, median (truth 0.25) |
|---:|---:|---:|
| 0.02 | 0.957 | 0.236 |
| 0.1 | 0.846 | 0.204 |
| 0.5 | 0.501 | 0.118 |
| 1.0 | 0.297 | 0.064 |

At a lag of one local relaxation time, the barrier comes out at about a quarter of its true height. The well is still bistable, but it looks almost flat. With short records, T = 50 (about 1.5 switches per path), 3 of 32 fits lost bistability altogether, and the barriers that remained ranged from about 0 to 0.5 (panel C).

### 2. "State-dependent noise" appears in a system that has none

- **Overlapping increments break the F-test.** On the constant-noise OU null, the quadratic-vs-constant F-test had a false-positive rate of 3% at lag 0.02. That rose to 19%, 41% and 56% at lags 0.1, 0.5 and 1 with overlapping increments. With non-overlapping increments it stayed at 3–6%, so the inflation comes from correlated bin estimates, not from the noise law. Records shorter than 1,000 units leave too few non-overlapping pairs per bin for a stable test.
- **Drift curvature creates real finite-lag state dependence.** S1 has additive noise, but the test still flagged state dependence in 84% of seeds at lag 0.02 and in 100% at lag 0.1 (T = 1,000, non-overlapping). The cause is the first-order finite-lag correction \(D_\text{est}(x) \approx D[1 + f'(x)\tau]\). For this well it predicts \(d_2 \approx -3D\tau = -0.0075\) at lag 0.02, and the fit gave −0.0061. At lag 1, barrier crossings within the lag make the apparent diffusion peak at the barrier (figure 1, top right).
- **Sign matters.** In a quartic well this artefact gives a negative quadratic coefficient. The preprint reports a positive one in 65.2% of nights, so the artefact alone does not explain that result. It does mean any measured \(d_2\) needs its finite-lag correction subtracted before it is interpreted.
- **True state dependence is recovered only at short lags.** For S2 at lag 0.02, the fit gave d1 = −0.097 and d2 = 0.097 (truth −0.1, 0.1), and the test detected it in all seeds once T ≥ 250. At lag 1 both coefficients shrank toward zero (−0.025, 0.013).

### 3. Jump detection by a 3σ threshold is dominated by false alarms at fine sampling

- **False alarms.** On the constant-noise null, 0.28% of steps exceeded the threshold at lag 0.02. That is the Gaussian two-sided tail (0.27%), or 0.14 flags per time unit, nearly three times S3's true jump rate.
- **S3.** The detector caught 77% of true jumps, which matches the share of N(0, 0.8²) jumps larger than 3 diffusion SDs. Even so, false flags (0.074 per unit) outnumbered true jumps (0.05).
- **Implication, arithmetic only.** At the preprint's 5-s step, an 8-hour night has 5,760 steps, so Gaussian noise alone would produce about 15 flags per night. Counts of flagged jumps therefore need the zero-jump null subtracted, at the same lag and record length.
- **Nonparametric moments are biased.** The fourth- and sixth-moment estimator gave a median λ of 0.096 and s of 0.65 per 1,000-unit path (truth 0.05, 0.8). Pooling all 32 paths still gave 0.079 and 0.69. At T = 50 it failed (median λ 0.75), because pure diffusion contributes its own fourth and sixth moments when there are few jumps. A plausible cause of the remaining bias is that the strong confining drift pulls large jumps back within one lag. I have not tested that.

## What this means for the ladder

1. Every quantity the preprint interprets has a known direct-observation bias that depends on lag/relaxation time and record length. These are barrier height, the noise coefficients and jump counts. Step 1 should report results as ratios to these step-0b baselines.
2. The overlap result bears on step 1: overlapping context windows (the preprint's 5-min window at a 5-s stride) correlate successive samples in a way similar to overlapping increments, so their effect on the F-test should be measured directly.
3. Before mapping to sleep units, a relaxation time for the order parameter has to be estimated from data, so that 5-s and 30-s steps can be placed on the lag axis used here.

## Files

- `run_suite.py`: complete, deterministic generator and analysis; writes everything beside itself (about 4 minutes on 2 cores). Trajectories are not stored; rerunning regenerates them exactly from the seeds.
- `config.json`: parameters, seeds, thresholds, package versions and every generator check above.
- `per_seed.csv`: one row per system, seed, duration and lag, with all fitted coefficients, p-values and jump statistics.
- `summary.csv`: means and detection rates over seeds per condition.
- `bin_estimates.csv`: binned drift and diffusion with infinitesimal truth, T = 1,000.
- `suite_recovery.png`: paths and binned drift/diffusion at lags 0.02 and 1.
- `suite_tests.png`: (A) F-test false positives, overlapping vs non-overlapping; (B) threshold flags per time; (C) barrier distributions by record length.

Error bars are pointwise 95% Student-t intervals across seeds. Lags and lengths reuse the same paths and are not independent confirmations.
