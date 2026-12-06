# Single-well OU recovery benchmark

The directly observed, exactly sampled process recovered the known restoring rate and diffusion coefficient closely **on average on long paths**. Short records were much less reliable for the restoring rate. The apparent state dependence of the raw second moment at long lags matched the finite-lag prediction; it did not require a change in the noise law.

## Design and generator checks

We simulated dx = −a x dt + √(2D) dW with a = 1, D = 0.5, stationary variance V = D/a = 0.5, relaxation time 1/a = 1, and unitless simulation time. At each saved step h = 0.02 the exact update was X′ = rX + √[V(1−r²)] Z, with r = exp(−ah) and fresh standard normal Z. Each initial state was an independent draw from N(0,V); no burn-in or Euler integration was used.

The archive holds 32 independent PCG64 paths (integer seeds 4100–4131), each with 50,001 samples including time zero. We analysed nested prefixes lasting 50, 250 and 1,000 units at lags 0.02, 0.10, 0.50 and 1.00. This gives 384 seed–length–lag combinations, not 384 independent paths. All overlapping increment pairs were used within each condition.

On the longest records the grand mean was 0.00020 (target 0), the average within-path variance was 0.49903 (target 0.5), and the mean lag-one-time-unit autocorrelation was 0.36807 (target 0.36788). Standardized one-step innovations had pooled mean 0.000061 and SD 1.000005. Regenerating the first seed reproduced the full trajectory exactly. These checks cover one parameter setting, not a general validation of every diffusion simulator.

## Conditional-moment recovery

Within each starting-state bin we calculated the mean increment divided by lag and the raw mean squared increment divided by twice the lag. For lag L and r = exp(−aL), the exact targets at a starting point x are:

- Drift: (r−1)x/L.
- Raw second moment: [V(1−r²) + (r−1)²x²]/(2L).

For comparison we averaged these targets over the actual starting x values in each bin instead of substituting bin centres. We used 21 equal-width bins spanning ±3 stationary SD; samples outside the range were excluded from the curves but not from the global parameter fit. Each bin records its count and eligibility flag. Fewer than 50 pairs excludes a bin from plots and error summaries, not from the audit CSV. Pair count is a coverage rule, not an effective independent sample size.

### Length sweep at lag 0.02

| Duration | Eligible bins / 21, mean | Drift RMSE | Raw second-moment RMSE | Fitted a, mean ± SD | Fitted D, mean ± SD |
|---:|---:|---:|---:|---:|---:|
| 50 | 13.1 | 0.509 | 0.0496 | 1.0351 ± 0.2438 | 0.50370 ± 0.01461 |
| 250 | 17.8 | 0.255 | 0.0271 | 1.0098 ± 0.0906 | 0.50017 ± 0.00620 |
| 1,000 | 21.0 | 0.138 | 0.0139 | 1.0026 ± 0.0502 | 0.50002 ± 0.00332 |

RMSE is computed separately per seed over eligible bins, weighted by occupancy, then averaged over seeds. Shorter paths cover fewer tail bins; the comparisons describe observed performance, not error on identical sets of bins. Drift and second-moment errors have different units and should not be compared numerically to one another.

### Lag sweep at duration 1,000

| Lag | Drift RMSE | Second-moment RMSE | Central bin: measured second moment | Exact bin target |
|---:|---:|---:|---:|---:|
| 0.02 | 0.1379 | 0.0139 | 0.4897 | 0.4902 |
| 0.10 | 0.0941 | 0.0196 | 0.4498 | 0.4533 |
| 0.50 | 0.0540 | 0.0307 | 0.3178 | 0.3166 |
| 1.00 | 0.0377 | 0.0298 | 0.2156 | 0.2168 |

At lag 1, comparing 0.2156 with the infinitesimal D = 0.5 would falsely suggest a 57% underestimate. The measured value differs from its correct central-bin target by about 0.6%. At the same lag the x² term raises the exact second moment away from the centre. This is a property of the raw moment, not evidence for state-dependent microscopic diffusion.

## Parameter recovery is a separate check

For a global cross-check we fitted the zero-intercept transition coefficient r̂ = Σxy/Σx² from all observed pairs (y is the later state). We converted this to â = −log(r̂)/L and D̂ = â mean[(y−r̂x)²]/(1−r̂²). Unlike the binned estimates, this estimator assumes the correct OU family and known zero equilibrium mean. The close parameter fit must not be interpreted as equally precise recovery of the local drift in every bin.

At duration 1,000 and lag 0.02 the mean fitted relaxation time was 0.9998 (between-seed SD 0.0489). At duration 50 and lag 1 the mean fitted rate was 1.154 with SD 0.686, versus truth 1. This short-record result is a warning against relying on a single fitted trajectory. All uncertainty summaries use independent seeds, not overlapping increments as independent replicates. The lags and lengths reuse paths and must not be counted as independent confirmations.

## Reproduce and inspect

Extract the bundle and run `python run_ou.py` in a Python environment with NumPy, SciPy, pandas and Matplotlib. The script writes outputs beside itself; exact package versions, seed list, cadence, bin edges and thresholds are in `config.json`.

- **trajectories.npz**: float64 array `x[seed_index,time_index]`, ordered seed list, cadence and ground truth.
- **bin_estimates.csv**: every seed, length, lag and bin, including counts, flags, estimates and analytic bin targets.
- **per_seed.csv / summary.csv**: run-level estimates, outside-bin counts, weighted errors and aggregate mean/SD for all 12 conditions.
- **ou_recovery.png**: sample path, stationary histogram and two conditional-moment panels. Lines show analytic bin targets, dots the estimated means, and error bars pointwise 95% Student-t intervals for the mean across seeds, not single-path prediction bounds or simultaneous confidence bands.

This completes the direct-observation benchmark only. It does not test smoothing, dimensionality reduction or sleep physiology.
