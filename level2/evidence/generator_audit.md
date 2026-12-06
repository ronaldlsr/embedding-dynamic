# Level 2 Generator Audit (`make_sources.py`, `make_corpus.py`, `manifest.csv`)

Audited files: `level2/DESIGN.md`, `level2/make_sources.py`, `level2/make_corpus.py`, `level2/manifest.csv`, and token pools in `/tmp/l2/src/{ST7011,ST7022,ST7041,ST7052}.npz`.

## Executive summary

- **Bugs affecting the generated signals**: **None found.** The encoding run does not need to be stopped or restarted.
- **Latent generator**: All 14 groups (124 records) match their specified SDE parameters, `jumps[t]` alignment is exact, `S1fast` subsampling and jump aggregation are exact, and `IID` has the exact marginal distribution of `S1` with zero autocorrelation.
- **Signal generator**: Per-channel z-scoring is exact (`max |mean| = 0.0000`, `max |std - 1| = 0.0000`), zero `NaN`/`inf` after `float16` cast, `CONST` and `IID` have zero temporal autocorrelation in band power and RMS, and all four source nights show clear BAS spectral separation between wake and N3.
- **Key design/interpretation caveats quantified below**:
  1. **Finite-duration variance undershoot on slow double-well groups (`T = 120` = 8.33 h)**: Single-record variance averages `0.594` (vs stationary `0.852`) for `S1` (`T = 6.8 t2`) and `0.454` (vs `0.889`) for `S1lo` (`T = 2.4 t2`).
  2. **BAS-only 2% RMS trimming leaves extreme EMG outliers**: `make_sources.py` trims the top 2% of tokens by BAS RMS only, leaving EMG tokens up to `168.2×` median RMS (`ST7052` W), `37.4×` (`ST7022` W), `35.6×` (`ST7041` D), and `27.3×` (`ST7011` W).
  3. **Unit-RMS pool scaling still leaves positive `r(RMS, x)` (`+0.13` to `+0.26`)**: Because wake BAS tokens are more heavy-tailed (`max/median = 3.0–27.8`) than N3 tokens (`2.0–2.6`), equalizing $E[\mathrm{RMS}^2]=1$ leaves $E[\mathrm{RMS}_D] > E[\mathrm{RMS}_W]$ by Jensen's inequality.
  4. **`ST7041` EMG polarity reversal**: Unlike the other three nights, `ST7041` has higher pre-norm EMG RMS (`1.759` vs `1.342`) and higher `20–60 Hz` EMG power (`0.169` vs `0.107`) in N3 than in wake, flipping `r(rmsE, x)` to `-0.107`.
  5. **Saturating mixing rule (`sigmoid` + `cos/sin`) and sign convention**: `w = 1/(1 + exp(-1.5 x))` is a bounded monotone map of `x` (so readouts linear in `w` inherit negative `d2` bias as in Level 1), and `x > 0` maps to N3 while `x < 0` maps to wake (opposite to the real-data wake-positive sign convention).
  6. **Minor doc wording on `S1fast`**: `DESIGN.md:35` and `make_corpus.py:65` state "50-s relaxation" (`1` time unit = `50 s` at `dt = 0.1`), whereas `S1`'s exact inter-well `t2 = 17.60` time units = `880 s` (`14.7 min`) and its local well relaxation `1/(2a) = 0.5` units = `25 s`.

---

## 1a. Latent statistics per group against theory

Every record has `N_TOK = 6,000` tokens (`5,999` intervals). Theoretical variances are integrated from `run_suite.stationary_pdf(p, grid)` on `[-4, 4]` (`4,001` points); exact continuous relaxation times `t2` use the `m = 1,200` reflecting-boundary generator discretization of `observation-maps/run_maps.exact_t2` (solved identically via sparse shift-invert `eigs`).

| Group | n | `dt` | `T` (units) | Mean within-rec var ± SD | Theory var | Exact `t2` (units / s) | Mean jumps/rec (total) | Theory jumps/rec | Mean lag-1 autocorr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S1` | 12 | 0.02 | 120.0 | 0.5938 ± 0.2615 | 0.8521 | 17.60 / 4,400 s | 0.00 (0) | 0.00 | +0.9935 |
| `N0` | 12 | 0.02 | 120.0 | 0.5230 ± 0.0552 | 0.5000 | 1.00 / 250 s | 0.00 (0) | 0.00 | +0.9807 |
| `S2` | 12 | 0.02 | 120.0 | 0.5514 ± 0.1280 | 0.5521 | 0.99 / 248 s | 0.00 (0) | 0.00 | +0.9794 |
| `S3` | 12 | 0.02 | 120.0 | 0.6953 ± 0.1908 | 0.8521 | n/a (jumps) | 6.00 (72) | 6.00 | +0.9953 |
| `N0m` | 8 | 0.02 | 120.0 | 0.8432 ± 0.0481 | 0.8519 | 1.00 / 249 s | 0.00 (0) | 0.00 | +0.9800 |
| `IID` | 8 | 0.02 | 120.0 | 0.6969 ± 0.0992 | 0.8521 | 17.60* / 4,400 s* | 0.00 (0) | 0.00 | +0.0030 |
| `CONST` | 4 | 0.02 | 120.0 | 0.0000 ± 0.0000 | 0.0000 | n/a | 0.00 (0) | 0.00 | n/a |
| `S1lo` | 8 | 0.02 | 120.0 | 0.4535 ± 0.2852 | 0.8893 | 49.68 / 12,420 s | 0.00 (0) | 0.00 | +0.9923 |
| `S1hi` | 8 | 0.02 | 120.0 | 0.7703 ± 0.0849 | 0.8327 | 5.34 / 1,336 s | 0.00 (0) | 0.00 | +0.9935 |
| `S1fast` | 8 | 0.10 | 599.9 | 0.8213 ± 0.0233 | 0.8521 | 17.60 / 880 s | 0.00 (0) | 0.00 | +0.9859 |
| `S2lo` | 8 | 0.02 | 120.0 | 0.4804 ± 0.0425 | 0.5000 | 1.00 / 250 s | 0.00 (0) | 0.00 | +0.9793 |
| `S2hi` | 8 | 0.02 | 120.0 | 0.6313 ± 0.1202 | 0.6021 | 0.97 / 242 s | 0.00 (0) | 0.00 | +0.9801 |
| `S3lo` | 8 | 0.02 | 120.0 | 0.6941 ± 0.1484 | 0.8521 | n/a (jumps) | 2.62 (21) | 3.00 | +0.9959 |
| `S3hi` | 8 | 0.02 | 120.0 | 0.6621 ± 0.2002 | 0.8521 | n/a (jumps) | 11.25 (90) | 12.00 | +0.9950 |

*For `IID`, `t2` is that of the underlying `S1` marginal before permutation; after permutation, temporal autocorrelation is eliminated.

### Specific latent checks
- **`IID` marginal and autocorrelation**: On `IID_00`, `np.array_equal(np.sort(x_iid), np.sort(x_s1_raw))` is `True` (exact marginal match). Autocorrelation at lags 1–5 on `IID_00` is `-0.0011, -0.0079, -0.0134, -0.0017, +0.0163`; mean lag-1 autocorrelation across all 8 `IID` records is `+0.0030`.
- **`jumps[t]` alignment**: Across all 12 `S3` records (`72` jump intervals total), mean `|x[t+1] - x[t]|` is **`0.7284`** when `jumps[t] > 0` versus **`0.0563`** when `jumps[t] == 0`. Preceding step `|x[t] - x[t-1]|` averages `0.0585` (baseline) and following step `|x[t+2] - x[t+1]|` averages `0.0902` (mildly elevated from cubic restoring drift after a large excursion). Thus `jumps[t]` is strictly aligned to the transition from token `t` to `t+1`.
- **`S1fast` subsampling and jump aggregation**: Verified `step = 5` subsampling (`x[::5]`, `j.reshape(-1, 5).sum(1)`) on a jump-diffusion test path (`seed 8300`, `lam = 0.05`): `len(x) = 6000`, `len(j) = 5999`, total jumps conserved (`28 == 28`), and mean `|dx[t]|` is `0.4667` on `j[t] > 0` vs `0.1217` on `j[t] == 0`.
- **Finite-duration effect**: Because `T = 120` is only `6.8 × t2` for `S1` and `2.4 × t2` for `S1lo`, individual 8.33-h records spend unequal time in the two wells, lowering mean within-record variance (`0.5938` for `S1`, `0.4535` for `S1lo`) relative to stationary theory (`0.8521`, `0.8893`). By contrast, `S1fast` (`T = 599.9 = 34.1 × t2`) closely approaches stationary variance (`0.8213 ± 0.0233`), and the fast single-well groups (`N0`, `N0m`, `S2`, `S2lo`, `S2hi`; `T = 120 × t2`) all match theory closely.

---

## 1b. Source pools and synthesized signal checks

### Source pools (`/tmp/l2/src/*.npz`)

All four sources have 3 BAS channels (`EEG Fpz-Cz`, `EOG horizontal`, `EEG Pz-Oz`) and 1 EMG channel (`EMG submental`), resampled to 128 Hz and cut into 640-sample (5-s) tokens.

| Source | Pool sizes (W / D) | Pre-norm RMS BAS (W / D, 3 ch) | Pre-norm RMS EMG (W / D) | Per-token RMS max/median BAS (W / D) | Per-token RMS max/median EMG (W / D) | BAS ch0 delta rel. power (W / D) | BAS ch0 alpha+beta rel. power (W / D) | EMG 20–60 Hz rel. power (W / D) |
|---|---:|---|---|---|---|---:|---:|---:|
| `ST7011` | 1,199 / 799 | `[1.17, 1.34, 1.34]` / `[0.42, 0.43, 0.30]` | `1.981` / `0.217` | `7.8` / `2.6` | `27.3` / `16.3` | `0.664` / `0.865` | `0.180` / `0.054` | `0.385` / `0.238` |
| `ST7022` | 444 / 1,669 | `[2.47, 2.23, 2.83]` / `[0.52, 0.34, 0.38]` | `2.969` / `0.298` | `11.3` / `2.0` | `37.4` / `12.3` | `0.734` / `0.825` | `0.125` / `0.084` | `0.277` / `0.148` |
| `ST7041` | 323 / 776 | `[1.99, 1.73, 2.53]` / `[0.78, 0.28, 0.07]` | `1.342` / `1.759` | `3.0` / `2.1` | `10.1` / `35.6` | `0.598` / `0.937` | `0.064` / `0.019` | `0.107` / `0.169` |
| `ST7052` | 652 / 1,058 | `[1.56, 1.06, 1.61]` / `[0.35, 0.28, 0.21]` | `1.473` / `0.195` | `27.8` / `2.2` | `168.2` / `52.8` | `0.799` / `0.912` | `0.084` / `0.032` | `0.446` / `0.377` |

### Synthesized signal checks (`make_corpus.synth`)

Tested on `CONST_00..03`, `S1_00..03`, and `IID_00` (`6,000` tokens each, after `float16` cast):

| Record | Source | `NaN`/`inf` | Max `|mean|` & `|std-1|` (BAS / EMG) | `ac1(delta)` | `ac1(rmsB)` | `ac1(rmsE)` | `r(delta, x)` | `r(rmsB, x)` | `r(rmsE, x)` | `r(rmsB, |x|)` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `CONST_00` | ST7011 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | -0.0220 | +0.0011 | -0.0105 | n/a | n/a | n/a | n/a |
| `CONST_01` | ST7022 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | +0.0095 | -0.0020 | +0.0002 | n/a | n/a | n/a | n/a |
| `CONST_02` | ST7041 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | -0.0108 | -0.0026 | +0.0072 | n/a | n/a | n/a | n/a |
| `CONST_03` | ST7052 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | -0.0237 | +0.0312 | +0.0058 | n/a | n/a | n/a | n/a |
| `S1_00` | ST7011 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | +0.0501 | +0.0311 | +0.0119 | +0.163 | +0.178 | +0.060 | -0.055 |
| `S1_01` | ST7022 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | -0.0041 | +0.0640 | +0.0284 | -0.023 | +0.256 | +0.143 | -0.013 |
| `S1_02` | ST7041 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | +0.1017 | +0.0264 | +0.0140 | +0.318 | +0.132 | -0.107 | -0.039 |
| `S1_03` | ST7052 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | +0.0048 | +0.0481 | -0.0168 | +0.063 | +0.233 | -0.013 | -0.036 |
| `IID_00` | ST7011 | 0 | `0.0000, 0.0000` / `0.0000, 0.0000` | +0.0024 | -0.0053 | +0.0285 | +0.171 | +0.192 | +0.092 | -0.080 |

### Mixing-rule properties affecting readability and interpretation
1. **No temporal leakage beyond `x`**: All four `CONST` records and `IID_00` show near-zero lag-1 autocorrelation (`|ac1| <= 0.031`, within `~2/sqrt(6000) = 0.026` sampling noise).
2. **Unit-RMS pool scaling still transmits `x` via mean per-token RMS (`r = +0.13` to `+0.26`)**: Scaling each pool to unit RMS equalizes $E[\mathrm{RMS}^2] = 1$, not $E[\mathrm{RMS}]$. Because wake BAS tokens are much heavier-tailed in RMS (`max/median = 3.0–27.8`) than N3 tokens (`2.0–2.6`), Jensen's inequality leaves $E[\mathrm{RMS}_D] > E[\mathrm{RMS}_W]$, so per-token BAS RMS correlates positively with `x` in every `S1` record (`+0.132` to `+0.256`) and in `IID_00` (`+0.192`). This makes `x` readable from amplitude statistics as well as spectrum (especially in `ST7022` and `ST7052`, where single-token `r(delta, x)` is weak, `-0.023` and `+0.063`, while `r(rmsB, x)` is `+0.256` and `+0.233`).
3. **BAS-only 2% RMS trimming leaves large EMG outliers**: `make_sources.py:34–38` trims by BAS RMS only. Consequently, EMG pools retain extreme spike tokens (`max/median = 168.2` in `ST7052` W, `52.8` in `ST7052` D, `37.4` in `ST7022` W, `35.6` in `ST7041` D, `27.3` in `ST7011` W). Pool-RMS normalization divides by an outlier-inflated RMS, compressing typical EMG tokens and lowering EMG signal-to-noise (useful context when interpreting `ONEEMG` performance).
4. **`ST7041` EMG polarity reversal**: `ST7041` has higher pre-norm EMG RMS (`1.759` vs `1.342`) and higher `20–60 Hz` EMG power (`0.169` vs `0.107`) in N3 than in wake, flipping `r(rmsE, x)` to `-0.107` (opposite to `ST7011` `+0.060` and `ST7022` `+0.143`). On `ONEEMG`, `ST7041` records (`ONEEMG_02`, `ONEEMG_06`) may therefore invert or weaken relative to the other three sources.
5. **Shared `(iw, idp)` across channels**: Using one wake index and one N3 index per token across all 3 BAS channels and EMG preserves real within-token cross-channel coherence (e.g., synchronized delta across Fpz-Cz/Pz-Oz, eye movement + EMG tone in wake), which is physiologically realistic and ensures `BAS` and `EMG` carry coherent stage tokens without introducing any cross-token temporal correlation.
6. **Bounded sigmoid mixing (`K_MIX = 1.5`)**: `w = 1/(1 + exp(-1.5 x))` saturates at large `|x|` (`w = 0.182/0.818` at `x = ±1`, `0.047/0.953` at `x = ±2`), so the mixing rule itself acts like a `tanh`-like bounded observation map (expected to induce negative `d2` bias on readouts linear in `w`). Also `x > 0` corresponds to N3 and `x < 0` to wake (reversed sign vs real-data wake-positive convention).

---

## 1c. Bugs

- **Critical / signal-altering bugs**: None.
- **Minor documentation discrepancy**: `DESIGN.md:35` and `make_corpus.py:65` describe `S1fast` (`dt = 0.1` time units per 5-s token) as having a "50-s relaxation". That is the unit-rate OU relaxation time (`1` time unit = `50 s`); `S1`'s exact slowest inter-well timescale is `t2 = 17.60` time units = `880 s` (`14.7 min`), and its local well relaxation time `1/(2a) = 0.5` units = `25 s`.
