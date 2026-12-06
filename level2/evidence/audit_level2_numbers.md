# Independent Number Audit: Level 2 Methods, Results, and Figures

Audited files:
- `paper-2/manuscript/sections/04b_methods_level2.md`
- `paper-2/manuscript/sections/06b_results_level2.md`
- `paper-2/manuscript/figures/fig_l2_1_chain.png`
- `paper-2/manuscript/figures/fig_l2_2_fidelity.png`
- `paper-2/manuscript/figures/fig_l2_3_recovery.png`
- `paper-2/manuscript/figures/fig_l2_4_nulls_calib.png`

Sources verified against (recomputed with pandas/numpy):
- `paper-2/level2/results/{fidelity, readout_summary, readout_diagnostics, noshared_xemg, nis_qscan_syn, nis_qscan_syn_rc, km_records, km_pooled, classification, trend, calibration, latent_sd}.csv`
- `paper-2/level2/results/readouts_info.json`
- `paper-2/level2/manifest.csv`, `paper-2/level2/manifest_composed.csv`
- `/tmp/l2/src/{ST7011, ST7022, ST7041, ST7052}.npz`, `/tmp/l2/emb/S1_00.npz`
- `paper-2/manuscript/evidence/facts_realdata.md`

---

## Summary of verdicts

- **Total items audited**: 116
- **OK**: 103
- **WRONG / DISCREPANCY**: 10 (covering 12 manuscript locations, including rounding errors, range errors, split/metric mismatches, a wrong figure citation, and an unflagged estimator switch)
- **AMBIGUOUS / CLARIFY**: 3 (minor wording/count precision items)

---

## Discrepancies requiring correction

| # | Location (quote) | Value in text | Value from source | Verdict |
|---|---|---|---|---|
| 1 | `06b_results_level2.md:5` — `"By group, the full ridge reached 0.96 on S1 and S3 and 0.90 on N0 and S2 (Figure L2-1D)."` | `0.96 on S1`, `(Figure L2-1D)` | `fidelity.csv` (`eval`): `oracle` median `|r|` is **`0.9652` (rounds to `0.97`, matching Fig L2-2A)** on S1, `0.963` (`0.96`) on S3, `0.896` (`0.90`) on N0, `0.898` (`0.90`) on S2. Group medians are shown in **Figure L2-2A** (Fig L2-1D is single record `S1_00`, where oracle `r = +0.97`). | **WRONG** (rounding + wrong figure ref) |
| 2 | `06b_results_level2.md:17` — `"At q = 1, all 5 seeds agreed with the medoid seed (pairwise r 0.877 to 0.994)."` | `0.877 to 0.994` (attributed to medoid pairs) | `readouts_info.json` (`psi_syn_rc`, medoid seed 0): all 10 seed pairs span **`0.877 to 0.994`**; the 4 pairs **with the medoid** span **`0.935 to 0.994`**. | **WRONG** (wording/range mismatch) |
| 3 | `06b_results_level2.md:47` — `"median r −0.68 for ST7011, 0.87 for ST7022, 0.80 for ST7041 and −0.79 for ST7052 (30 records each). ... Record centring removed the offset (between share 0.030), and the median r became 0.79 to 0.80 for every source night."` | `−0.68, 0.87, 0.80, −0.79` (30/source); `0.79 to 0.80` | Those exact values come from the **120 manifest non-CONST records** (`30` per source, **including the 16 training records** and excluding the 24 composed records). On the **128 evaluation records** (`32` per source) used in the rest of the section (and for `between share 0.030` / `0.936`), `psi_syn` medians are **`−0.67` (ST7011), `0.91` (ST7022), `0.79` (ST7041), `−0.79` (ST7052)**, and `psi_syn_rc` medians are **`0.79 to 0.84`** (`0.84, 0.84, 0.80, 0.79`). | **WRONG** (split mismatch: includes training, excludes composed) |
| 4 | `06b_results_level2.md:47` — `"The q = 1 seeds agreed with the medoid only up to sign (pairwise |r| 0.842 to 0.993)."` | `0.842 to 0.993` (attributed to medoid pairs) | `readouts_info.json` (`psi_syn`, medoid seed 3): all 10 seed pairs span **`0.842 to 0.993`**; the 4 pairs **with the medoid** span **`0.895 to 0.993`**. | **WRONG** (wording/range mismatch) |
| 5 | `06b_results_level2.md:51` — `"When the hidden state drove only the brain-activity block, the EMG ridge correlated 0.04 with x and the brain-activity ridge 0.96. When it drove only EMG, the brain-activity ridge gave 0.00, the EMG ridge 0.83 and the full ridge 0.35."` | `0.04` (`ONEBAS`, EMG ridge), `0.00` (`ONEEMG`, BAS ridge) | Prose reports **median signed `r`** (`+0.0447`, `+0.0042`), whereas **Figure L2-2A** reports **median `|r|`** (**`0.05`** for `Oracle (EMG)` on `ONEBAS`, **`0.02`** for `Oracle (BAS)` on `ONEEMG`). Every other correlation in the section uses `|r|` or has all-positive `r`. | **WRONG** (metric mismatch with Figure L2-2A) |
| 6 | `06b_results_level2.md:61, 69, 123` — `"barrier/D 0.64"`, Table L2-2 `"0.64"`, `"0.005, 0.64, 0.85"` | `0.64` (three places) | `classification.csv` / `trend.csv` / `calibration.csv` (`oracle`, `S1`, `level1`, lag 1): `med_barrier_over_D = 0.634945`, which rounds to **`0.63`**. | **WRONG** (rounding error, 3 locations) |
| 7 | `06b_results_level2.md:61` — `"Table L2-2 gives the drift and noise calls of the main readouts (Figure L2-3)."` | Cites `Figure L2-3` directly for Table L2-2 | **Table L2-2 uses the Level 1 estimator**, whereas **Figure L2-3 A–C use the real-data estimator (`km_real`)**, giving visibly different numbers (`S1 barrier/D`: truth raw `2.04` vs `2.17`, truth z `0.73` vs `0.61`, oracle `0.63` vs `0.48`; `S1 bistable`: `psi_syn_rc` `0/8` vs `1/8`, `psi_real_nc` `1/8` vs `2/8`; `N0/S2 d2 > 0`: oracle `3/8` vs `2/8` on S2, truth `3/8` vs `2/8` on N0). Text does not state this difference. | **WRONG** (unflagged estimator mixing between Table L2-2 and Fig L2-3 A–C) |
| 8 | `06b_results_level2.md:81` — `"The relaxation time at lag 6 was 4.25 to 4.45 times that at lag 1 in every group, including IID and CONST."` | `4.25 to 4.45` across every group | `km_records.csv` (`psi_real_nc`, `km_real`, lag 1 `relax_ratio_6_1`): across all 14 groups (as plotted in Fig L2-4B), medians span **`4.16 to 4.50`** (`S2hi = 4.160`, `N0m = 4.229`, `S3hi = 4.475`, `S1lo = 4.501`). `4.25 to 4.45` is only the subset of 7 groups in Table L2-3. | **WRONG** (range only covers Table L2-3 subset, not all 14 groups) |
| 9 | `06b_results_level2.md:81` — `"and $\psi_{syn,rc}$ also gave d2 < 0 in every record of every group."` | `every record of every group` | `km_records.csv` (`psi_syn_rc`, `km_real`, lag 1): `107/108` manifest evaluation records (`131/132` including composed) have `d2 < 0`; **1 record (`S1lo_06`) returned `d2 = NaN`** (no record had `d2 >= 0`). | **WRONG** (1 NaN fit in `S1lo_06`) |
| 10 | `06b_results_level2.md:108` — `"At lag 120, the PC1 readouts gave 229 to 322 s in N0, S1 and S1fast"` | `229 to 322 s` | `km_records.csv` (`msm`, lag 120): `pc1_real_nc` on `N0` is **`228.0 s`** (`pc1_real` is `228.7 s`, `pc1_syn_rc` `230.5 s`, `pc1_syn` `233.0 s`; max `pc1_syn` on `S1` = `321.7 s`). Across all four PC1 readouts the range is **`228 to 322 s`**. | **WRONG** (lower bound off by 1 s) |
| 11 | `06b_results_level2.md:125` — `"With the N0m reference, the oracle's S1 d0 went from 1.12 to 0.59"` | `1.12` | `calibration.csv` (`S1`, `oracle`, `d0`): `raw = 1.114941`, which rounds to **`1.11`** (`cal_ou = 0.589259` -> `0.59`, OK). | **WRONG** (rounding error) |

### Minor wording / count-precision items (AMBIGUOUS / CLARIFY)

| # | Location (quote) | Value in text | Value from source | Verdict |
|---|---|---|---|---|
| A1 | `04b_methods_level2.md:41` vs `:52` — `"The 104 manifest records with index 00 to 07"` vs `"the 108 manifest records with index 00 to 07"` | `104` vs `108` | Manifest has `108` records with index `00–07`, of which `104` are non-CONST (`4` are `CONST`). Consistent with the trailing clause `"with a hidden state"`, but saying `"The 104 non-CONST manifest records with index 00 to 07"` removes any apparent contradiction with line 52. | **AMBIGUOUS** |
| A2 | `06b_results_level2.md:104` — `"Under the jump rule it was called jump-bearing in 8/8 records of every group except IID (7/8). The truth was called jump-bearing in 0/8 records of every group."` | `8/8`, `0/8` for every group | `CONST` has **4 records** (`4/4` for `psi_syn`, `0/4` for truth), while all other 13 groups have 8 records (`8/8` / `0/8`). | **AMBIGUOUS** |
| A3 | `06b_results_level2.md:125` — `"The anchored S3 jump rates of the encoder readouts were 0.045 to 0.088 at S3lo and 0.049 to 0.136 at S3hi"` | `0.045 to 0.088`, `0.049 to 0.136` | Matches `calibration.csv` **`lam_km`** for the four main encoder readouts (`oracle`, `psi_syn_rc`, `psi_real_nc`, `pc1_real`: `0.0446–0.0882` at `S3lo`, `0.0487–0.1362` at `S3hi`). Worth naming the KM jump-rate estimator (`lam_km`) since `flag_excess` is also in `calibration.csv`. | **AMBIGUOUS** |

---

## Complete item-by-item verification table

### `04b_methods_level2.md`

| Location (quote) | Value in text | Value from source | Verdict |
|---|---|---|---|
| L5: `"four placebo nights ... (ST7011, ST7022, ST7041, ST7052)"` | 4 nights | `/tmp/l2/src/*.npz`: ST7011, ST7022, ST7041, ST7052 | OK |
| L9: `"128 Hz"`, `"5-s tokens"`, `"2% of tokens"` | 128 Hz, 5 s, 2% | `make_sources.py`: 128 Hz, 640 samples, top 2% BAS RMS trimmed | OK |
| L9: `"323 to 1,199 wake tokens and 776 to 1,669 N3 tokens"` | 323–1,199 W; 776–1,669 D | `/tmp/l2/src/*.npz`: W = `323, 444, 652, 1199`; D = `776, 799, 1058, 1669` | OK |
| L11: `"0.02 time units per token, so that one time unit was 250 s"`, `"6,000 tokens (8.33 h, 120 time units)"` | 0.02, 250 s, 6000, 8.33 h, 120 | `manifest.csv`: `dt=0.02`, 5 s / 0.02 = 250 s, `6000*5/3600 = 8.333 h`, `6000*0.02 = 120` | OK |
| L15: `"5-min window slid by one token, centre token, 512 dimensions"` | 5 min, 512 | `facts_realdata.md`: 60 tokens (300 s), index 30, 512 dims | OK |
| L19: `"124 encoded records"`, `"Records 08 to 11 of S1, N0, S2 and S3 (16 records)"` | 124 total, 16 train | `manifest.csv`: 124 rows; `readouts_info.json`: 16 train records | OK |
| Table LM-1 (L21–35): group sizes & parameters (`S1` 12 D=0.125; `N0` 12 D=0.5; `S2` 12 d2=0.1; `S3` 12 rate 0.05 SD 0.8; `N0m` 8; `IID` 8; `CONST` 4; `S1lo/hi` 8+8 D=0.0833/0.25; `S2lo/hi` 8+8 d2=0/0.2; `S3lo/hi` 8+8 rate 0.025/0.1; `S1fast` 8 dt=0.1, 50 s/unit, 880 s vs 4,400 s) | All Table LM-1 values | `manifest.csv` + `km_records.csv` `t2_exact_s` (`4400.12`, `880.02`) | OK |
| L41: `"first 30 and last 29 tokens"`, `"104 manifest records with index 00 to 07 and the 24 composed records (8 per set) ... 128 evaluation records with a hidden state"` | 30, 29, 104, 24, 128 | `manifest.csv` (104 non-CONST eval + 4 CONST = 108) + `manifest_composed.csv` (24 = 3×8) = 128 | AMBIGUOUS (see A1) |
| L43: `"dimensions 0 to 127"`, `"384 to 511"`, `"penalty (0.01 to 10^4)"` | 0–127, 384–511, 0.01–10⁴ | `readouts_info.json` `loro_r` keys: `0.01` to `10000.0` | OK |
| L44: `"16-component PCA"`, `"50,000 lag-1 pairs from 13 records, 3 validation records, q = 1, 2, 3, 4, 6, 8, 12, 16 with 3 seeds each, and 5 seeds at q = 1"` | 16, 50000, 13/3, q grid, 3 & 5 seeds | `readouts_info.json` (`n_train_pairs=50000`, 3 `val_records`, 5 `q1_range_frac` keys) + `nis_qscan_syn_rc.csv` (24 rows = 8×3) | OK |
| L52: `"108 manifest records with index 00 to 07 and the 24 composed records"`, `"lags 1, 2, 4 and 6"`, `"20 quantile states and lags 1, 2, 4, 6, 30 and 120"` | 108, 24, lags | `km_records.csv`: 132 eval records (108 + 24), lags `[1, 2, 4, 6, 30, 120]` | OK |
| L56: `"2 × 0.0027"` | 2 × 0.0027 | Gaussian `P(|Z|>3) = 0.00270` | OK |

### `06b_results_level2.md`

| Location (quote) | Value in text | Value from source | Verdict |
|---|---|---|---|
| L5: `"median of 0.922 on the 128 evaluation records ... (pooled r 0.902; leave-one-record-out r on training 0.894)"` | 0.922, 0.902, 0.894 | `readout_summary.csv`: `0.9221`, `0.9021`; `readouts_info.json`: `0.8945` | OK |
| L5: `"brain-activity block alone gave 0.919 and the EMG block alone 0.680 (leave-one-record-out 0.889 and 0.632)"` | 0.919, 0.680, 0.889, 0.632 | `readout_summary.csv`: `0.9188`, `0.6800`; `readouts_info.json`: `0.8895`, `0.6319` | OK |
| L5: `"By group, the full ridge reached 0.96 on S1 and S3 and 0.90 on N0 and S2 (Figure L2-1D)."` | 0.96 on S1, Fig L2-1D | `fidelity.csv`: S1 **`0.965` (`0.97`, as in Fig L2-2A)**, S3 `0.963`, N0 `0.896`, S2 `0.898`; should cite **Figure L2-2A** | **WRONG** (#1) |
| L7: `"On IID records ... ridge fell to 0.76 ... 0.76 with the centre token's x and 0.35 with the 5-min moving mean of x. Its lag-1 autocorrelation was 0.25, against 0.005 for x."` | 0.76, 0.35, 0.25, 0.005 | `readout_diagnostics.csv` (IID): `oracle_x=0.7592`, `oracle_xs60=0.3471`, `ac1_oracle=0.2521`, `ac1_x=0.0052` | OK |
| L7: `"On the other 96 evaluation records (excluding the composed sets), the ridge correlated more with the 5-min mean of x than with x itself in every record (median 0.955 against 0.935)."` | 96, 96/96, 0.955, 0.935 | `readout_diagnostics.csv`: n=96, 96/96, `0.9545` vs `0.9355` | OK |
| Fig L2-1 caption (L11): `"n = 6,000 tokens, r = 0.58"` | 6,000, 0.58 | Recomputed on `S1_00`: `r = 0.5834`; Fig L2-1D labels `r = +0.97`, `0.00`, `+0.81` match `fidelity.csv` (`0.967`, `-0.002`, `0.812`) | OK |
| L15: `"PC1 ... median |r| with x was 0.04 to 0.05 ... lag-1 autocorrelation was 0.03 to 0.06, against 0.986 for x, and it correlated with the embedding norm at |r| 0.52 to 0.60."` | 0.04–0.05, 0.03–0.06, 0.986, 0.52–0.60 | `readout_summary.csv`: `0.0390–0.0504`; `readout_diagnostics.csv`: `ac1` `0.0284–0.0593` vs `0.9859`, `|norm|` `0.5183–0.5980` | OK |
| L17: `"psi_{syn,rc} tracked x at a median of 0.801 and a pooled r of 0.786, with r > 0 on all 128 evaluation records."` | 0.801, 0.786, 128/128 | `readout_summary.csv` & `fidelity.csv`: `0.8005`, `0.7863`, `128/128` | OK |
| L17: `"range normalisation ... peaked at q = 4 (1.135); with SD normalisation it peaked at q = 1 (1.527). At q = 1, the SD across 3 seeds was 0.685. One run (q = 2) collapsed and was excluded."` | q=4 (1.135), q=1 (1.527), SD 0.685, 1 collapsed (q=2) | `nis_qscan_syn_rc.csv` & `readouts_info.json`: `1.1352`, `1.5272`, `0.6846`, collapsed `q=2, seed=1, range_frac=0.0075` | OK |
| L17: `"At q = 1, all 5 seeds agreed with the medoid seed (pairwise r 0.877 to 0.994)."` | `0.877 to 0.994` (medoid) | `readouts_info.json`: all 10 pairs `0.877–0.994`; medoid (seed 0) pairs **`0.935–0.994`** | **WRONG** (#2) |
| Table L2-1 (L19–35): all 13 rows × 4 columns + caption `0.162` for `x` between share | All 53 cells | `readout_summary.csv` & `fidelity.csv`: every single cell matches to reported decimals | OK |
| L43: `"ST7011 and n1 ... reproduced the stored ψ to within 1.5 × 10⁻⁴ and PC1 to within 3 × 10⁻¹¹"` | 1.5×10⁻⁴, 3×10⁻¹¹ | `readouts_info.json` `real_check`: max psi diff `1.504e-4`, max pc1 diff `2.910e-11` | OK |
| L43: `"uncentred ruler ... median within-record SD of 0.054 and a median mean of −2.36 ... median |r| of 0.107 ... PC4 (training |r| 0.529)"` | 0.054, −2.36, 0.107, PC4 0.529 | `fidelity.csv` (`psi_real`): `0.0544`, `-2.3562`, `0.1075`; `readouts_info.json`: PC4, `0.529` | OK |
| L43: `"night-centred ruler ... tracked x at 0.742 with r > 0 on every record. Here x lay on its PC2 (training |r| 0.672)."` | 0.742, 128/128, PC2 0.672 | `fidelity.csv` (`psi_real_nc`): `0.7421`, `128/128`; `readouts_info.json`: PC2, `0.672` | OK |
| L47: `"93.6% of its variance lay between records ... high median |r| (0.795) ... pooled r of 0.086 ... between share 0.030 ... 98.8% of its variance between nights"` | 93.6%, 0.795, 0.086, 0.030, 98.8% | `readout_summary.csv`: `0.9359`, `0.7947`, `0.0863`, `0.0304`; `facts_realdata.md:59`: `98.8%` | OK |
| L47: `"median r −0.68 for ST7011, 0.87 for ST7022, 0.80 for ST7041 and −0.79 for ST7052 (30 records each) ... median r became 0.79 to 0.80 for every source night"` | −0.68, 0.87, 0.80, −0.79 (30/src); 0.79–0.80 | `fidelity.csv`: those are on 120 manifest non-CONST records (incl. train); on 128 eval records (32/src): **`−0.67, 0.91, 0.79, −0.79`** and **`0.79 to 0.84`** | **WRONG** (#3) |
| L47: `"The q = 1 seeds agreed with the medoid only up to sign (pairwise |r| 0.842 to 0.993)."` | `0.842 to 0.993` (medoid) | `readouts_info.json`: all 10 pairs `0.842–0.993`; medoid (seed 3) pairs **`0.895–0.993`** | **WRONG** (#4) |
| L51: `"ONEBAS: EMG ridge 0.04, BAS ridge 0.96; ONEEMG: BAS ridge 0.00, EMG ridge 0.83, full ridge 0.35; psi_syn_rc 0.59, real nc psi 0.36"` | 0.04, 0.96; 0.00, 0.83, 0.35; 0.59, 0.36 | `fidelity.csv`: signed `r` gives `0.045, 0.004`, while **Figure L2-2A (`|r|`)** shows **`0.05`** and **`0.02`**; all other values match both (`0.964, 0.829, 0.355, 0.593, 0.357`) | **WRONG** (#5) |
| L51: `"NOSHARED: median corr between paths 0.22; psi_syn_rc & real nc psi 0.91 & 0.79 (vs BAS), 0.41 & 0.47 (vs EMG); EMG ridge 0.83 (vs EMG), 0.19 (vs BAS)"` | 0.22; 0.91, 0.79; 0.41, 0.47; 0.83, 0.19 | `noshared_xemg.csv`: `0.216, 0.911, 0.794, 0.413, 0.467, 0.829, 0.185` | OK |
| L55: `"S1 gave barrier/D 2.04 (exact 2) and d0 0.127 (exact 0.125), bistable in 8/8. S1lo and S1hi gave 2.52 and 0.82 (exact 3 and 1). S2 gave d2 0.094 (exact 0.1), positive in 8/8. S3 jump hit rate was 0.87."` | 2.04, 0.127, 8/8; 2.52, 0.82; 0.094, 8/8; 0.87 | `classification.csv` (`truth_raw`, `level1`, lag 1): `2.038, 0.1273, 8/8; 2.521, 0.819; 0.0937, 8/8; 0.8661` | OK |
| L57: `"z-scored truth gave S1 barrier/D 0.73, bistable in 6/8. S1 trend Spearman +0.20 (p 0.36), against −0.76 uncentred. S2 d2 0.090."` | 0.73, 6/8; +0.20 (0.36) vs −0.76; 0.090 | `classification.csv` & `trend.csv`: `0.732, 6/8; +0.195 (0.360) vs -0.759; 0.0903` | OK |
| L57: `"pooled with one mean and SD, barrier/D rose to 1.61 for the truth and 1.38 for the oracle. Centred before pooling: 0.04 and 0.06."` | 1.61, 1.38; 0.04, 0.06 | `km_pooled.csv` (`level1`, lag 1, `S1`): `truth` `1.609 / 0.036`, `oracle` `1.383 / 0.056` | OK |
| L57: `"real-data estimator, S1 density closure R2 was 0.80 uncentred truth, 0.22 z-scored truth, 0.27 night-centred real psi, 0.36 on real nights."` | 0.80, 0.22, 0.27, 0.36 | `km_records.csv` (`km_real`, lag 1, `S1`): `0.797, 0.219, 0.265`; `facts_realdata.md:82`: `0.36` | OK |
| L61: `"Table L2-2 gives the drift and noise calls of the main readouts (Figure L2-3)."` | Unqualified ref to Fig L2-3 | Table L2-2 is `level1`; **Fig L2-3 A–C are `km_real`** (different values) | **WRONG** (#7) |
| L61, L69, L123: `"oracle ... barrier/D 0.64"` | `0.64` (3 places) | `classification.csv` (`oracle`, `S1`, `level1`, lag 1): `0.634945` -> **`0.63`** | **WRONG** (#6) |
| L61 & Table L2-2 (L65–73): all remaining cells (`N0m bistable 3/8` oracle & `psi_syn`; `S2 d2 > 0` `3/8`, `-0.020`; `psi_syn_rc` `-5.33`; `psi_real_nc` `1/8`, `-1.28`; `PC1` `8/8`, `2.17 to 2.65`; `N0` F-test `8/8` oracle/`psi_syn_rc`/`psi_real_nc`, `7/8` `pc1_real`, `0/8` z-scored truth) | All other L61 & Table L2-2 values | `classification.csv` (`level1`, lag 1): exact match (`pc1` S2 medians `2.165–2.654`; `qsig` `8/8, 8/8, 8/8, 7/8, 0/8`) | OK |
| L81: `"d2 was negative in 8/8 records of every dynamic group, in 7/8 IID records and in 3/4 CONST records. z-scored truth gave d2 < 0 in 0/8 S2 and S2hi and 3/8 to 8/8 other dynamic groups, medians within ±0.001; night-centred real psi −0.004 to −0.006; real nights 94%."` | 8/8, 7/8, 3/4; 0/8, 3/8–8/8, ±0.001; −0.004 to −0.006; 94% | `km_records.csv` (`km_real`, lag 1): exact match (`truth` med `d2` in `[-0.00055, +0.00067]`; `psi_real_nc` `[-0.00591, -0.00367]`); `facts_realdata.md:80`: `94%` | OK |
| L81: `"The relaxation time at lag 6 was 4.25 to 4.45 times that at lag 1 in every group, including IID and CONST."` | `4.25 to 4.45` | `km_records.csv` (`psi_real_nc`, `km_real`): across all 14 groups **`4.16 to 4.50`** (`S2hi=4.160`, `S1lo=4.501`) | **WRONG** (#8) |
| L81: `"uncentred and z-scored truth 0.81 to 1.07; oracle 3.5 to 5.7; psi_syn_rc 2.2 to 3.4; real CAP 1.76 (625 vs 356 s), telemetry 2.12 (341 vs 161 s); IID truth 5.0 & 30.0 s; PC1 5.1 to 5.4 s & 29 to 30 s"` | All values | `km_records.csv` (`0.811–1.071`, `3.49–5.74`, `2.17–3.40`, `5.0/30.0`, `5.08–5.36` & `29.02–30.39`); `facts_realdata.md:74–75`: `625/356=1.756`, `341/161=2.118` | OK |
| L81: `"and $\psi_{syn,rc}$ also gave d2 < 0 in every record of every group."` | every record | `km_records.csv`: `107/108` manifest eval (`131/132` incl. composed); **`S1lo_06` is `NaN`** | **WRONG** (#9) |
| Table L2-3 (L87–96): all 8 rows × 6 columns | All 48 cells | `km_records.csv` (`psi_real_nc`, `truth`, `km_real`) + `facts_realdata.md`: exact match | OK |
| L104: `"S3 had 0.72 true jumps/h. z-scored truth hit 0.87, 1.6 false flags/h. Every encoder readout except psi_syn_rc had median hit rate 0. psi_syn_rc hit 0.41, flagged 439/h (61%). psi_syn flagged 8.7 to 15.5/h in S3, N0, S1, S2, CONST (10.3), IID (8.7). night-centred real psi flagged 5.3 in S3, 3.3 in N0, 1.4 in CONST."` | All values | `km_records.csv` (`km_real`, lag 1): `0.720, 0.866, 1.576; 0.411, 438.55, 60.9%; 8.73–15.52, 10.30, 8.73; 5.33, 3.33, 1.39` | OK |
| L104: `"jump-bearing in 8/8 records of every group except IID (7/8). The truth was called jump-bearing in 0/8 records of every group."` | `8/8`, `0/8` | `classification.csv` (`km_real`, lag 1): `CONST` has 4 records (`4/4` / `0/4`) | AMBIGUOUS (see A2) |
| L108: `"At lag 30 (150 s), truth 0.74 of exact in S1, 1.02 in N0. Oracle & psi_syn_rc: 1.74 & 1.82 in N0, 1.61 & 1.65 in S1fast; separated S1 from S1fast by 2.5 & 1.9 (exact 5). night-centred real psi 860 & 631 s; real PC1 73 to 74 s; IID truth 56 s."` | All values | `km_records.csv` (`msm`, lag 30): `0.736, 1.017; 1.740, 1.818; 1.611, 1.646; 2.454, 1.866; 859.5, 631.2; 72.6–74.2; 56.5` | OK |
| L108: `"At lag 120, the PC1 readouts gave 229 to 322 s in N0, S1 and S1fast, and the IID truth gave 228 s."` | `229 to 322 s`, `228 s` | `km_records.csv` (`msm`, lag 120): `pc1_real_nc` `N0 = 228.0 s`, so range across PC1 readouts is **`228 to 322 s`** (`IID truth = 228.2 s`, OK) | **WRONG** (#10) |
| Table L2-4 (L112–119): all 6 rows × 6 columns | All 36 cells | `km_records.csv` (`msm`, lag 1 & 30): exact match (`pc1_real` N0 lag 1 = `2.459 -> 2`) | OK |
| L123: `"S1: uncentred truth barrier/D (−0.76) and d0 (+0.94); oracle barrier/D (0.005, 0.64, 0.85; +0.38, p 0.07); psi_syn (+0.50, p 0.01); truth t2 (2,750, 3,240, 1,277 vs 12,420, 4,400, 1,336). S2: truth d2 (−0.016, 0.090, 0.184; 0.94); oracle (−0.105, −0.020, −0.047; 0.38); real PC1 (2.10, 2.17, 2.18; 0.06); psi_syn_rc (−5.53, −5.33, −5.28; 0.16). S3: truth (2.24, 2.24, 2.97); real nc psi (4.5, 5.3, 6.2; 0.42, p 0.04) vs 0.36, 0.72, 1.44."` | All values (except `0.64`) | `trend.csv`: every value matches except oracle S1 `0.6349 -> 0.63` (logged as #6) | OK (except #6) |
| L125: `"oracle's S1 d0 went from 1.12 to 0.59, and psi_syn_rc, real nc psi, real PC1 to 0.62 to 0.83 (exact 0.125). Calibrated barrier/D of oracle 1.04. S2 d2 calibrated −0.03 to 0.05. Anchored S1 d0 oracle 0.20, 0.13 (0.083, 0.25); anchored S2 d2 oracle 0.015, 0.073; anchored S3 jump rates 0.045–0.088 & 0.049–0.136; anchored S2 d0 0.49–0.55; truth flag excess −0.042 to 0.000."` | `1.12` + all other values | `calibration.csv`: oracle S1 raw `d0 = 1.1149 ->` **`1.11`** (#11); all other values exact (`0.589`, `0.619–0.828`, `1.039`, `-0.028 to +0.051`, `0.203/0.131`, `0.015/0.073`, `0.045–0.088`, `0.049–0.136`, `0.491–0.545`, `-0.042 to 0.000`) | **WRONG** (#11) / AMBIGUOUS (A3) |

### Figures (`fig_l2_1` to `fig_l2_4`)

| Figure | Check | Verdict |
|---|---|---|
| `fig_l2_1_chain.png` | Panel C `r = 0.58` matches recomputed `0.5834` (`n = 6,000`); Panel D `S1_00` correlations (`+0.97`, `0.00`, `+0.81`) match `fidelity.csv` (`+0.967`, `-0.002`, `+0.812`). | OK |
| `fig_l2_2_fidelity.png` | Panel A heatmap matches `fidelity.csv` median `|r|` per group (`Oracle (all)` S1 = `0.97`, `ONEBAS` EMG = `0.05`, `ONEEMG` BAS = `0.02`); Panel B bars/dots match `readout_summary.csv`. **Disagrees with prose** at L5 (`0.96` vs `0.97`) and L51 (`0.04`/`0.00` signed `r` vs `0.05`/`0.02` `|r|`), logged as #1 and #5. | OK (prose needs sync) |
| `fig_l2_3_recovery.png` | Panels A–C match `classification.csv` (`km_real`, lag 1), Panel D matches `msm` lag 30 `t2_ratio_exact`, Panel E matches `km_real` S3 `hit_rate` and `flag_rate_per_h`. **Caption correctly notes real-data estimator**, but prose L61 cites Fig L2-3 alongside Table L2-2 (`level1`) without flagging the estimator switch (#7). | OK (prose L61 needs note) |
| `fig_l2_4_nulls_calib.png` | Panels A–B match `km_records.csv` (`km_real`, all 14 groups; Panel B clearly shows `S2hi` at `4.16` and `S1lo` at `4.50`, exposing prose L81's `4.25 to 4.45` error #8); Panels C–D match `trend.csv` (`level1`, lag 1); Panel E matches `calibration.csv` (`S1` `d0`). | OK (prose L81 needs sync) |
