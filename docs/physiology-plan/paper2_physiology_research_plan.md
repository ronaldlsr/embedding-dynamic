# Physiology manuscript: research plan

Working title: "What does a learned sleep coordinate measure? Validation against regional slow-wave organization".

This is a plan. Nothing in it had been run when it was written. Evidence for statements about the repository and data is in `paper2_physiology_reconnaissance.md` (cited below as "Recon" with a section number). Decisions that need the investigator are collected in `paper2_physiology_open_questions.md` (cited as Q1, Q2, ...).

**Naming note.** In this repository "Paper 2" means the calibration manuscript. This plan is for the separate physiology manuscript (Recon 3).

**Update, 14 December 2026.** After the plan was written, six development participants of ANPHY-Sleep were downloaded and the parts of Gate 0 that need no environment change were run. The findings are in Recon 11 and `physiology/results/gate0/gate0_partial_report.md` ("Gate 0 report"). Rows changed because of them are marked "revised". The reference, the channel list and a 60 Hz notch are now open decisions (Q5, Q23); the recommendations below are proposals until they are confirmed.

**Second update, 14 December 2026.** The packages were installed on approval. The telemetry regression passed (Gate 0 criterion c), and Branch A was run on the six development nights under five front-end variants (Gate 0 report 3.10, 3.11). The recommendation for the Branch A reference and notch has changed as a result; see the rows marked "revised twice".

**Third update, 14 December 2026.** The recommended defaults were adopted on the investigator's instruction (`paper2_physiology_decisions.md`), and Gate 1 was run on the six development nights. **The primary target `Q_w` fails the reliability criterion** (0.18 against 0.6), under the specification and under every variant named in section 3.2. Nothing in this plan has been changed in response: the choice of what to do is the investigator's (Q26). Until it is made the detector is not locked and no learned quantity is joined to an ANPHY slow-wave table. See `physiology/results/gate1/gate1_report.md`.

**Fourth update, 14 December 2026.** The investigator chose the front-minus-back contrast of slow-wave power over the 325 s support as the primary target. Sections 3 and 6 are to be read with that outcome in place of `Q_w`; the exact definition, models and hypotheses are in `physiology/results/gate1/analysis_plan.md`. `Q_w` and participation density are secondary targets. The working title's "regional slow-wave organization" still fits; "participation" no longer describes the primary claim.

## 1. Position at the start

| Item | State |
|---|---|
| ANPHY-Sleep, the intended high-density cohort | Not on disk when the plan was written. Revised: 6 development participants of 29 are on disk and audited; the 23 evaluation participants are not downloaded (Recon 11) |
| Sleep-EDFx | On disk, two midline bipolar EEG derivations. Supports rehearsal and non-spatial targets only (Recon 4.2) |
| Frozen encoder and two CAP rulers | On disk and applicable to new recordings (Recon 4.5, 6.3) |
| Environment | Could not run the encoder or the ruler when the plan was written (Recon 2.3). Revised: packages installed; the committed telemetry readouts are reproduced to 2.6e-4 (Gate 0 report 3.10) |
| 512-d embeddings and PCA16 series | Not on disk when the plan was written (Recon 4.1). Revised: embeddings cached for the 44 telemetry nights and, under five front ends, for the six ANPHY development nights |
| Slow-wave feature code | None exists (Recon 8) |

## 2. Scientific aims

**Primary question.** Within a night, does a frozen SleepFM-derived scalar coordinate ψ carry information about regional slow-wave organization that is not already carried by sleep stage, elapsed sleep time, recording quality and conventional global slow-wave measures?

**Secondary questions.**

1. Does a regularized multidimensional readout (PCA16) carry such information where the scalar does not, and how much is lost by reducing to one dimension?
2. Do the answers hold within N2 and within N3 separately, and under the prespecified changes of reference, detector threshold, artifact rule and montage?
3. Only if the primary analysis proves feasible: does the representation relate to what happens next? This is outside the minimum study (section 9).

**Stance.** "Order parameter" is a hypothesis under test. The plan does not assume any of the following:

- that a unique one-dimensional coordinate exists;
- that an embedding coordinate is a physical variable;
- that a density landscape over ψ is a free energy;
- that scalp sensors are cortical sources;
- that a significant association shows mechanism;
- that an association is prospective when the encoder saw later input.

## 3. Study design

```mermaid
flowchart TD
  subgraph branchA [Branch A: learned measurement]
    a1["Fixed clinical channel subset"] --> a2["Existing preprocessing: prepare.py"]
    a2 --> a3["Frozen SleepFM-Clinical base: embed.py"]
    a3 --> a4["Frozen CAP ruler: PCA16, scale, NIS+"]
    a4 --> a5["psi and PCA16 per 5 s token, with support interval"]
  end
  subgraph branchB [Branch B: physiological measurement]
    b1["All eligible high-density electrodes"] --> b2["Separate preprocessing and artifact rules"]
    b2 --> b3["Slow-wave detection and cross-electrode matching"]
    b3 --> b4["Q_w, event rate, amplitude, regional power per 30 s epoch"]
  end
  a5 --> t["Epoch table per participant"]
  b4 --> t
  t --> m["Models M0 to M3, participant-grouped evaluation"]
  m --> g["Gate 2 classification, Gate 3 decision"]
```

The two branches use different code, different filters and different channel sets. They are **not** statistically or biologically independent: both read the same brain during the same night, share the scalp reference and volume conduction, and share any artifact that reaches the clinical channels. The design therefore asks for *added information beyond stated baselines*, and treats shared artifact as a threat to be measured (sections 6.3 and 8).

### 3.1 Branch A, as it will be applied to a new cohort

| Step | Choice | Basis |
|---|---|---|
| Channels | A fixed, explicit list chosen before any target is computed. Recommended: F3, F4, C3, C4, O1, O2 and `EOG1`, `EOG2` as BAS (8 of 10 slots); `ECG1 − ECG2`; `ChEMG1 − ChEMG2`, `LLEG+ − LLEG-`, `RLEG+ − RLEG-`. No respiratory block. Revised: the peripheral channels are stored as single electrodes and must be differenced (Recon 11.3) | The rule-based mapper would miss most 10–10 labels and take the first ten in file order (Recon 8). Q5 |
| Reference for those EEG channels | Revised. No mastoid electrode is stored, and the stored signals appear referenced to (C3 + C4)/2, which makes stored C3 and C4 mirror images. Revised twice: the recommended primary is now P10 and P9 as reference sites, which carry little line noise, with no notch; TP10 and TP9 with a notch is the prespecified robustness variant. On the six development nights the reference site alone changes ψ little (r 0.96 to 0.99) | Recon 11.3; Gate 0 report 3.4, 3.11. Q5 |
| Line noise | Revised, new row. TP9, TP10 and 52 other channels carry 60 Hz at 10% or more of their variance, and the chin channel up to 82%; the existing low-pass at 64 Hz does not remove it. Revised twice: the released SleepFM preprocessing has no notch, and on the six development nights a notch gives no gain in stage separation while changing ψ materially (r 0.87 to 0.91 with the un-notched version). Recommended now: no notch in the primary front end, the notched variant as prespecified robustness, the choice fixed before any target is joined | Recon 11.3; Gate 0 report 3.11. Q23 |
| Preprocessing | `real-data/prepare.py::resample` unchanged: low-pass, 128 Hz, whole-night z-score, float16 | Frozen instrument |
| Encoder | `real-data/embed.py`, checkpoint sha256 `ffc9fc10…f799`, centre-token and chunk readouts | Recon 5.1 |
| Discontinuities | Each contiguous segment embedded separately. No context window may span a gap. Revised: the six files inspected are EDF+C with one segment each, so this is a check to run on every file, not a known problem | The existing reader ignores EDF+D gaps (Recon 5.1); Recon 11.3 |
| Ruler | **Night-centred CAP ruler**, `real-data/stage2_cap_global_v3_nightcentred` (seed 2), applied by the formula in Recon 6.3 with nothing refitted | See below. Q4 |
| Outputs per token | ψ, PC1, 16 PCA scores, nominal time, support start, support end, valid flag | Recon 5.4 |

Why the night-centred ruler is the recommended primary:

- The uncentred ruler's ψ is 98.8% between-night variance and places all telemetry nights near −2.4 in every stage (Recon 6.2, 6.4). It mostly identifies the recording.
- ANPHY has no respiratory channels, so its RESP block would be zero, as it was for telemetry. Night-centring removes any constant block; the uncentred ruler does not [inferred].
- In the Level 2 calibration the frozen night-centred ruler recovered the hidden state (median |r| 0.74) and the uncentred ruler did not (0.11) (Recon 6.4).

Costs of that choice, to be stated in the manuscript: night-centring uses the whole night, so ψ is not available in real time, and between-participant differences in ψ level are not interpretable. The estimand is therefore **within-night covariation** throughout.

The uncentred ruler is run as a prespecified secondary readout, not as a second primary.

### 3.2 Branch B, to be built

Nothing exists yet. The specification below sets defaults and names the choices to be settled at Gate 1. Thresholds marked † are recalled from the literature and **must be checked against the original papers before they are locked**; no validation evidence is claimed for any of them here.

| Design choice | Recommended default | Prespecified alternative | Settled at |
|---|---|---|---|
| Eligible electrodes | All scalp EEG channels with positions, minus channels unusable for the whole night | none | Gate 0 |
| Reference | Linked mastoids, as in the classical slow-oscillation detectors†. An average reference over 83 channels subtracts part of a widespread wave and would bias participation downward for the most global events [inferred]. Revised: no mastoid electrode is stored; the recommended stand-in is the mean of TP9 and TP10, whose line noise lies outside the detection band (Recon 11.3) | Average reference (robustness) | Gate 0, pending Q5 |
| Band and filter | Zero-phase band-pass about 0.5 to 4 Hz† after decimation to 100–128 Hz | 0.16 to 4 Hz, if the hardware high-pass allows | Gate 1 |
| Per-channel detection | Zero-crossing half-wave detector of the Massimini 2004 / Riedner 2007 type†: negative half-wave duration within a fixed range, negative peak and peak-to-peak amplitude above absolute thresholds | Thresholds at ±20% (robustness); per-channel relative threshold (robustness) | Gate 1 |
| Cross-electrode matching | Anchor-free: channel detections whose negative peaks fall within one short span (about 400 ms†) form one event; at most one detection per channel per event | Anchor-based: events defined on a frontal region-of-interest mean, participation counted on other channels | Gate 1 |
| Participation indicator `I_i,e` | 1 if electrode `i` has a qualifying detection in event `e` | none | fixed |
| Spatial weights `w_i` | Fixed before data are seen: area of each electrode's cell on the unit sphere, from the dataset's average positions, clipped at a stated maximum | Uniform weights (robustness) | Gate 0. Q6 |
| Valid electrodes | An electrode enters the denominator of `Q_e` only if it is artifact-free in that epoch. An epoch is eligible only if valid weight is at least 80% of total weight | 90% (robustness, "stricter artifact") | Gate 1 |
| Artifact exclusion | Branch B's own rule (amplitude, gradient and flat-line criteria per channel-epoch), fixed on development participants | The dataset's artifact matrix, where its coverage allows. It marks "artifact or not in the stage of interest", so it cannot be used blindly (Recon 4.4) | Gate 0 and Gate 1 |
| Minimum electrodes per event | 1 | 3 (robustness; removes single-electrode events) | Gate 1 |
| Aggregation window | The 30 s scoring epoch | none in the minimum study | fixed |
| Minimum events per epoch | `N_w ≥ 1`, with regression weight proportional to `N_w` up to a cap | `N_w ≥ 3` (robustness) | Gate 1 |
| Epochs with no event | `Q_w` is **missing**, never zero. Occurrence is modelled separately as the event count | none | fixed |
| Epochs lost to artifact or gaps | Missing for every target; counted in the coverage diagnostics | none | fixed |

Definitions, as in the brief:

```
Q_e = Σ_i w_i · I_i,e / Σ_i w_i        over electrodes valid during event e
Q_w = mean of Q_e over the N_w eligible events in the window
```

Rule for all Branch B development: choices are made on development participants using reliability, physiological plausibility and planted-signal tests only. **No Branch B choice may be made by looking at its association with ψ or with any embedding quantity.**

Use of an existing detector (for example YASA) was considered. It is not installed, would add scikit-learn-class dependencies, and its defaults† were tuned for single-channel clinical montages. Recommendation: a small in-repository detector with unit tests, cross-checked against an established package on a few development nights if the investigator approves the extra dependency (Q12).

### 3.3 Targets

| Target | Definition | Role |
|---|---|---|
| `Q_w` | Mean conditional spatial participation, section 3.2 | **Primary** |
| Event count | Number of eligible events in the epoch | Secondary; also the occurrence half of the primary quantity |
| Amplitude | Median peak-to-peak amplitude over participating electrodes, averaged over events | Secondary; M1 feature |
| Global slow-wave power | Log mean 0.5–4 Hz power over valid electrodes | Secondary; M1 feature |
| Regional power | Log power in prespecified regions (frontal, central, parietal, occipital, temporal) | Secondary |
| Anterior–posterior contrast | Frontal minus posterior log power; and the same for participation | Secondary |
| EOG and EMG features | Slow EOG power, chin EMG high-frequency power | Diagnostic outcomes |
| Artifact burden, valid-channel coverage | Fraction of channel-epochs flagged; valid weight fraction | Diagnostic outcomes and M0 covariates |

Diagnostic outcomes are negative controls. If ψ improves prediction of `Q_w` and also improves prediction of artifact burden by a similar amount, the `Q_w` result is not interpreted as physiology.

## 4. Cohort and split

### 4.1 ANPHY-Sleep [published; six participants verified locally]

29 healthy adults, one night each (Recon 4.4). One night per participant means participant and night are the same unit, and between-night questions cannot be asked.

Revised: an earlier version of this paragraph said that only 28 participants might be available. The OSF listing shows all 29 archives (Recon 11.2), so the counts 29, 6 and 23 stand.

### 4.2 Assessment of the six-participant development split

Recommendation: keep it. 6 development, 23 evaluation.

| Consideration | Assessment |
|---|---|
| Exposure | ANPHY has not been touched by this pipeline, so any 6 are as clean as the other 23 |
| What development must settle | Detector parameters, matching rule, artifact rule, reliability, code correctness. These need whole nights from several people, not many people. Six is adequate if generic work is done on Sleep-EDFx first |
| Power left for evaluation | With 23 participants a paired participant-level test has 80% power at two-sided 0.05 for a standardized effect of about 0.6. Moving to 8/21 raises that to about 0.64; 4/25 lowers it to about 0.58. The gain from a smaller development set is small |
| Training data for the models | Models tested on an evaluation participant are trained on the other 22 evaluation participants plus the 6 development participants (section 6.4), so development nights are not wasted |

Selection rule: sort participant identifiers, draw 6 with a fixed seed, record the rule, seed and result in a file **before any ANPHY signal or annotation is opened**. Done on 13 December at 16:16 UTC: `physiology/results/gate0/split.json` holds the seed, the full order and the six development identifiers (EPCTL14, EPCTL03, EPCTL10, EPCTL21, EPCTL27, EPCTL09). The size of 6 still awaits confirmation (Q9); it can be raised along the recorded order and cannot be lowered. No replacement of development participants on the basis of data quality, except by a rule written down beforehand (for example, "a participant with fewer than a stated number of N3 epochs is replaced by the next identifier in the seeded order", judged from the staging file alone).

### 4.3 Role of Sleep-EDFx

| Subset | Use | Limits |
|---|---|---|
| Telemetry, 44 nights | Regression test of the re-extracted ψ against the committed series. Rehearsal of the epoch table, models and nulls with non-spatial targets | Fully exposed during ruler development (Recon 7). No confirmatory claim |
| Cassette, 153 nights | Optional detector rehearsal on Fpz-Cz | 0.5 Hz hardware high-pass; respiration and EMG envelopes are out of distribution for the encoder (Recon 4.2). Not used for claims |

Sleep-EDFx cannot stand in for the high-density cohort. If ANPHY cannot be obtained, see the fallback in section 10 (Gate 0 failure).

## 5. Temporal support

Every Branch A value is stored with three times (Recon 5.4):

| Quantity | Nominal time | Support |
|---|---|---|
| Centre-token ψ or PCA16 at token `i` | `τ_i` (token start) | `[τ_i − 150 s, τ_i + 150 s)` |
| Epoch mean of six centre tokens, epoch starting at `T` | `T` | `[T − 150 s, T + 175 s)`, 325 s wide |
| Chunk readout | `τ_i` | the 5 min chunk containing `τ_i` |

Plus three whole-night dependencies: per-channel z-score, zero-phase filtering, and night-centring.

Consequences for the retrospective physiology analysis:

- An epoch's ψ is a smoothed summary of about five and a half minutes centred on the epoch. No claim finer than that is made.
- A conventional feature computed on the 30 s epoch alone would be at a disadvantage against ψ only because ψ saw more signal. M0 and M1 are therefore given the same support (section 6.2).
- Results are described as associations. The word "predict" is used only for held-out participants, not for future time.

## 6. Analysis specification

### 6.1 Unit, outcome and loss

- **Unit of observation:** the 30 s epoch, restricted to N2 and N3 for the primary analysis.
- **Unit of inference:** the participant. Epochs are never counted as independent replicates.
- **Outcome:** empirical logit of `Q_w`,
  `y = log((Q_w + ε) / (1 − Q_w + ε))`, `ε = 0.5 / K`, where `K` is the number of valid electrodes. `Q_w` is a bounded mean of proportions, and the logit keeps a linear model from predicting outside (0, 1).
- **Within-night centring:** `y` and every predictor are centred by their own night's mean over eligible epochs. This is equivalent to a participant intercept and matches the estimand (within-night covariation). It uses the held-out participant's own outcome mean. It is applied identically to every model, so it cannot favour one of them.
- **Weights:** `ω = min(N_w, cap)`, because an epoch mean over more events is more precise.
- **Loss for participant `p` and model `M`:** weighted mean squared error on the centred logit scale over that participant's eligible epochs, `L_p(M)`.
- **Effect scale:** `ΔR²_p(M_a → M_b) = (L_p(M_a) − L_p(M_b)) / L_p(null)`, where the null model predicts the night mean. This is a fraction of within-night variance and is comparable across participants.
- **Event occurrence** is analysed separately as the per-epoch count with a Poisson deviance loss and the same model ladder. It is a secondary analysis.

An alternative primary loss (fractional-logit quasi-likelihood on `Q_w` directly) is listed in Q14. It is not recommended as primary because the empirical-logit version needs no iterative fitting inside nested folds.

### 6.2 Models

All models are linear in their features after within-night centring. Continuous features are standardized with training-fold means and SDs.

| Model | Features | Added parameters |
|---|---|---|
| M0 | Stage of the epoch; fractions of W, N1, N2, N3, REM over the 325 s support; elapsed time since sleep onset (natural cubic spline, 3 df); valid weight fraction and artifact burden, for the epoch and for the support | about 12 |
| M1 | M0 + global slow-wave power, event rate and amplitude, each as the epoch value and as the mean over the 325 s support | 6 |
| M2 | M1 + epoch-mean ψ | 1 |
| M3 | M1 + ridge-penalized 16 PCA scores (epoch means). Penalty chosen by participant-grouped inner cross-validation on a fixed grid; M1 terms unpenalized | 16, shrunk |
| M0ψ | M0 + ψ. Descriptive: shows whether ψ tracks the target at all before conventional features are added | 1 |
| M3ψ | M1 + ψ + ridge PCA16. Makes the M2-to-multidimensional comparison strictly nested, since ψ is a nonlinear function of PCA16 | 17, shrunk |
| M1-flex | M1 with each conventional feature entered as a natural cubic spline (4 df) | sensitivity only |

Notes on the baseline:

- M1's conventional features come from **all** valid high-density electrodes. That is the stricter baseline: ψ sees at most eight EEG and EOG channels. A variant with conventional features from the Branch A subset only is reported as secondary (Q7).
- Amplitude and participation come from the same detected events and are expected to be strongly related. That makes M1 hard to beat, which is the intent.
- M1-flex guards against ψ winning only because the linear M1 misses a curve in power or amplitude.
- A readout from all 512 dimensions is excluded from the minimum study: with 29 participants it would be a model-selection exercise.

### 6.3 Hypotheses and multiplicity

| | Comparison | Stratum | Status | Error control |
|---|---|---|---|---|
| H1 | M1 vs M2 on `Q_w` | N2 and N3 together, night-centred ruler | **Primary** | Single test, two-sided 0.05 |
| H2 | M1 vs M3 on `Q_w` | same | Secondary | Fixed sequence H2 then H3, 0.05; H3 tested only if H2 is rejected |
| H3 | M2 vs M3ψ on `Q_w` | same | Secondary | as above |
| H4 | H1 and H2 within N2 and within N3 | per stage | Secondary | Holm over the four tests |
| H5 | M1 vs M2 for each secondary target, with that target's own feature removed from M1 | N2 and N3 | Secondary | Holm over the secondary targets |
| — | Diagnostic outcomes; uncentred ruler; every robustness check | | Descriptive | Effect sizes and intervals, no tests |

A result under H2 to H5 is reported as secondary evidence and is not promoted if H1 fails. Outcome C (section 8) rests on H2 and is labelled accordingly.

### 6.4 Evaluation procedure

1. **Leave-one-participant-out over the 23 evaluation participants.** For each, fit every model on the other 22 evaluation participants plus the 6 development participants; predict the held-out participant.
2. **Everything fitted is fitted inside the training fold:** feature standardization, spline knots, ridge penalty (inner grouped folds), regression coefficients.
3. **What is not refitted:** the encoder and the CAP ruler. They were fixed before ANPHY was touched. The per-night z-score and night-centring inside Branch A use only the recording being processed and no labels; they are described as unsupervised transductive steps, not as held-out preprocessing.
4. **Result:** one `L_p` per participant per model, hence one `ΔR²_p` per comparison.

The 23 differences share most of their training data, so they are not fully independent. This is the usual limitation of cross-validated comparisons; it is stated, and the participant-swap null (below) is used as a check that does not rely on that independence.

### 6.5 Uncertainty

- **Test:** sign-flip permutation test on the 23 values of `ΔR²_p` (exact enumeration is feasible).
- **Interval:** percentile bootstrap over participants for the mean and the median of `ΔR²_p`.
- **Reported with every comparison:** the number of participants with a positive difference, and the per-participant values.
- **Autocorrelation within a night** does not enter the participant-level inference. As a sensitivity analysis, epochs are thinned to non-overlapping supports (every eleventh epoch) and the comparison is repeated.

### 6.6 Nulls that preserve temporal structure

| Null | Construction | What it tests |
|---|---|---|
| Circular time shift | Within each night, shift the ψ and PCA16 series against the target by a random offset of at least 30 min, wrapping around; refit and recompute `ΔR²` | Whether a slow series with the same autocorrelation but wrong alignment produces the same gain |
| Participant swap | Give each participant another participant's ψ and PCA16, aligned by elapsed time since sleep onset | Whether the gain reflects that participant's own moment-to-moment state or a generic time-of-night profile |

Both nulls are run for M2 and M3. The observed gain is reported next to the null distribution. A null distribution not centred near zero means the pipeline leaks or the baseline is misspecified, and it blocks interpretation (Gate 1 criterion).

### 6.7 Smallest effect of interest and noise ceiling

Significance alone does not define success.

- **Smallest effect of interest (SESOI):** a mean `ΔR²` of 0.02, that is, two percent of within-night variance of the target. This is a recommended default for the investigator to confirm or change **before Gate 2** (Q8).
- **Noise ceiling:** Gate 1 estimates the reliability of `Q_w`. The share of reliable variance left unexplained by M1 bounds any possible gain. Gains are reported both raw and as a fraction of that ceiling.

## 7. Robustness set

Limited and prespecified. Each row is one rerun of H1 and H2 on the evaluation participants, reported as an effect size with interval.

| Check | Change | Reads on |
|---|---|---|
| Reference | Branch B with average reference | Dependence of participation on the reference |
| Detector threshold | Amplitude thresholds ×0.8 and ×1.2; per-channel relative threshold | Dependence on absolute amplitude |
| Stricter artifact rule | Valid weight ≥ 90%; events with ≥ 3 electrodes; `N_w ≥ 3` | Artifact-driven events |
| Montage | Branch A rerun with a second fixed clinical subset | Dependence on which channels the encoder saw |
| Disjoint electrodes | `Q_w` recomputed without the Branch A electrodes and their nearest neighbours | Direct signal sharing |
| Ruler | Uncentred CAP ruler; a ruler cross-fitted on ANPHY training folds; other NIS+ seeds if CAP embeddings are regenerated | Dependence on one seed and one cohort |
| Baseline form | M1-flex | Misspecified conventional baseline |
| Within stage | N2 only, N3 only (H4) | Residual stage confounding |
| Temporal nulls | Section 6.6 | Autocorrelation |

On the disjoint-electrode check: **removing the encoder's electrodes from the target does not remove common-source mixing.** A cortical source projects to many electrodes through volume conduction, and all channels share a reference. The check removes shared sensor noise and local artifact only.

## 8. Outcomes

Classification is by prespecified rules applied once to the Gate 2 results. `CI` is the 95% participant-bootstrap interval for mean `ΔR²`.

| Outcome | Rule | Statement supported |
|---|---|---|
| **A.** Scalar adds information | M1→M2: `CI` lower bound above 0 and point estimate at or above the SESOI; both nulls centred near zero; sign not reversed under M1-flex, the stricter artifact rule or the disjoint-electrode target; no comparable gain on artifact burden | ψ carries information about spatial participation beyond conventional global measures |
| **B.** Scalar is a compact surrogate | M0→M0ψ: `CI` lower bound above 0 and estimate at or above the SESOI; M1→M2: `CI` upper bound below the SESOI | ψ tracks slow-wave organization, and conventional features already contain what it tracks |
| **C.** Multidimensional adds, scalar does not | Not A; M1→M3: `CI` lower bound above 0 and estimate at or above the SESOI, with the same guards | The embedding carries the information and the one-dimensional reduction loses it. Secondary-hypothesis evidence |
| **D.** No association of the stated size | Target reliable on the evaluation set; `CI` upper bounds for M0→M0ψ, M1→M2 and M1→M3 all below the SESOI | An effect as large as the SESOI is unlikely. Smaller effects, other targets and other rulers are not excluded |
| **E.** Inconclusive | Any interval that covers both 0 and the SESOI for the comparison that would decide between outcomes; or the target fails reliability or coverage on the evaluation set | The data cannot separate presence from absence |

If both M2 and M3 meet the rule for A, the outcome is A, and H3 gives the size of the information lost in the scalar.

D and E are different statements. D is an estimate: the interval excludes effects of the size judged to matter. E is an absence of evidence: the interval is too wide, or the measurement too unreliable, to say. Neither proves that no relationship exists.

## 9. Prospective prediction (not in the minimum study)

Bookkeeping required before any prospective claim is attempted:

1. A predictor at nominal time `τ` may be used for a target window starting at `T` only if its whole support precedes `T`: for the centre-token readout, `τ + 150 s ≤ T`. Leakage checks compare support end with target start, never nominal times.
2. The whole-night steps must be replaced by causal ones: normalization from past samples or fixed constants, centring by a past-only running mean, and a causal filter. The current pipeline does none of these (Recon 5.4), so **no current output is prospective**, whatever the embargo.
3. The embargo is derived from the windowing actually used. If the readout or window length changes, it is recomputed.

The transition-prediction extension is considered only after Gate 2 has been passed with outcome A or C.

## 10. Gates

Proposed locations (Q13): code in a new top-level folder `physiology/` following the repository's flat-folder convention; reports in `physiology/results/gateN/`; large derived data in a persistent cache directory outside the repository and outside `/tmp` (Q3).

### Gate 0: data and artifact readiness

*Can the frozen measurement be run, and can physiology be derived separately?*

| | |
|---|---|
| **Required inputs** | ANPHY-Sleep download approved and on disk (Q1). Environment additions approved and pinned (Q2). Cache location (Q3). Primary ruler (Q4) and Branch A channel list (Q5) confirmed |
| **Exact outputs** | 1. `manifest.csv`: every file, size, SHA-256, participant. 2. `header_audit.csv`: labels, rates, units, filters, reference, EDF+D segment table with gaps. 3. `channel_map.json`: frozen Branch A list; Branch B eligible electrodes and weights. 4. `stage_alignment.md`: staging-file format, offset to signal time, epochs per stage per participant. 5. `ruler_sidecar.json`: sign, unrounded pooled mean and SD, checkpoint hash, package versions (a new file; existing artifacts untouched). 6. `psi_regression.md`: re-extracted versus committed ψ for the 44 telemetry nights under both CAP rulers. 7. Embedding cache for all ANPHY nights with nominal time and support columns. 8. `split.json`: rule, seed, development and evaluation identifiers, written before item 2. 9. Updated `pyproject.toml` and `uv.lock` |
| **Acceptance criteria** | a. Every file hashed and readable; every EDF+D gap located. b. Staging aligned to signal time with a documented offset and no unexplained drift. c. Re-extracted telemetry ψ within 1e-3 of the committed values (the committed check from stored embeddings reached 1.5e-4, Recon 6.3). d. At least 90% of scalp electrodes usable in at least 25 of 29 participants. e. Per-participant counts of scorable N2 and N3 epochs reported, and a minimum fixed from counts alone. f. Reference decision recorded. g. No Branch A or Branch B value has been joined for any evaluation participant |
| **State on 14 December** | Not passed. Criterion a holds for the six development participants (the artifact matrices are read; their column order is unknown); b is open (offset known to within about one epoch); **c is met** (2.6e-4 against 1e-3); d not yet testable; e has counts but no minimum; f is met (decisions record, `physiology/channel_map.json`); g holds. Detail in the Gate 0 report, section 4 |
| **If it fails** | ANPHY unobtainable or unreadable: switch to the sparse-channel track on Sleep-EDFx with non-spatial targets only (power, event rate, amplitude, Fpz-Cz versus Pz-Oz contrast); drop every regional and participation claim and change the title. ψ regression fails: stop Branch A, find out whether checkpoint, code or library versions differ, and report to the investigator before going on. Too few valid electrodes: restrict to a prespecified lower-density subset and say so |

### Gate 1: development feasibility

*Are the targets reliable, and is there usable variation within stage?*

| | |
|---|---|
| **Required inputs** | Gate 0 passed. Six development participants. Sleep-EDFx rehearsal outputs |
| **Exact outputs** | 1. `detector_spec.md`: every parameter of section 3.2, with the literature source checked. 2. `detector_tests`: unit tests on synthetic signals with planted waves of known time, amplitude and extent. 3. `reliability.md`: reliability of `Q_w` within stage within night, by two methods: spatially interleaved electrode halves, and odd versus even events within an epoch. 4. `variation.md`: within-stage variance of each target, variance left after M0 and after M1, and the implied noise ceiling. 5. `pipeline_rehearsal.md`: M0 to M3 and both nulls run end to end on development participants. 6. `analysis_plan_locked.md` with the commit hash of the analysis code |
| **Acceptance criteria** | a. Planted waves recovered within stated tolerance. b. Reliability of `Q_w` at or above a threshold agreed beforehand (recommended 0.6, Q8). c. Reliable variance remaining after M1 at least twice the SESOI, so that an effect of that size is detectable in principle. d. Null distributions centred near zero. e. Detector specification locked **before** any ψ-to-target association is computed, including on development participants. f. Median eligible NREM epochs per participant above the minimum set at Gate 0 |
| **State on 14 December** | **Failed for `Q_w`; criteria met for the revised target, plan not yet committed.** a met (40 unit tests). b: `Q_w` 0.18 against 0.6; after the one revision allowed (investigator's choice: front-minus-back slow-wave power over 325 s) 0.74 (0.66 to 0.81). c met (0.64 left after M1). d met on telemetry; on six ANPHY nights the nulls centre near −0.01. e met: lock at 06:47:36 UTC, first join after it. f met. Outstanding: commit and registration of `analysis_plan.md`. Development rehearsal: no gain from ψ or the 16 components. Detail in `physiology/results/gate1/gate1_report.md` |
| **If it fails** | One revision of the target definition is allowed, logged with its reason, still without reference to ψ. If reliability or remaining variance still fails: record outcome E for the participation target, and decide with the investigator whether a secondary target (regional power, anterior–posterior contrast) becomes the primary target of a narrower study |

Interleaved-half reliability shares events and reference between halves and is therefore optimistic. The odd/even-event estimate does not share events and is the one compared with the threshold.

### Gate 2: locked evaluation

*Does the scalar or the multidimensional representation add reproducible information on held-out participants?*

| | |
|---|---|
| **Required inputs** | Gate 1 passed. Locked analysis plan and code. SESOI confirmed. Evaluation participants processed by Branch B with the locked specification |
| **Exact outputs** | 1. `per_participant_losses.csv`: `L_p` for the null model and M0, M0ψ, M1, M2, M3, M3ψ. 2. `comparisons.csv`: mean and median `ΔR²`, bootstrap interval, sign-flip p value, count of positive participants, for H1 to H5. 3. `nulls.csv`. 4. `robustness.csv` (section 7). 5. `diagnostics.csv`: the same ladder on artifact burden, coverage, EOG and EMG features. 6. `outcome.md`: the classification under section 8 |
| **Acceptance criteria** | The run is made once. The gate is "passed" when a classification A to E can be made by the rules, whatever it is. Deviations from the locked plan are listed; analyses added afterwards are labelled exploratory |
| **If it fails** | A failure here is procedural (a bug, a broken lock). The fix is documented, the affected analysis is rerun in full, and the manuscript reports that it happened |

### Gate 3: manuscript decision

| Gate 2 outcome | Decision |
|---|---|
| A | Physiology manuscript as titled |
| C | Manuscript on information lost in scalar reduction, with the physiology target as the test case |
| B | Companion analysis or a section of the calibration manuscript: ψ as a compact summary of known slow-wave measures |
| D | Stop or revise. A short negative report is possible because the interval is informative |
| E | Stop or revise. No claim in either direction; state what data would resolve it (more participants, a second cohort, a more reliable target) |

Required input: the Gate 2 outputs and the investigator. Output: a written decision with the outcome letter and the evidence it rests on.

## 11. Minimum viable study

The smallest experiment that answers the primary question:

1. ANPHY-Sleep, 29 nights; 6 development, 23 evaluation.
2. Branch A with the frozen encoder and the frozen night-centred CAP ruler on a fixed clinical subset.
3. Branch B with one detector, one matching rule, one reference.
4. `Q_w` in N2 and N3; M0, M1, M2, M3; leave-one-participant-out; sign-flip test, bootstrap interval, two nulls.
5. The robustness set of section 7.

Excluded from the minimum study, as in the brief: foundation-model pretraining; a benchmark of encoder families; comprehensive Kramers–Moyal calibration; cortical source reconstruction; any proof of a thermodynamic phase transition; clinical diagnosis or deployment; a mechanistic model of circadian and homeostatic regulation; prospective transition prediction.

## 12. Five-figure outline

| Figure | Content |
|---|---|
| 1. Design | The two branches, which channels each uses, the temporal support of one ψ value against a 30 s epoch, and the development/evaluation split |
| 2. The target | One example night: hypnogram, `Q_w`, event rate, global power and ψ. Group topography of participation. Reliability. Distribution of `Q_w` by stage |
| 3. Primary result | Per-participant `ΔR²` for M0→M1 and M1→M2 with intervals, beside both null distributions and the SESOI |
| 4. Scalar versus multidimensional | M1→M3 and M2→M3ψ; secondary targets; the uncentred ruler |
| 5. Robustness and limits | One row per check of section 7, the within-stage results, the diagnostic outcomes, and the resulting classification |

## 13. Relationship to the calibration manuscript

| | Calibration manuscript (repository "Paper 2") | Physiology manuscript (this plan) |
|---|---|---|
| Question | Can dynamics be recovered through a learned instrument? | What physiological quantity does the instrument's coordinate track? |
| Ground truth | Simulated or synthetic hidden states | An independently derived slow-wave measure |
| Data | Simulations; 111 public nights; Level 2 synthetic records | ANPHY-Sleep |
| Uses of ψ | Kramers–Moyal drift, diffusion, jumps, timescales | A predictor in nested regression. No dynamical model is fitted |

Reused: the Branch A front end (`real-data/prepare.py`, `embed.py`, the CAP rulers, `level2/readouts.py::apply_real`) and the strict EDF utilities.

Carried over as caveats, not as conclusions:

- ψ is tanh-bounded and its recovery of a known state was partial (Level 2).
- Which ruler is used changes which effects appear (real-data research note).
- The CAP ruler was fitted on a cohort that includes pathology groups, with two of five seeds agreeing in the main run (Recon 6.2).

Not reused: any Kramers–Moyal estimate, any temazepam or diagnosis contrast, any claim about landscapes or transitions.

Feeds back to the calibration work without changing its results: pinned environment, ruler sidecar, support bookkeeping, and the telemetry regression test.
