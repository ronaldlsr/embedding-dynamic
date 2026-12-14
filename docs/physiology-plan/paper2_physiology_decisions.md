# Physiology manuscript: decisions record

Written 14 December 2026, 06:10 UTC, before any Branch B code was run on ANPHY data and before any slow-wave quantity existed for any participant.

**Authority.** On 14 December the investigator wrote: "Follow what yu recommend and do it", and then: "Lets do all the thing except download all the data cause it takes time." Every recommended default in `paper2_physiology_open_questions.md` is therefore adopted as written below. Nothing here was chosen by looking at a slow-wave target, and the Branch A choices were fixed when no such target had been computed.

A decision can still be changed by the investigator. A change made after the date beside it must be logged here with its reason.

## Blocking questions

| # | Decision adopted | State |
|---|---|---|
| Q1 | ANPHY-Sleep obtained in part: shared files and six development participants | Done |
| Q2 | torch, einops, loguru, pandas, nisplus, h5py through uv | Done; `pyproject.toml`, `uv.lock` uncommitted |
| Q3 | Cache at `/home/ronald/research/cache/physiology/` | In use |
| Q4 | **Primary ruler: night-centred CAP ruler** (`stage2_cap_global_v3_nightcentred`, seed 2). Uncentred CAP ruler is a prespecified secondary readout | Fixed 14 December |
| Q5, Q23 | **Branch A front end, primary (`p_raw`)**: F3, F4, C3, C4, O1, O2, each to the contralateral reference site (P10 for left-side channels, P9 for right-side channels); EOG1 and EOG2 to P10; `ECG1 − ECG2`; `ChEMG1 − ChEMG2`, `LLEG+ − LLEG-`, `RLEG+ − RLEG-`; no respiratory block; no notch; `real-data/prepare.py::resample` unchanged. **Prespecified robustness variant (`tp_notch`)**: the same with TP10/TP9 and a 60 Hz notch (`iirnotch(60, 30)` at 1000 Hz, zero-phase). The other three cached variants are not used again | Fixed 14 December; recorded in `physiology/channel_map.json` |
| Q5 | **Branch B reference: mean of TP9 and TP10.** Average reference over eligible electrodes is the prespecified alternative. TP9 and TP10 are not themselves eligible electrodes, because after this reference they are mirror images of one signal | Fixed 14 December |
| Q6 | **Spatial weights:** area of each electrode's cell on the unit sphere (spherical Voronoi diagram of the dataset's average positions, projected from a least-squares sphere fit), clipped at twice the median area, normalised to sum to one. Uniform weights are the robustness alternative | Fixed 14 December, from positions only |
| Q7 | **Baseline M1 sees all valid high-density electrodes.** The variant with Branch A channels only is secondary | Fixed 14 December |
| Q8 | **SESOI: mean ΔR² of 0.02. Reliability threshold: 0.6**, applied to the odd/even-event estimate after Spearman–Brown correction, computed within stage and within night on N2 and N3 epochs with at least two events, median over participants. Reliable variance left after M1 at least 0.04 | Fixed 14 December, before any reliability was computed |
| Q9 | **Split: 6 development, 23 evaluation**, as in `physiology/results/gate0/split.json`. Replacement rule: a development participant with fewer than 60 scored N3 epochs in the staging file is replaced by the next identifier in the seeded order. None of the six is below it (lowest: 103). **Minimum for Gate 0 criterion e:** 120 scored N2 plus N3 epochs per participant, judged from the staging file alone; the lowest value in the published table is 234 | Fixed 14 December |
| Q24 | Staging offset taken as zero. Prespecified sensitivity analysis: labels moved one epoch later. A query to the dataset authors is drafted (`physiology/results/gate0/author_query_draft.md`) and **not sent**; sending it is the investigator's step | Interim rule fixed |
| Q25 | The 23 evaluation archives are **not downloaded now**, on the investigator's instruction. When they are: verify each archive, extract, verify, then delete the archive | Deferred |

## Non-blocking questions

| # | Decision adopted |
|---|---|
| Q10 | File names kept; no manuscript number in code or folders |
| Q11 | CAP is not re-downloaded for the minimum study |
| Q12 | In-repository detector. No external detector package is added |
| Q13 | Code folder `physiology/` |
| Q14 | Primary loss: weighted squared error on the empirical logit of `Q_w` |
| Q15 | Branch B applies its own artifact rule. The dataset's matrix is a comparison, per epoch only, until its column order is known. The column-order question is part of the drafted author query |
| Q16 | The three uncommitted working-tree files are left as they are |
| Q17 | External registration of the locked plan is recommended and **not done**: it means uploading a document, which is the investigator's step |
| Q18 | CPU runs; no GPU run |
| Q19 | `SC4262` hypnogram is not fetched |
| Q20 | Licences to be recorded before submission |
| Q21 | Prospective extension deferred |
| Q22 | Nothing is committed |

## Values this record adds to the plan

The plan left three numbers to be fixed. They are fixed here, before the data they apply to were seen:

- Clip for the spatial weights: twice the median cell area.
- Cap for the regression weight `ω = min(N_w, cap)`: 10 events.
- Ridge grid for M3 and M3ψ: `λ ∈ {0.1, 1, 10, 100, 1000, 10000}` times the number of training epochs divided by 1000; inner folds are participant-grouped, at most five.

## Log of later changes

### 14 December 2026, 06:30 UTC. Gate 1 criterion b is not met; no decision taken

Recorded before any learned readout was placed beside any slow-wave quantity, in ANPHY or in any other cohort. Everything below uses Branch B quantities and stage labels only. Numbers are from `physiology/results/gate1/target_development.csv` and `secondary_targets.csv`, six development participants.

**Finding.** The primary target `Q_w` (mean conditional participation per 30 s epoch) has an odd/even-event reliability of 0.18 at the median (0.05 to 0.55), against the threshold of 0.6 fixed above. Every alternative the plan names for Gate 1 was tried and none reaches 0.6: events of at least three electrodes, thresholds at ×0.8 and ×1.2 (and ×0.5), per-electrode relative thresholds, at least three or five events per epoch, stricter valid weight, uniform weights, anchor-based matching, and aggregation windows of 90, 150 and 330 s. The best is thresholds ×0.5 over 330 s: 0.53 (0.40 to 0.88).

**What is not at fault.** Two interleaved electrode halves agree at 0.84 to 0.95, so for a given set of events the measurement is precise. The estimator recovers a planted signal in tests. The detector finds what the literature describes: more events in N3 than N2, and a frontal maximum.

**Reading.** How widely a slow wave spreads varies greatly from one wave to the next, and little from one epoch to the next within a stage. A mean over the few events of an epoch is mostly sampling noise.

**State.** Gate 1 is not passed. The detector specification is **not locked**, and no learned readout has been joined to a Branch B table. The plan allows one revision of the target and then asks for the investigator's decision.

**Options, with the evidence for each** (reliability within stage; "left" is the reproducible share of within-night variance that M1 does not explain):

| Option | Target | Reliability, median (range) | Left after M1, median (lowest) |
|---|---|---|---|
| 1 | Anterior–posterior contrast of slow-wave power over the 325 s support of the readout | 0.74 (0.66 to 0.81) | 0.64 (0.51) |
| 2 | Participation density (sum of `Q_e` over events) over the same 325 s | 0.90 (0.88 to 0.95) | 0.11 (0.04) |
| 3 | Participation density per 30 s epoch | 0.67 (0.57 to 0.76) | 0.05 (0.02) |
| 4 | Keep `Q_w` and record outcome E for it | 0.18 (0.05 to 0.55) | not interpretable |

At 30 s the anterior–posterior power contrast is not reliable either (0.38).

**Recommendation, for the investigator to accept or reject.** Option 1 as the primary target, option 2 as the first secondary target, and `Q_w` reported with its reliability as a target that failed. Reasons: option 1 is a regional quantity, needs no event detector and so no amplitude threshold, passes the reliability threshold in all six participants, and leaves room for a learned readout to add something. Option 2 keeps the brief's `Q_e` and is very reliable, but the conventional baseline already explains about 85% of it, so the most it could show is a small addition. Both use the window that the learned readout itself depends on, which the plan already gives to M0 and M1.

**Costs of the recommendation.** The primary target is no longer "participation", so the manuscript's claim narrows to regional power topography. Windows of adjacent epochs overlap, so epochs are even less independent than before; the inference is by participant and is not affected, and the planned thinning to non-overlapping windows becomes more important. This is the one revision the plan allows; a second is not available.

**Guard.** The Sleep-EDFx rehearsal that follows this entry uses global slow-wave power as its outcome, which is not a candidate target, so that its numbers cannot bear on this choice.

### 14 December 2026, 06:44 UTC. Investigator's decision on the primary target

Asked with the four options above, the investigator chose **option 1**: the front-minus-back contrast of slow-wave power over the 325 s support is the primary target; participation density and `Q_w` are secondary. This is the one revision of the target that the plan allows. No further revision is available.

Fixed at the same time, before any learned readout is joined to an ANPHY slow-wave table:

| Item | Value |
|---|---|
| Primary outcome | `y_e = log10(P_front) − log10(P_back)` for each eligible N2 or N3 epoch `e`. `P` is the mean 0.5–4 Hz power over the valid electrode-epochs of a region within the eligible N2 and N3 epochs among `e − 5 … e + 5`. Front: the frontal region of `channel_map.json`. Back: parietal and occipital |
| Scale, weights, loss | As computed, no transform; unit weights; squared error after within-night centring |
| M1 for this outcome | M0 plus global slow-wave power and event count (epoch and support) and event amplitude (support). No regional quantity |
| Sensitivity baseline | M1 plus the same contrast from the four sites the encoder's own input contains (F3, F4 against O1, O2), epoch and support. Descriptive: it asks whether a gain is more than what a sparse montage gives directly |
| Hypotheses | H1: M1 against M2 (ψ). H2: M1 against M3 (16 components), then H3: M2 against M3ψ. As in the plan, section 6.3, with the outcome replaced |
| Secondary targets | Participation density over the support (square root of the sum of `Q_e`); `Q_w` per epoch, reported with its reliability |
| Unchanged | SESOI 0.02; night-centred ruler and `p_raw` front end as primary; both nulls; leave-one-participant-out; thinning to every eleventh epoch as the check on overlapping windows |

What the six development nights can and cannot show: they are the rehearsal. Their effect sizes are reported, and they are not the test. The test is on the 23 evaluation participants, which have not been downloaded.

### 14 December 2026, 06:47 UTC. Detector lock, then the first join

Order of events, each with its file:

1. 06:46. `physiology/results/gate1/analysis_plan.md` written: outcome, models, hypotheses, nulls and robustness for the evaluation.
2. 06:47:36. `detector_spec.lock.json` written by `physiology/lock_detector.py`: parameters, SHA-256 of the Branch B code and of the six development tables (`epochs.csv`, `targets.csv`).
3. 06:47:44. `analysis_plan.sha256.json` written: SHA-256 of the analysis code and of the plan. This file (the decisions record) is in that list as it stood before this entry.
4. After that, `physiology/rehearse_dev.py` ran. It is the first computation that puts a learned readout beside an ANPHY slow-wave quantity.

Before the lock, `targets.py`, `secondary_targets.py` and `detect.py` were given a `reference` argument so that the average-reference check needs no change to locked code. The six tables were rebuilt and are byte-identical to those made before the change.

**Added after the rehearsal was seen** (post hoc, and labelled so wherever reported): `physiology/rehearse_dev_checks.py`, which checks the alignment of the join with associations expected in any case (ψ against stage; the 16 components against global slow-wave power), and reports held-out R² of ψ alone and of stage alone for the primary target. Nothing in the analysis plan was changed in response to the rehearsal.


Note on the hashes: `detector_spec.md` (its status line) and this record (the entries from 06:47 on) were edited after `analysis_plan.sha256.json` was written, so their hashes there are of the earlier versions. The code and `analysis_plan.md` are unchanged since.

### 14 December 2026, 06:55 UTC. Committed

On the investigator's instruction ("Lets push and commit") the work was committed as `a642d68de299ea5202c39673823704cd30c49f5f` and pushed to `origin/main`. That commit holds the analysis plan, the detector lock, the code they hash, and the development results, so it is the commit hash that task T18 asks for. A clean checkout of it passes its 118 tests.

Not in the commit: the three files that were already modified in the working tree before this work began (`scripts/inspect_sleep_edf.py`, `src/data/sleep_edf.py`, `tests/test_sleep_edf_inspection.py`). Nothing here depends on them. External registration (Q17) has not been done.

