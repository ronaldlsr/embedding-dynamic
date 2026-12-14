# Gate 1 report: development feasibility

Written 14 December 2026. Six ANPHY development participants (EPCTL14, 03, 10, 21, 27, 09). The 23 evaluation participants have not been downloaded or opened.

**Summary.** The primary target of the brief, mean slow-wave participation per 30 s epoch (`Q_w`), is not reliable within stage: 0.18 at the median against the threshold of 0.6 that was fixed beforehand. No prespecified variant reaches the threshold. The investigator used the one revision the plan allows and chose the front-minus-back contrast of slow-wave power over the 325 s support as the primary target (section 5). With that target, criteria a, b, c, e and f are met and d is met with a caveat. The detector was then locked and the development rehearsal run (section 9): **on the six development nights neither ψ nor the 16 components adds anything to the conventional baseline for the new target.** Six nights are a rehearsal and not the test.

Sections 1 to 8 were written before the decision and are left as they were, except for the criteria table and section 7.

## 1. Criteria

| | Criterion | State | Evidence |
|---|---|---|---|
| a | Planted waves recovered within stated tolerance | **Met** | 40 unit tests (section 2) |
| b | Reliability of the primary target at or above 0.6 | `Q_w`: **not met**, 0.18 (0.05 to 0.55). Revised target: **met**, 0.74 (0.66 to 0.81) | Sections 3 and 4 |
| c | Reliable variance left after M1 at least 0.04 | Revised target: **met**, 0.64 (lowest 0.51) | Section 4 |
| d | Null distributions centred near zero | **Met on telemetry** (means within 0.0002 of zero). **On the six ANPHY nights the nulls centre at about −0.01**, half the smallest effect of interest. With five training participants an uninformative predictor costs that much; to be checked again on the evaluation set | Sections 6 and 9 |
| e | Detector locked before any ψ-to-target association | **Met.** Lock written 06:47:36 UTC; the first join ran after it | `detector_spec.lock.json`, decisions record |
| f | Median eligible NREM epochs above the minimum of 120 | **Met**: 333 with at least one event (242 to 407); 490 for targets that need no event | `reliability.csv` |

## 2. What was built and how it was checked

| Part | Code | Tests |
|---|---|---|
| Band-pass, decimation, band power | `src/physiology/spectral.py` | `tests/test_physiology_detector.py` (7) |
| Half-wave detector | `src/physiology/slow_waves.py` | same file |
| Matching, participation, epoch table | `src/physiology/events.py` | `tests/test_physiology_events.py` (16) |
| Spatial weights, regions, halves | `src/physiology/weights.py` | same file |
| Re-referencing, artifact rule | `src/physiology/reference.py`, `artifacts.py` | same file |
| Reliability | `src/physiology/reliability.py` | `tests/test_physiology_reliability.py` (5) |
| Models, inference, nulls | `src/stats/models.py`, `inference.py`, `nulls.py` | `tests/test_stats.py` (12) |

The reliability estimator was checked on simulated events before it was trusted with a low number: a planted epoch-level signal is recovered, pure event-to-event noise gives no reliability at any window, and a slowly varying signal becomes reliable as the window widens.

The specification is in `detector_spec.md`. What it produced on the six nights is in `branch_b_dev.csv` and in `figures/fig2_branch_b_dev.png`: 0.5 to 3.2 events per minute in N2, 5.3 to 17.6 in N3, a frontal midline maximum, and no channel lost for a whole night.

## 3. Reliability of the primary target

All values are odd/even-event correlations of logit `Q_w`, centred within stage and night, with the Spearman–Brown correction (`reliability.csv`).

| Participant | EPCTL14 | EPCTL03 | EPCTL10 | EPCTL21 | EPCTL27 | EPCTL09 | Median |
|---|---|---|---|---|---|---|---|
| N2 and N3 | 0.15 | 0.28 | 0.21 | 0.55 | 0.05 | 0.16 | **0.18** |
| N2 only | 0.26 | 0.50 | 0.56 | 0.71 | 0.03 | 0.17 | 0.38 |
| N3 only | 0.04 | 0.02 | 0.19 | −0.08 | 0.10 | 0.15 | 0.07 |
| Interleaved electrode halves | 0.86 | 0.84 | 0.86 | 0.95 | 0.92 | 0.93 | 0.89 |

The electrode halves agree well, so the measurement of a given set of events is precise. The halves share their events, and the plan names that estimate as optimistic for this reason. The odd/even estimate is the one compared with the threshold.

**Reading.** The spread of one slow wave over the scalp varies widely from wave to wave (`fig2`, upper right) and little from epoch to epoch within a stage. In N3, where there are most events, the reliability is nearest zero: the epoch mean is a noisy estimate of a quantity that hardly changes.

The variants named in the plan, and the windows over which events can be pooled (`target_development.csv`, median of six):

| Variant | 30 s | 90 s | 150 s | 330 s |
|---|---|---|---|---|
| As specified | 0.18 | 0.16 | 0.18 | 0.15 |
| Events of at least 3 electrodes | 0.16 | 0.08 | 0.05 | 0.04 |
| Thresholds × 0.8 | 0.13 | 0.25 | 0.29 | 0.44 |
| Thresholds × 1.2 | −0.06 | 0.02 | 0.12 | 0.26 |
| Thresholds × 0.5 | 0.19 | 0.27 | 0.28 | 0.53 |
| Thresholds relative to each electrode | 0.12 | 0.22 | 0.27 | 0.43 |
| At least 3 events per epoch | 0.27 | 0.25 | 0.32 | 0.29 |
| At least 5 events per epoch | 0.24 | 0.28 | 0.36 | 0.49 |
| Anchor on the frontal mean | 0.33 | 0.02 | 0.25 | 0.27 |

Valid weight of at least 0.9 and uniform weights behave like the specification. None reaches 0.6. These variants were examined with Branch B data only.

## 4. Other targets from the same tables

`secondary_targets.csv`. "Left" is the reliability about the night mean minus the held-out R² of M1, where M1 is not given the target's own features. Median of six, lowest participant in brackets.

| Target | Reliability, 30 s | Reliability, 325 s | R² of M1, 325 s | Left after M1, 325 s |
|---|---|---|---|---|
| `Q_w` | 0.18 | 0.07 | −0.17 | not interpretable |
| Front-minus-back participation | 0.22 | 0.11 | −0.17 | not interpretable |
| Mean event amplitude | 0.33 | 0.12 | 0.08 | 0.12 (0.03) |
| Event count | 0.44 | 0.90 | 0.78 | 0.19 (0.13) |
| Participation density (sum of `Q_e`) | 0.67 | 0.90 | 0.85 | 0.11 (0.04) |
| Global slow-wave power | 0.68 | 0.92 | 0.87 | 0.12 (0.08) |
| **Front-minus-back slow-wave power** | 0.38 | **0.74 (0.66 to 0.81)** | 0.11 | **0.64 (0.51)** |

The 325 s window is the support of the learned readout for one epoch (11 epochs). Figure: `figures/fig3_gate1_reliability.png`. For `Q_w` over that window this table gives 0.07 and section 3 gives 0.15: the two scripts keep slightly different sets of epochs, and per participant they differ by 0.03 to 0.15. Both are far below 0.6.

Two things stand out. Quantities that count how much slow-wave activity there is are reliable, and the conventional baseline already explains most of them. The front-minus-back contrast of slow-wave power is reliable over 325 s in all six participants, and stage, time of night and the conventional features explain little of it.

## 5. Decision

**Taken on 14 December 2026, 06:44 UTC: option 1.** The text below is as it was put to the investigator.

The plan allows one revision of the target, made without reference to ψ, and then asks the investigator to decide. The options and a recommendation were entered in `docs/physiology-plan/paper2_physiology_decisions.md` at 06:30 UTC, before the telemetry rehearsal of section 6 was run.

| Option | Primary target | For | Against |
|---|---|---|---|
| 1 (recommended) | Front-minus-back slow-wave power over the 325 s support | Reliable in all six (0.66 to 0.81). Needs no detector. Most of it is unexplained by M1, so a learned readout has room to add something | The claim is about regional power, not participation. Overlapping windows |
| 2 | Participation density over 325 s | Keeps `Q_e`. Very reliable (0.90) | M1 explains 85%. One participant is at 0.038, under the 0.04 needed. At best a small increment |
| 3 | `Q_w` with thresholds × 0.5 over 330 s | Closest to the brief | Still fails: 0.53 (0.40 to 0.88). Thresholds far from the literature |
| 4 | Keep `Q_w`; record outcome E for it | No revision | The study ends on a measurement result, with no test of the learned coordinate |

Not offered: lowering the 0.6 threshold after seeing the result.

With option 1, `Q_w` and participation density stay in the paper as secondary targets, with their reliabilities reported.

## 6. Rehearsal on Sleep-EDFx telemetry

`physiology/rehearse_edfx.py`; `rehearsal_edfx_*.csv`; `figures/fig4_rehearsal_edfx.png`. 44 nights, 22 subjects held out whole, 15,311 eligible N2 and N3 epochs.

**This is a test of the machinery.** Telemetry was used while the rulers were built, it has two midline derivations, and the outcome is global slow-wave power at Fpz-Cz, which is not a candidate target. Nothing here is a finding, and nothing here was used for the recommendation of section 5, which was logged first.

| Comparison | Mean gain in held-out R² | 95% interval over subjects | Subjects with a gain |
|---|---|---|---|
| Conventional features on stage and time (M0 → M1) | 0.098 | 0.069 to 0.129 | 21 of 22 |
| ψ on stage and time (M0 → M0ψ) | −0.0004 | −0.0009 to 0.0000 | 9 of 22 |
| ψ on conventional (M1 → M2) | 0.0005 | −0.0014 to 0.0024 | 14 of 22 |
| 16 components on conventional (M1 → M3) | 0.055 | 0.024 to 0.088 | 17 of 22 |

Held-out R² itself: M0 0.53, M1 0.63, M3 0.68.

| Null (100 draws each) | Model | Mean | 95% of draws | Draws at or above the observed gain |
|---|---|---|---|---|
| Series shifted by at least 30 min | M2 | −0.0001 | −0.0009 to 0.0010 | 11 |
| Series shifted by at least 30 min | M3 | −0.0002 | −0.0027 to 0.0012 | 0 |
| Another subject's night | M2 | −0.0000 | −0.0011 to 0.0013 | 13 |
| Another subject's night | M3 | −0.0001 | −0.0015 to 0.0023 | 0 |

What this shows about the machinery: the tables, the ladder, the leave-one-subject-out fit, the ridge selection and both nulls run end to end; both nulls sit on zero, so the pipeline does not leak; a misaligned series earns nothing, and an aligned one can. One null draw (M2 and M3 together) takes 2 to 3 s on this machine.

## 7. Not done, and why

| Item | Reason |
|---|---|
| Commit and registration of the analysis plan (T18) | The plan is written and hashed (`analysis_plan.md`, `analysis_plan.sha256.json`). Committing and registering are the investigator's steps |
| Robustness checks that need new runs: average reference, staging offset, window coverage, flexible baseline, per-stage analysis | Listed in the analysis plan; not rehearsed |
| Evaluation participants | Not downloaded, by instruction |
| Query to the dataset authors | Drafted in `results/gate0/author_query_draft.md`; not sent |

## 8. Caveats

- Six participants. The medians above rest on six values, and the ranges are given for that reason.
- Stage labels use an offset of zero to the signal; Gate 0 left this uncertain by about one epoch. Reliability within stage is unlikely to depend on it, but it has not been tested.
- The four face electrodes (SO1, SO2, Zy1, Zy2) count as eligible.
- The front-minus-back contrast was computed with the TP9/TP10 reference. Its dependence on the reference is a robustness check still to run.

## 9. Development rehearsal

Added after the investigator's decision. `physiology/rehearse_dev.py`; `rehearsal_dev_comparisons.csv`, `rehearsal_dev_participants.csv`, `rehearsal_dev_nulls.csv`; `figures/fig5_rehearsal_dev.png`. Leave-one-participant-out among the six, so every model is fitted on five participants.

**Six participants are a rehearsal.** The smallest two-sided sign-flip p-value possible is 0.031, and intervals are bootstrap intervals over six values. The test is on the 23 evaluation participants.

### 9.1 Primary target: front-minus-back slow-wave power over 325 s

| Comparison | Mean gain in held-out R² | Interval | Participants with a gain |
|---|---|---|---|
| Conventional features on stage and time (M0 → M1) | 0.064 | −0.018 to 0.128 | 5 of 6 |
| ψ on stage and time (M0 → M0ψ) | −0.013 | −0.020 to −0.006 | 1 of 6 |
| **H1: ψ on conventional (M1 → M2)** | **−0.014** | −0.018 to −0.009 | 0 of 6 |
| **H2: 16 components on conventional (M1 → M3)** | **−0.037** | −0.092 to 0.002 | 3 of 6 |
| H3: 16 components on ψ (M2 → M3ψ) | −0.033 | −0.083 to 0.002 | 3 of 6 |

The smallest effect of interest is 0.02. No learned comparison is above zero.

Held-out R² itself is low for every model: M0 0.01 on average (−0.35 to 0.21), M1 0.07 (−0.27 to 0.28). How the contrast moves with stage and time of night differs between participants, and five participants do not pin it down.

| Null (200 draws) | Model | Mean | 95% of draws | Observed | Draws at or above the observed |
|---|---|---|---|---|---|
| Shifted in time | M2 | −0.011 | −0.055 to 0.026 | −0.014 | 136 |
| Shifted in time | M3 | −0.013 | −0.079 to 0.028 | −0.037 | 179 |
| Another participant's night | M2 | −0.008 | −0.027 to 0.012 | −0.014 | 154 |
| Another participant's night | M3 | −0.012 | −0.065 to 0.021 | −0.037 | 181 |

The observed gains sit inside the nulls: an aligned ψ does no better than a misaligned one.

### 9.2 Sensitivity checks named in the analysis plan

| Check | M1 → M2 (ψ) | M1 → M3 (16 components) |
|---|---|---|
| M1 also given the four-site contrast (F3, F4 against O1, O2) | −0.015 (0 of 6) | +0.007 (5 of 6; interval 0.000 to 0.013) |
| Every eleventh epoch | −0.010 (5 of 6) | −0.114 (2 of 6) |
| Robustness front end (`tp_notch`) | −0.024 (0 of 6) | −0.037 (3 of 6) |
| Uncentred ruler | −0.008 (0 of 6) | −0.051 (2 of 6) |

With the four-site contrast in the baseline, M1 reaches a held-out R² of 0.24 to 0.77: four electrodes of a clinical montage already carry much of the high-density contrast.

### 9.3 Secondary targets

| Target | M0 → M1 | M0 → M0ψ | M1 → M2 (ψ) | M1 → M3 |
|---|---|---|---|---|
| Participation density over 325 s | 0.301 | 0.010 (0.004 to 0.017; 5 of 6) | 0.004 (−0.002 to 0.010) | −0.007 |
| `Q_w` per epoch | 0.120 | −0.017 | 0.004 (−0.019 to 0.023) | −0.006 |

### 9.4 Is the join broken? Checks added after the result was seen

`physiology/rehearse_dev_checks.py`, `rehearsal_dev_checks.csv`. These are post hoc. They look only at associations that should be there whatever the answer to the study's question.

| Check | Result |
|---|---|
| Share of the variance of epoch ψ that lies between scored stages | 0.29 to 0.43 in the six. The labels and the readout are aligned |
| Positive control: 16 components added to stage and time, for **global** slow-wave power per epoch | +0.085 (0.050 to 0.119), 6 of 6. On telemetry the same comparison on top of M1 gave +0.055. The join and the models find a signal where one is known to be |
| The same for the primary target | −0.040 (−0.100 to 0.003), 4 of 6 |
| Correlation of ψ with the primary target within night, N2 and N3 | 0.01 to 0.43, median 0.27 |
| Held-out R² for the primary target: ψ alone; stage terms alone; both | 0.039; −0.003 (0.07 at the median); 0.003 |

**Reading.** ψ does follow the front-minus-back contrast weakly within a night. The stage terms follow it about as well, and ψ adds nothing to them out of sample. The pipeline is not at fault: it recovers the control.

### 9.5 What this does and does not say

- It says the machinery runs end to end on ANPHY, and that on these six nights there is no sign of a gain of the size of interest.
- It does not test the hypotheses. Models fitted on five participants generalise poorly here (9.1), and the evaluation fits them on 28.
- It was not used to change anything. The analysis plan was written and hashed before the rehearsal ran.

