# Analysis plan for the evaluation participants

Written 14 December 2026, 06:46 UTC, **before** the detector lock was written and before any learned readout was joined to an ANPHY slow-wave table. It replaces the outcome of the research plan (`docs/physiology-plan/paper2_physiology_research_plan.md`, section 6) with the target the investigator chose on that day, and changes nothing else.

**Status: fixed in this file and by the file hashes in section 9. Not committed and not registered.** A commit hash and an external registration (Q17) are the investigator's to add. Until then this is a dated draft, and a later edit cannot be told from the original except by the hashes.

## 1. Data

| | |
|---|---|
| Development | EPCTL14, 03, 10, 21, 27, 09. Used for everything up to this file |
| Evaluation | The other 23 participants of `physiology/results/gate0/split.json`. Not downloaded. `common.participants()` refuses them until `evaluation_release.lock.json` exists, and no script writes that file |
| Exclusion, from counts alone | Fewer than 120 scored N2 and N3 epochs |
| Stage labels | Offset zero to the signal. Sensitivity: labels moved by one epoch either way |

## 2. Learned side (Branch A)

Frozen SleepFM-Clinical encoder and the night-centred CAP ruler, front end `p_raw` (`physiology/channel_map.json`). Per 30 s epoch: the mean of its six centre tokens, for ψ and for the 16 PCA scores. Support of one epoch's value: 325 s. An epoch without a full support has no value. Nothing on this side is fitted to ANPHY.

## 3. Physiology side (Branch B)

As in `detector_spec.md`, locked by `detector_spec.lock.json`.

**Primary outcome.** For each eligible N2 or N3 epoch `e`:

`y_e = log10(P_front) − log10(P_back)`

`P` is the mean 0.5–4 Hz power over the valid electrode-epochs of a region, within the eligible N2 and N3 epochs among `e − 5 … e + 5`. Front is the frontal region of the channel map (23 electrodes); back is parietal and occipital (19). Column `ap_power_s` of `targets.csv`, written by `physiology/targets.py`.

**Secondary outcomes.** Participation density over the same epochs (`density_s`: square root of the sum of `Q_e`). Mean participation per epoch (`q_w`, empirical logit, only epochs with an event, weight `min(N_w, 10)`), reported with its reliability of 0.18.

## 4. Models

All linear after within-night centring; unit weights for the primary outcome; squared error. Fitted with leave-one-participant-out; standardization, spline knots, ridge penalty and coefficients come from the training participants only.

| Model | Features |
|---|---|
| M0 | Stage of the epoch; fractions of W, N1, N3 and REM over the support; elapsed time since sleep onset (natural cubic spline, 3 df); valid weight and artifact burden, epoch and support |
| M1 | M0 + global slow-wave power and event count (epoch and support) + event amplitude (support). No regional quantity |
| M2 | M1 + ψ |
| M3 | M1 + ridge on the 16 scores; grid 0.1 to 10,000, chosen in participant-grouped inner folds |
| M0ψ | M0 + ψ (descriptive) |
| M3ψ | M2 + ridge on the 16 scores |

## 5. Hypotheses

| | Comparison | Status | Error control |
|---|---|---|---|
| H1 | M1 against M2 on the primary outcome | **Primary** | One two-sided sign-flip test over participants, 0.05 |
| H2 | M1 against M3 | Secondary | Fixed sequence H2 then H3 at 0.05 |
| H3 | M2 against M3ψ | Secondary | Tested only if H2 is rejected |
| H5 | M1 against M2 for each secondary outcome | Secondary | Holm over the two |

Effect: `ΔR² = (L_a − L_b) / L_null` per participant, mean over participants, percentile bootstrap interval. Smallest effect of interest: 0.02. A result is called a gain only if the interval excludes zero **and** the mean is at least 0.02. H4 of the research plan (within N2 and within N3) is kept as descriptive; it was not rehearsed.

## 6. Nulls

Circular shift of the learned series by at least 30 min within the night; and another participant's series aligned at sleep onset. Both for M2 and M3, at least 1,000 draws on the evaluation set. A null not centred near zero blocks interpretation.

## 7. Sensitivity and robustness, all descriptive

| Check | Change |
|---|---|
| What the encoder's own channels give directly | M1 also receives the same contrast from F3, F4 against O1, O2 (epoch and support) |
| Overlapping windows | Every eleventh epoch only |
| Front end | `tp_notch` |
| Ruler | Uncentred CAP ruler |
| Reference | Branch B with the average reference |
| Coverage | Only epochs whose window holds at least 6 eligible N2 or N3 epochs |
| Staging offset | Labels moved by one epoch either way |
| Flexible baseline | M1 with each conventional feature as a spline (4 df) |

## 8. What the outcomes will be called

Unchanged from the research plan, section 8, with "participation" read as "front-minus-back slow-wave power". In particular: if H1 fails and H2 holds, the statement is about the 16-component representation, not about ψ.

## 9. Code

SHA-256 of the files that implement this plan are in `analysis_plan.sha256.json`, written when the detector was locked. The repository HEAD is `829bbb5`; none of these files is committed.
