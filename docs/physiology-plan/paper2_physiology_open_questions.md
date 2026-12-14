# Physiology manuscript: open questions

Decisions that need the investigator before or during implementation. Each has a recommended default, alternatives, and the first task it holds up. Task numbers refer to `paper2_physiology_implementation_tasks.md`; "Plan" is `paper2_physiology_research_plan.md`; "Recon" is `paper2_physiology_reconnaissance.md`.

**Naming note.** In this repository "Paper 2" means the calibration manuscript. These questions are for the separate physiology manuscript (see Q10).

**Update, 14 December 2026.** Six development participants of ANPHY-Sleep were downloaded and audited after these questions were written (Recon 11; `physiology/results/gate0/gate0_partial_report.md`). Q1, Q2, Q5, Q9, Q13, Q15 and Q20 are revised below, and Q23 to Q25 are new.

**Second update, 14 December 2026.** You approved the package installation. Q2 is done, Q3 and Q18 were settled by default, and the telemetry regression passed. Q5 and Q23 now carry evidence from the six development nights, and the recommendation for them has changed. Q15 has a new unknown (channel order of the artifact matrix).

**Third update, 14 December 2026.** On your instruction ("Follow what yu recommend and do it"; "Lets do all the thing except download all the data") the recommended default of every question below was adopted and recorded in `paper2_physiology_decisions.md`. Q4 to Q9 and Q23 are therefore settled unless you reopen them; Q24 and Q25 stand as they were (query drafted and not sent; nothing more downloaded). **One new blocking question, Q26, came out of Gate 1: the primary target is not reliable.**

**Fourth update, 14 December 2026.** Q26 is answered: you chose the front-minus-back slow-wave power contrast. The detector is locked and the development rehearsal is run; it shows no gain from ψ or the 16 components on the six nights (`physiology/results/gate1/gate1_report.md`, section 9). What now needs you: Q25 (whether and when to download the 23 evaluation participants, about 70 GB), Q17 and Q22 (committing and registering `analysis_plan.md` before that download), and Q24 (the drafted query to the dataset authors).

## Summary

| # | Decision | Recommended default | Blocks |
|---|---|---|---|
| **Blocking** | | | |
| Q1 | Obtain ANPHY-Sleep, and where to put it | Partly answered: 6 development participants are in `data/osf.io/r26fh/`. The rest is Q25 | T19 |
| Q2 | Add packages to the uv environment | **Done**: torch, einops, loguru, pandas, nisplus, h5py, pinned in `uv.lock` (uncommitted) | none |
| Q3 | Persistent cache location | **Default taken**: `/home/ronald/research/cache/physiology/`. Say so if it should move | none |
| Q4 | Primary ruler | Night-centred CAP ruler; uncentred as secondary | T12, Gate 0 |
| Q5 | Channel list and reference, both branches (revised twice) | Branch A: F3, F4, C3, C4, O1, O2 to contralateral P10/P9, no notch (`p_raw`); TP10/TP9 with notch as the robustness variant. Branch B: mean of TP9 and TP10 | T12 lock, T14, Gate 0 |
| Q6 | Spatial weights for `Q_e` | Clipped spherical cell areas from the dataset's average positions | T11, Gate 0 |
| Q7 | Electrodes behind the conventional baseline | All valid high-density electrodes | T18, Gate 1 lock |
| Q8 | Smallest effect of interest and reliability threshold | `ΔR²` = 0.02; reliability 0.6 | T18, Gate 1 lock |
| Q9 | Development and evaluation split | 6 and 23. The seeded order is fixed and the first six are opened; the size can only be raised | T14 |
| Q23 | 60 Hz notch in the Branch A front end (new, revised) | No notch in the primary front end; notched variant prespecified as robustness. Decided together with Q5 | T12 lock |
| Q24 | Offset between staging and signal (new) | Ask the dataset authors; assume zero meanwhile, with a one-epoch sensitivity analysis | Gate 0 criterion b |
| Q25 | Storage for the other 23 participants (new) | Delete each archive once its extraction is verified, or add storage | T19 |
| Q26 | Primary target, after `Q_w` failed the reliability threshold (new) | **Answered**: front-minus-back slow-wave power over the 325 s support as primary; participation density and `Q_w` as secondary | none |
| **Non-blocking** | | | |
| Q10 | Manuscript numbering and file names | Keep the requested file names; add no number to code or folders | none |
| Q11 | Re-download CAP for ruler seed sensitivity | Not for the minimum study | T21 scope |
| Q12 | External detector as a cross-check | In-repository detector; optional YASA comparison on development nights | T15 |
| Q13 | Code folder name | `physiology/` | T05 onward (name only) |
| Q14 | Primary loss | Weighted squared error on the empirical logit | T18 |
| Q15 | Use of the dataset's artifact matrix | Own rule as primary; dataset matrix as comparison | T14 |
| Q16 | The three uncommitted working-tree files | Leave as they are; investigator commits or stashes | T02 |
| Q17 | External registration of the locked plan | Yes, a timestamped registration at T18 | T18 |
| Q18 | CUDA build of torch | **Settled**: the default wheel was installed and run on CPU; 17 to 37 s per night, so no GPU run is planned | none |
| Q19 | Missing `SC4262` hypnogram | Fetch only if cassette is used | none |
| Q20 | Licences | Confirm and record before submission | none |
| Q21 | Prospective extension | Defer until Gate 2 gives A or C | none |
| Q22 | Committing these documents | Investigator's choice; nothing has been committed | none |

## Blocking questions

### Q1. Obtain ANPHY-Sleep?

- **State on 14 December:** you asked for part of the dataset to be downloaded. The five shared files and the six development participants are in `/home/ronald/research/data/osf.io/r26fh/`, verified against the OSF hashes and set read-only (47.8 GB). The remaining decision is Q25. The text below is as originally written; its statement about `EPCTL08.zip` was wrong, since all 29 archives are on OSF (Recon 11.2).
- **Why it matters:** the cohort is not on disk (Recon 4.4). Without it there is no spatial target and the study as titled cannot be done.
- **Facts:** published on OSF under CC0 1.0. The descriptor names one compressed archive; the OSF activity log also shows per-participant archives (`EPCTLnn.zip`), and one of them (`EPCTL08.zip`) removed on 25 March 2026. Uncompressed size is estimated at about 140 GB from the published channel count, rate and duration; archive sizes are unknown. Free disk is 165 GB.
- **Recommended:** approve the download. Before starting, list the OSF storage to see how many participants are available and how large the archives are. Keep the archives, and extract one participant at a time into scratch space; or provide a second disk.
- **Alternatives:**
  1. Full extraction next to the archive, if the archive turns out small enough.
  2. Download and keep only a derived, decimated copy. Not recommended: the raw files would no longer be verifiable against the manifest.
  3. Do not download. The study becomes the sparse-channel track on Sleep-EDFx with non-spatial targets, and every regional claim is dropped (Plan, Gate 0 failure).
- **Needs from you:** approval, and the storage choice. Planning made no download.

### Q2. Environment additions

- **State on 14 December, second update:** done on your approval. torch 2.15.0, einops 0.8.2, loguru 0.8.0, pandas 3.1.2, nisplus 0.1.0, h5py 3.16.0; nothing already installed changed version. `pyproject.toml` and `uv.lock` are modified and uncommitted. The telemetry regression (T05) passed with these versions, which answers the "unknown" below as far as it can be answered.
- **Why it matters:** the current environment cannot import the encoder or the ruler code (Recon 2.3).
- **Recommended:** `uv add torch einops loguru pandas nisplus h5py`, versions resolved and locked. Record them in a short note. `h5py` was added to the list on 14 December: the dataset's artifact matrices are MATLAB v7.3 files and nothing installed reads them (Recon 11.5).
- **Alternatives:** a separate environment for Branch A only, leaving the current one untouched. Costs a second lock file and two interpreters.
- **Unknown:** which versions produced the committed results. The telemetry regression test (T05) is the check.
- **Needs from you:** approval to change `pyproject.toml` and `uv.lock`.

### Q3. Persistent cache location

- **State on 14 December, second update:** the recommended default was used: `/home/ronald/research/cache/physiology/` (0.8 GB so far). It can be moved by setting `PHYSIO_CACHE`.
- **Why it matters:** the pipeline's default cache is `/tmp/rd`. `/tmp` is a 16 GB RAM-backed filesystem and its previous contents are gone (Recon 4.1).
- **Recommended:** `/home/ronald/research/cache/` (sibling of the repository), passed through the existing `RD_OUT` variable and a new one for physiology outputs. Small reports go in the repository; arrays do not.
- **Alternatives:** inside the repository under the git-ignored `artifacts/`; an external disk.
- **Needs from you:** a path.

### Q4. Primary ruler

- **Why it matters:** the two CAP rulers behave differently, and "which ruler is used decides which effects are" seen, in the words of the real-data research note.
- **Recommended:** night-centred CAP ruler (`stage2_cap_global_v3_nightcentred`, seed 2) as primary; uncentred as a prespecified secondary readout. Reasons are in Plan 3.1.
- **Alternatives:**
  1. Uncentred as primary. Not recommended: 98.8% of its variance lies between recordings.
  2. A new ruler fitted on ANPHY. Not as primary: it would not be frozen with respect to the evaluation cohort. It is kept as a cross-fitted sensitivity check.
  3. Refit the CAP ruler with more seeds and save them all. Requires Q11.
- **Known weakness to accept or address:** two of five seeds agreed with the saved one in the main run; a later eight-seed audit found seven consistent seeds and one collapsed (Recon 6.2).
- **Needs from you:** confirmation, before any ANPHY target is computed.

### Q5. Branch A channel list and reference

- **Why it matters:** the encoder takes at most ten EEG and EOG channels. The rule-based mapper would not recognise most 10–10 labels and would take whichever ten come first in the file (Recon 8). The list must be fixed before targets exist.
- **Found in the files (Recon 11.3):** no mastoid electrode is stored. The stored signals behave as if referenced to (C3 + C4)/2, so stored C3 and C4 are mirror images [inferred from the signals; the descriptor does not say]. TP9 and TP10, the usual mastoid sites, carry 6 to 53% of their variance at 60 Hz. P9 and P10, 2.7 and 3.8 cm away, carry under 2%. EOG is two channels. Chin, each leg and the ECG are stored as two separate electrodes.
- **Evidence from the six development nights (Gate 0 report 3.11):** five front ends were run. With the night-centred ruler, stage η² of ψ is 0.34 to 0.38 under all of them. Changing only the reference site changes ψ little (r 0.96 to 0.99). Changing only the notch changes it more (r 0.87 to 0.91; 0.82 to 0.88 within stage). EOG1 behaves as the left eye and EOG2 as the right [inferred from their resemblance to F9 and F8/F10].
- **Recommended (second revision):** as the primary Branch A front end, the list below with P10/P9 as the reference sites and no notch (`p_raw`); as the prespecified robustness variant, TP10/TP9 with a notch (`tp_notch`). Reasons are under Q23. The paragraph below is the first revision and is kept for the record.
- **Recommended (revised):** F3, F4, C3, C4, O1, O2, each re-referenced to the contralateral TP site (TP10 for the left, TP9 for the right), together with the notch in Q23; `EOG1`, `EOG2`; `ECG1 − ECG2`; `ChEMG1 − ChEMG2`; `LLEG+ − LLEG-`; `RLEG+ − RLEG-`. No respiratory block. For Branch B: the mean of TP9 and TP10 as the primary reference, average reference as the alternative. A second Branch A list for the montage check, for example Fz, Cz, Pz with the same reference and peripheral channels.
- **Alternatives:**
  1. P10 and P9 as the reference sites. Little line noise, so no notch is needed for the EEG; further from the mastoid.
  2. Stored signals as they are. Not recommended: C3 and C4 would be one channel, and the montage would differ from the mastoid-referenced one the plan assumed for the encoder.
  3. Ten EEG channels and no EOG; EEG only with the other blocks zeroed (further from what the ruler cohort looked like).
- **Still unknown:** the recording reference as documented by the authors; which of `EOG1`/`EOG2` is left; the polarity convention of the leg and ECG pairs.
- **Needs from you:** the list and reference for Branch A and the reference for Branch B, before any target is computed.

### Q6. Spatial weights

- **Why it matters:** the brief requires weights fixed in advance. With uneven electrode spacing, uniform weights over-count dense regions.
- **Recommended:** the area of each electrode's cell on the unit sphere from the dataset's average positions, clipped at a stated maximum so that edge electrodes do not dominate. Uniform weights as a robustness check.
- **Alternatives:** uniform as primary (simpler, and common in the literature); region-balanced weights (each of five regions counts equally).
- **Needs from you:** a choice. It must be made before participation is computed for anyone.

### Q7. What the conventional baseline is allowed to see

- **Why it matters:** this decides how hard M1 is to beat, and so what "beyond conventional measures" means.
- **Recommended:** global power, event rate and amplitude from **all** valid high-density electrodes. ψ, which saw eight EEG and EOG channels, must then add to a baseline that saw 83.
- **Alternative:** baseline features from the Branch A channels only. That asks a different question: does the learned coordinate extract more from a clinical montage than conventional features extract from the same montage? Planned as a secondary analysis either way.
- **Needs from you:** which of the two is the primary framing.

### Q8. Smallest effect of interest and the reliability threshold

- **Why it matters:** outcomes A to E are defined against these numbers (Plan 8). They must be fixed before the evaluation run, by a scientific judgement and not by the data.
- **Recommended defaults:** SESOI of 0.02 in `ΔR²` (two percent of within-night variance of the target); odd/even-event reliability of `Q_w` at least 0.6; reliable variance remaining after M1 at least twice the SESOI.
- **Basis:** these are proposals for discussion. No external evidence was found locally for a particular value, and none is claimed.
- **Alternatives:** express the SESOI as a share of the noise ceiling (for example 10% of the reliable variance that M1 leaves); a stricter reliability of 0.7.
- **Needs from you:** the numbers, at the latest at T18.

### Q9. Split

- **State on 14 December:** the seeded order of all 29 was written to `physiology/results/gate0/split.json` before any participant file was downloaded. The first six (EPCTL14, EPCTL03, EPCTL10, EPCTL21, EPCTL27, EPCTL09) have been downloaded and audited. A larger development set takes the next identifiers in that order (EPCTL24, EPCTL15, ...). A smaller one is no longer possible. Stratifying by sex or age is no longer possible either without redrawing.
- **Recommended:** 6 development and 23 evaluation, drawn by a fixed seed from the sorted identifiers, written to a file before any ANPHY signal or annotation is opened (Plan 4.2).
- **Alternatives:** 8 and 21 (more room to develop; minimum detectable standardized effect rises from about 0.61 to 0.64); 4 and 25 (0.58, but thin for judging reliability); stratify the draw by sex or age from the participant table (reasonable if that table can be read without opening signals).
- **Needs from you:** confirmation of the sizes, and the replacement rule for a development participant with too little N3. For reference, N3 in the six is 51.5 to 107.5 min, and 48.6 to 108.0 min across all 29 in the published participant table.

### Q23. 60 Hz notch in the Branch A front end (new)

- **Why it matters:** `real-data/prepare.py::resample` low-passes at 64 Hz, so 60 Hz reaches the encoder. In the six development recordings the chin difference is 1 to 82% line noise by variance, and TP9 and TP10 are 6 to 53% (Recon 11.3). The front end is meant to be frozen, so a change must be decided once, before targets exist.
- **Found since (second update):** the released SleepFM preprocessing (`sleepfm/preprocessing/preprocessing.py`) low-passes, resamples and standardizes; it has no notch [verified]. Whether the recordings it was trained on were already notched at acquisition is not known. On the six development nights the notch brings no gain in stage separation, and ψ with and without it shares about two thirds to three quarters of its within-stage variance.
- **Recommended (changed):** no notch in the primary front end, with P9/P10 as reference sites so that the EEG channels stay clean (`p_raw`); the notched TP variant (`tp_notch`) as a prespecified robustness analysis. The first recommendation was the reverse. The reason for the change: the instrument is described as frozen, and the un-notched setting adds nothing to the released preprocessing; the notched variant then tests directly whether a result depends on line noise.
- **Cost of the recommended setting:** the chin channel keeps its line noise, up to 55% of its variance in one of six participants.
- **Alternative:** the reverse assignment (notched as primary). Defensible if you would sooner remove a known non-physiological component at the source.
- **Constraint:** whichever is chosen is fixed before any slow-wave target is joined, and is not chosen by its association with a target.
- **Needs from you:** a choice, together with Q5. Both variants are already cached for the development nights, so nothing waits on this until the Gate 1 lock.

### Q24. Offset between the staging file and the signal (new)

- **Why it matters:** stage is a covariate in every model and defines the N2 and N3 subsets. Gate 0 criterion b asks for a documented offset.
- **Found (Gate 0 report 3.7):** staging came from a Polysmith report and the signal from an AnyWave export; neither states the relation of their clocks. A scan of slow-wave power against shifted labels fits best at +10 to +35 s in all six participants. A shift of −30 s is worse than zero in all six. The same scan on 44 Sleep-EDFx nights with a known zero offset gave +10 s or more in 6 of 44. So the labels may be early by part of an epoch, or the lean may reflect scoring habits; the data do not separate the two.
- **Recommended:** ask the dataset authors. Meanwhile assume zero, and add a prespecified sensitivity analysis with the labels moved one epoch later.
- **Alternative:** estimate a per-participant offset from the scan and apply it. Not recommended: it tunes the labels to the signal.
- **Not affected:** the alignment of Branch A to Branch B, which are both in signal time.
- **Needs from you:** whether to write to the authors, and agreement on the interim rule.

### Q25. Storage for the other 23 participants (new)

- **Facts:** their archives total 70.5 GB [verified from the OSF listing]. Extracted they would take about 113 GB [extrapolated from the six]. 120 GB is free. The six downloads ran at 1.8 to 4.9 MB/s, so roughly 5 to 10 hours for the rest [extrapolated].
- **Recommended:** download when the Gate 1 lock is near, verify each archive against the OSF hash, extract, verify the extraction, then delete the archive. The hashes remain in `osf_listing.csv`, so the files stay checkable.
- **Alternatives:** keep archives only and extract one participant at a time during processing; add a disk and keep both.
- **Constraint:** `physiology/fetch.py` refuses evaluation identifiers by design. Lifting that is a deliberate step, to be taken only when you say so.
- **Needs from you:** when, and which storage option.

### Q26. Primary target after the Gate 1 result (new)

- **Facts** [verified on the six development nights, Branch B data only; `physiology/results/gate1/gate1_report.md`]: the odd/even-event reliability of `Q_w` within stage is 0.18 at the median (0.05 to 0.55); the threshold fixed beforehand is 0.6. Events of at least three electrodes, thresholds × 0.5, × 0.8 and × 1.2, relative thresholds, at least three or five events per epoch, stricter validity, uniform weights, anchor-based matching, and windows up to 330 s all stay below 0.6 (best: 0.53). Interleaved electrode halves agree at 0.84 to 0.95, so the events are measured precisely; it is their spread that varies from wave to wave and hardly from epoch to epoch.
- **Recommended:** the front-minus-back contrast of slow-wave power over the 325 s support of the readout as the primary target (reliability 0.74, range 0.66 to 0.81; M1 explains 11% of it; reproducible share left 0.64, lowest 0.51). Participation density as the first secondary target, `Q_w` reported as a target that failed reliability. This is the one revision the plan allows.
- **Alternatives:** participation density over 325 s as primary (reliability 0.90, but M1 explains 85%, and one participant has 0.038 left against the 0.04 needed); `Q_w` at thresholds × 0.5 over 330 s (0.53, still short); stop, and record outcome E for the participation target.
- **Not recommended:** lowering the 0.6 threshold now that the result is known.
- **Consequence of the recommendation:** the manuscript's claim narrows from participation to regional power topography, and the working title should follow. The detector is then needed only for secondary targets.
- **Ordering, for the record:** the recommendation was logged in the decisions record at 06:30 UTC, before the Sleep-EDFx rehearsal put any learned quantity beside a slow-wave quantity, and that rehearsal used an outcome that is not among the options.
- **Answer, 14 December 2026, 06:44 UTC:** the recommended option. Recorded in the decisions record; the detector was locked at 06:47:36 UTC.

## Non-blocking questions

### Q10. Numbering and names

- **Fact:** the repository calls the calibration study "Paper 2" (Recon 3). These four files carry `paper2_physiology_` because that was requested.
- **Recommended:** leave these names; use no manuscript number in new code, folders or figures (`physiology/`, not `paper2/` or `paper3/`). Nothing has been renamed.
- **Alternative:** rename these four files later to match whatever numbering is adopted. That is a decision for you.

### Q11. Re-download CAP?

- **What it would allow:** seed sensitivity of the CAP ruler with all seeds saved; unrounded pooled constants; a record of which channels each CAP night contributed.
- **Cost:** download of the CAP database from PhysioNet and re-embedding of 65 nights. Size and time not estimated here.
- **Recommended:** not for the minimum study. Use the cross-fitted ANPHY ruler for seed sensitivity. Revisit if a reviewer asks or if Gate 2 gives outcome A.

### Q12. An established package as a cross-check

- **Recommended:** write a small tested detector in the repository, and compare its event counts with an established package on a few development nights if you approve one more dependency.
- **Alternative:** use the package as the detector. It would bring in more dependencies and defaults designed for single clinical channels.
- **Either way:** every threshold is checked against its original paper at T15. The plan cites none from memory as fact.

### Q13. Code folder

- **State on 14 December:** `physiology/` was created with this default, to hold the download and audit scripts and `results/gate0/`. Nothing is committed, so it can still be renamed.
- **Recommended:** `physiology/` at the top level beside `real-data/` and `level2/`, with `README.md`, `DESIGN.md`, `results/`, `figures/`; library code in `src/` with tests.
- **Alternative:** a separate repository that depends on this one. Cleaner separation of manuscripts; more overhead while the front end is still being pinned.

### Q14. Primary loss

- **Recommended:** weighted squared error on the empirical logit of `Q_w` (Plan 6.1).
- **Alternatives:** fractional-logit quasi-likelihood on `Q_w`; a beta-binomial model of participating electrode counts. Both respect the bounded outcome more directly and both need iterative fitting inside every fold. Proposed as a sensitivity analysis if you want one.

### Q15. The dataset's artifact matrix

- **Fact [published]:** a zero means "artifact, or not in the sleep stage of interest", so zeros are ambiguous.
- **Facts [verified 14 December, six development participants; Gate 0 report 3.9]:** the matrices are now read. Inside the scored night a zero means artifact; the ambiguity in the published description applies only to the unscored `L` epochs. The file's own stage vector swaps the codes for wake and REM in one of six participants. The matrix carries no channel labels and its column order is not established, so it can be used per epoch but not yet per electrode.
- **Needs from you:** whether to ask the dataset authors for the column order (together with Q24).
- **Recommended:** Branch B applies its own rule, fixed on development participants, and reports agreement with the dataset's matrix where that matrix is defined.
- **Alternative:** use the dataset's matrix as the primary rule in the stages it covers. Simpler and externally documented, but ties the target to another tool's choices.

### Q16. Uncommitted changes in the working tree

- **Fact:** `scripts/inspect_sleep_edf.py`, `src/data/sleep_edf.py` and `tests/test_sleep_edf_inspection.py` were already modified when planning began. They were not touched.
- **Recommended:** commit or stash them before implementation starts, so that new work on `src/` and `tests/` has a clean base.

### Q17. Registration

- **Recommended:** register the locked analysis plan (T18) with a timestamp, for example on OSF, before the evaluation run. With 23 evaluation participants and many defensible analysis choices, a dated plan is the main protection against doubt about flexibility.
- **Alternative:** a tagged commit only.

### Q18. GPU

- **State on 14 December, second update:** the default torch wheel (CUDA-capable) was installed and every run used the CPU with 8 threads: median 17 s per telemetry night and 37 s per ANPHY night. All 29 ANPHY nights would take about 18 minutes per front end [extrapolated]. No GPU run is needed.
- **Fact:** an 8 GB GPU is present. The repository's code runs the encoder on CPU and no GPU timing exists.
- **Recommended:** CPU build first; time one night; decide then. A CUDA run should be checked against the CPU output on one night before use.

### Q19. `SC4262` hypnogram

- **Fact:** the PSG is local, the hypnogram is not, and `SHA256SUMS.txt` lists it.
- **Recommended:** fetch that one file only if cassette nights enter any analysis.

### Q20. Licences

| Resource | Licence | Source |
|---|---|---|
| SleepFM-Clinical code and weights | CC BY-NC 4.0 | Local `LICENSE` file |
| ANPHY-Sleep data | CC0 1.0 Universal | OSF record, read on the web. The local copy holds no licence file; `Readme.txt` does not state one. The descriptor article is CC BY-NC-ND 4.0 |
| Sleep-EDF Expanded | Not stored locally | To be confirmed on PhysioNet |
| CAP Sleep Database | Not stored locally | To be confirmed on PhysioNet |

The non-commercial term on the encoder applies to anything built on its weights. Recommended: record each licence and citation in the future `physiology/README.md`.

### Q21. Prospective extension

- **Recommended:** defer. The current pipeline has three whole-night steps and a symmetric context window, so none of its outputs is prospective (Plan 9). Revisit only after Gate 2 with outcome A or C.

### Q22. Committing the planning documents

- **Fact:** four Markdown files were added under `docs/physiology-plan/`. Nothing was committed or pushed.
- **Needs from you:** whether to commit them, and to which branch.
