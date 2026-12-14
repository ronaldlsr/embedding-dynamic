# Draft query to the ANPHY-Sleep authors

Not sent. Drafted 14 December 2026 for the investigator to edit and send.

---

Subject: ANPHY-Sleep (OSF r26fh): four questions about the files

Dear authors,

We are using the ANPHY-Sleep dataset and would be grateful for four clarifications. The examples come from EPCTL03, EPCTL09, EPCTL10, EPCTL14, EPCTL21 and EPCTL27.

1. **Clock of the staging files.** Does time zero in `EPCTLnn.txt` equal the first sample of `EPCTLnn.edf`? Slow-wave power fits the stage labels slightly better when the labels are moved 10 to 35 s later, in all six recordings. In four of the six the last listed epoch ends up to 27 s after the end of the EDF.

2. **Channel order of the artifact matrices.** `artndxn` has 83 rows and no labels. Is the order that of `Co-registered average positions.pos`, or of the EDF (which stores `CP5` after the peripheral channels), or another?

3. **Stage codes in `visnum`.** In five of the six files wake is 1 and REM is 0. In `EPCTL10` they appear reversed. Is that intended?

4. **Recording reference.** Stored `C3` and `C4` correlate at −0.998 and their sum is close to zero, which suggests a reference at the mean of C3 and C4. The files contain the annotation `A1+A2 OFF`. What was the recording reference, and were mastoid or earlobe electrodes recorded?

Two smaller points, in case they are useful to you: 54 of the 83 scalp channels carry 60 Hz noise at 10% or more of their variance, while the 10–20 set and the lowest ring carry almost none; and the EDF start dates read 20 or 21 December 2023 in all six files.

With thanks,
