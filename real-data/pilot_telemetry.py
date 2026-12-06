"""First look at the 44 Sleep-EDFx telemetry nights (22 temazepam/placebo pairs).

PCA fitted on these nights only (pilot; the shared PCA in reduce.py replaces it).
Reports variance explained, the clock-artefact R^2 for the chunk and centre readouts,
PC1 by stage, and paired temazepam - placebo differences in hypnogram and PC1 summaries.
"""
import json
import os

import numpy as np
import pandas as pd

OUT = os.environ.get("RD_OUT", "/tmp/rd")
HERE = os.path.dirname(os.path.abspath(__file__))
from reduce import phase_r2  # noqa: E402

meta = pd.read_csv(os.path.join(HERE, "subjects.csv"))
meta = meta[meta.dataset == "edfx_st"].set_index("record")
D = {r: np.load(f"{OUT}/emb/{r}.npz") for r in meta.index}

X = np.concatenate([d["centre"][np.isfinite(d["centre"]).all(1)].astype(np.float64) for d in D.values()])
mu = X.mean(0)
w, v = np.linalg.eigh(np.cov(X.T))
w, v = w[::-1], v[:, ::-1]
cum = np.cumsum(w) / w.sum()
C = v[:, :16].T
# orient PC1 so that wake is positive
rows = []
for r, d in D.items():
    zc = (d["centre"].astype(np.float64) - mu) @ C.T
    zk = (d["chunk"].astype(np.float64) - mu) @ C.T
    st = d["stage"]
    rows.append({"record": r, "zc": zc, "zk": zk, "st": st})
wake = np.concatenate([x["zc"][x["st"] == 0, 0] for x in rows])
sgn = 1.0 if np.nanmean(wake) > 0 else -1.0

out = []
for x in rows:
    z, st = sgn * x["zc"][:, 0], x["st"]
    ok = np.isfinite(z)
    sleep = ok & np.isin(st, [1, 2, 3, 4])
    row = {"record": x["record"], "condition": meta.loc[x["record"], "condition"],
           "subject": meta.loc[x["record"], "subject"],
           "phaseR2_chunk": phase_r2(x["zk"]).mean(), "phaseR2_centre": phase_r2(x["zc"]).mean(),
           "hours": len(st) * 5 / 3600,
           "wake_after_onset_min": ((st == 0) & (np.cumsum(np.isin(st, [1, 2, 3, 4])) > 0)).sum() * 5 / 60,
           "n_awakenings": int((np.diff((st == 0).astype(int)) == 1)[np.cumsum(np.isin(st, [1, 2, 3, 4]))[1:] > 0].sum() // 1),
           "PC1_var_sleep": z[sleep].var(), "PC1_var_all": z[ok].var()}
    for c, s in {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "R"}.items():
        m = ok & (st == c)
        row[f"PC1_mean_{s}"] = z[m].mean() if m.sum() > 30 else np.nan
        row[f"PC1_var_{s}"] = z[m].var() if m.sum() > 30 else np.nan
    out.append(row)
df = pd.DataFrame(out)
df.to_csv(os.path.join(HERE, "pilot_telemetry.csv"), index=False)

pair = df.pivot(index="subject", columns="condition")
summ = {"n_nights": len(df), "variance_explained_16_32_128": [round(cum[15], 3), round(cum[31], 3), round(cum[127], 3)],
        "phaseR2_mean16_chunk_median": round(df.phaseR2_chunk.median(), 4),
        "phaseR2_mean16_centre_median": round(df.phaseR2_centre.median(), 4),
        "PC1_mean_by_stage_median": {s: round(df[f"PC1_mean_{s}"].median(), 2) for s in ["W", "N1", "N2", "N3", "R"]},
        "PC1_var_by_stage_median": {s: round(df[f"PC1_var_{s}"].median(), 2) for s in ["W", "N1", "N2", "N3", "R"]}}
from scipy.stats import wilcoxon  # noqa: E402
for k in ["wake_after_onset_min", "n_awakenings", "PC1_var_sleep", "PC1_mean_N2", "PC1_mean_N3", "PC1_var_N2"]:
    dlt = (pair[(k, "temazepam")] - pair[(k, "placebo")]).dropna()
    summ[f"temazepam_minus_placebo_{k}"] = {"median": round(float(dlt.median()), 3), "n_lower": int((dlt < 0).sum()),
                                            "n": len(dlt), "wilcoxon_p": round(float(wilcoxon(dlt).pvalue), 4)}
json.dump(summ, open(os.path.join(HERE, "pilot_telemetry.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
