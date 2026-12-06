"""Step 4 of Part 4: does calibration recover the magnitudes? Two calibrators, each applied within one map or encoder.
  A  OU null reference: an OU path (drift -x, constant D equal to the latent variance of the target, so the variance matches) is pushed
     through the same map. Its known D gives a factor fD = D_ref / d0_ref(fitted). Calibrated values: d0 * fD; d2 * fD - d2_ref * fD
     (the reference has no state dependence); flag rate minus the reference flag rate (the reference has no jumps). The KM jump-rate estimate is not reference-corrected: on the jump-free
     reference it is 30 to 50 per time unit, so subtraction is meaningless.
  B  Known anchor level: the middle level of the same system (S1 D = 0.125, S2 d2 = 0.1, S3 rate = 0.05) is treated as known.
     Multiplicative factor truth / estimate for barrier/D, d0, t2, the flag rate and the KM jump rate; additive offset for d2. Tested on the other two levels.
Encoder rows: tanh lift only, one calibration per frozen encoder (variant and initialisation).
Inputs: trend_check.csv (S1), trend_check2.csv (S2, S3), latent_var.json, encoder_check2.csv (encoder rows, references included).
Writes calibration_refs.csv (OU references through the five maps), calibration.csv (per map, level and quantity) and calibration_summary.csv.
"""
import json
import numpy as np, pandas as pd
from scipy.signal import lfilter
from run_maps import *
from trend_check2 import observe, MAPS5

seeds = SEEDS[:16]
grid = np.linspace(-4, 4, 4001)
def s1(D): p = dict(SYSTEMS["S1_double_well"]); p["d0"] = D; return p
VAR = json.load(open("latent_var.json"))
for D in [0.0833, 0.125, 0.25]: VAR[f"S1_double_well|{D}"] = float(np.trapezoid(grid**2*rs.stationary_pdf(s1(D), grid), grid))

def ou(v, seed, n=N):
    rng = np.random.Generator(np.random.PCG64(seed+30000)); r_ = np.exp(-DT); S = np.sqrt(v)
    x0 = rng.normal(0, S); return np.r_[x0, lfilter([1.], [1., -r_], rng.normal(0, S*np.sqrt(1-r_*r_), n), zi=[r_*x0])[0]]

# ---- OU references through the five maps (reused from calibration_refs.csv if present; pass --refs to redo)
import sys, os
def make_refs():
    out = []
    for key, v in VAR.items():
        name, lev = key.split("|"); lev = float(lev); pr = dict(a=-1., b=0., d0=v, d1=0., d2=0., lam=0., s=0.)
        base = np.linspace(-2, 2, NB+1) if not name.startswith("S2") else np.linspace(-3*np.sqrt(v), 3*np.sqrt(v), NB+1)
        for mid in MAPS5:
            for seed in seeds:
                y, edges = observe(mid, ou(v, seed), seed, base)
                b, r = analyse_obs(y, 1, pr, edges, None)
                out.append(dict(system=name, level=lev, map=mid, seed=seed, d_ref=v, d0=r["d0"], d2=r["d2"],
                                flag_rate=r["flag_rate"], lam_km=r["lam_km"]))
    out = pd.DataFrame(out); out.to_csv("calibration_refs.csv", index=False); return out
refs = make_refs() if ("--refs" in sys.argv or not os.path.exists("calibration_refs.csv")) else pd.read_csv("calibration_refs.csv")
R = refs.groupby(["system", "level", "map"]).median(numeric_only=True)

# ---- targets
t1 = pd.read_csv("trend_check.csv").rename(columns={"D": "level"}); t1["system"] = "S1_double_well"
t2c = pd.read_csv("trend_check2.csv")
T = pd.concat([t1, t2c], ignore_index=True)
M = T.groupby(["system", "level", "map"]).median(numeric_only=True)
ANCHOR = {"S1_double_well": 0.125, "S2_multiplicative": 0.1, "S3_jump_diffusion": 0.05}

T2X = {D: exact_t2(s1(D)) for D in [0.0833, 0.125, 0.25]}
def truth(sysn, lev, q):
    if sysn == "S1_double_well": return {"bod": .25/lev, "d0": lev, "t2": T2X[lev]}[q]
    if sysn == "S2_multiplicative": return {"d0": .5, "d2": lev}[q]
    return {"flag_excess": lev, "lam_km": lev}[q]
QS = {"S1_double_well": ["bod", "d0", "t2"], "S2_multiplicative": ["d0", "d2"], "S3_jump_diffusion": ["flag_excess", "lam_km"]}

def calibrate(M, R, mapname_col="map"):
    out = []
    for (sysn, lev, mid), row in M.iterrows():
        ref = R.loc[(sysn, lev, mid)]; fD = ref.d_ref/ref.d0
        anc = M.loc[(sysn, ANCHOR[sysn], mid)]; aref = R.loc[(sysn, ANCHOR[sysn], mid)]
        for q in QS[sysn]:
            tr = truth(sysn, lev, q); ta = truth(sysn, ANCHOR[sysn], q)
            if q == "flag_excess":
                raw = row.flag_rate; A = row.flag_rate - ref.flag_rate; B = raw*ta/anc.flag_rate
            elif q == "lam_km":
                raw = row.lam_km; A = np.nan; B = raw*ta/anc.lam_km   # the jump-free reference gives lam_km of 30 to 50, so no subtraction
            elif q == "d2":
                raw = row.d2; A = (row.d2 - ref.d2)*fD; B = row.d2 - (anc.d2 - ta)
            else:
                raw = row[q]; A = raw*fD if q == "d0" else (row.barrier/(row.d0*fD) if q == "bod" else np.nan)
                B = raw*ta/anc[q]
            out.append(dict(system=sysn, level=lev, map=mid, quantity=q, truth=tr, raw=raw, cal_ou=A,
                            cal_anchor=B if lev != ANCHOR[sysn] else np.nan))
    return pd.DataFrame(out)

C = calibrate(M, R)
# ---- encoder rows (references were run inside encoder_check2.py)
E = pd.read_csv("encoder_check2.csv")
E = E[E.lift == "PNL"]                       # tanh lift: every readout follows the latent, so calibration is well posed
E["model_id"] = E.lift + ":" + E.model + "/" + E.init.astype(str)      # one frozen encoder = one initialisation
EM = E[E.kind == "target"].groupby(["model_id", "D"]).median(numeric_only=True)
ER = E[E.kind == "ref"].groupby(["model_id", "D"]).median(numeric_only=True)
er = []
for (m, lev), row in EM.iterrows():
    ref = ER.loc[(m, lev)]; fD = ref.d_true/ref.d0; anc = EM.loc[(m, .125)]
    for q in ["bod", "d0", "t2", "d2"]:
        tr = {"bod": .25/lev, "d0": lev, "t2": row.t2_exact, "d2": 0.}[q]
        ta = {"bod": 2., "d0": .125, "t2": anc.t2_exact, "d2": 0.}[q]
        raw = row[q]
        A = {"bod": row.barrier/(row.d0*fD), "d0": row.d0*fD, "t2": np.nan, "d2": (row.d2-ref.d2)*fD}[q]
        B = row.d2-(anc.d2-ta) if q == "d2" else raw*ta/anc[q]
        er.append(dict(system="S1_double_well", level=lev, map=m, quantity=q, truth=tr, raw=raw, cal_ou=A, cal_anchor=B if lev != .125 else np.nan))
C = pd.concat([C, pd.DataFrame(er)], ignore_index=True); C.to_csv("calibration.csv", index=False)

# error: |estimate - truth| for d2, |ln(estimate / truth)| otherwise (infinite if the estimate is not positive)
rows = []
for (sysn, q), g in C.groupby(["system", "quantity"]):
    g = g.copy(); g["group"] = np.where(g["map"].str.contains(":"), "encoders", "maps")
    for grp, h in g.groupby("group"):
        for col in ["raw", "cal_ou", "cal_anchor"]:
            hh = h.dropna(subset=[col])
            if q == "d2": vals = np.abs(hh[col]-hh.truth)
            else: vals = np.where(hh[col] > 0, np.abs(np.log(np.maximum(hh[col], 1e-12)/hh.truth)), np.inf)
            # ordering kept: for each map, are estimates ordered like the truth across levels
            oks = [float(np.all(np.diff(z.sort_values("truth")[col].values) > 0)) for _, z in hh.groupby("map")
                   if len(z) > 1 and z.truth.nunique() > 1]
            order = float(np.mean(oks)) if oks else np.nan
            rows.append(dict(system=sysn, quantity=q, readouts=grp, version=col, n=len(hh),
                             median_error=float(np.median(vals)) if len(vals) else np.nan,
                             max_error=float(np.max(vals)) if len(vals) else np.nan, share_ordered=order))
S = pd.DataFrame(rows); S.to_csv("calibration_summary.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 400)
print(S.round(3).to_string())
print(C[~C["map"].str.contains(":")].round(3).to_string())
