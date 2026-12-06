"""Figures for Level 2 calibration (writes level2/figures/fig_l2_*.png at 300 dpi).

Visual style matches paper-2/manuscript/figures/make_manuscript_figs.py:
  - Palette: NAVY, TEAL, LT, ORG, RUST, PUR, GREY
  - Clean axes (no top/right spines, light grid alpha=0.18, font.size=9.5)
  - Panel letters (A, B, C, ...) without redundant in-axes titles duplicating captions

Figures:
  fig_l2_1_chain.png        : The Level 2 chain on record S1_00 (hidden state + mixing weight,
                              30-s Fpz-Cz excerpts, delta-band power vs x, and readouts vs x
                              once /tmp/l2/readouts/S1_00.npz exists).
  fig_l2_2_fidelity.png     : Readout fidelity |r| to x across groups and between-record
                              variance share (from results/fidelity.csv, readout_summary.csv).
  fig_l2_3_recovery.png     : Recovered vs true dynamical quantities per readout (from
                              results/km_records.csv, classification.csv).
  fig_l2_4_nulls_calib.png  : Null controls, trend ordering, and calibration (from
                              results/classification.csv, trend.csv, calibration.csv).

Run:
  python make_figures_level2.py            # builds all figures whose inputs exist
  python make_figures_level2.py l2_1       # builds Figure L2-1 only
"""
from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
L2_OUT = Path(os.environ.get("L2_OUT", "/tmp/l2"))
DPI = 300

# Palette matched to manuscript/figures/make_manuscript_figs.py
NAVY = "#1b344a"
GREY = "#8a8f94"
TEAL = "#116f67"
ORG = "#c98a3c"
RUST = "#a54816"
LT = "#4f9a8f"
PUR = "#6b4c9a"

BASE_RC = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.18,
    "font.size": 9.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
}

READOUT_ORDER = [
    "truth",
    "oracle",
    "oracle_bas",
    "oracle_emg",
    "pc1_syn",
    "pc1_syn_rc",
    "psi_syn",
    "psi_syn_rc",
    "psi_real",
    "pc1_real",
    "psi_real_nc",
    "pc1_real_nc",
]

READOUT_LABELS = {
    "truth_raw": "Truth (raw)",
    "truth": "Truth (z)",
    "oracle": "Oracle (all)",
    "oracle_bas": "Oracle (BAS)",
    "oracle_emg": "Oracle (EMG)",
    "pc1_syn": "PC1 (syn)",
    "pc1_syn_rc": "PC1 (syn, rc)",
    "psi_syn": "ψ (syn)",
    "psi_syn_rc": "ψ (syn, rc)",
    "psi_real": "ψ (CAP)",
    "pc1_real": "PC1 (CAP)",
    "psi_real_nc": "ψ (CAP, nc)",
    "pc1_real_nc": "PC1 (CAP, nc)",
}

READOUT_COLORS = {
    "truth_raw": "#0f202f",
    "truth": NAVY,
    "oracle": TEAL,
    "oracle_bas": LT,
    "oracle_emg": "#7db8b0",
    "pc1_syn": ORG,
    "pc1_syn_rc": "#e0a95b",
    "psi_syn": RUST,
    "psi_syn_rc": "#cf6c38",
    "psi_real": PUR,
    "pc1_real": GREY,
    "psi_real_nc": "#b84a27",
    "pc1_real_nc": "#666b70",
}


def add_panel_label(ax, letter, x=-0.06, y=1.06):
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def _zscore_finite(arr):
    arr = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return arr
    out = np.full_like(arr, np.nan)
    sd = arr[ok].std()
    out[ok] = (arr[ok] - arr[ok].mean()) / (sd if sd > 0 else 1.0)
    return out


def _pick_estimator(df, preferred=("km_real", "level1")):
    if "estimator" not in df.columns:
        return df
    avail = set(df["estimator"].dropna().unique())
    for est in preferred:
        if est in avail:
            return df[df["estimator"] == est]
    return df


def _pick_lag(df, lag_tok=1):
    if "lag_tokens" not in df.columns:
        return df
    sub = df[df["lag_tokens"] == lag_tok]
    return sub if not sub.empty else df


# =====================================================================
# Figure L2-1: The Level 2 chain on record S1_00
# =====================================================================
def make_fig_l2_1():
    emb_path = L2_OUT / "emb" / "S1_00.npz"
    src_path = L2_OUT / "src" / "ST7011.npz"
    if not emb_path.exists() or not src_path.exists():
        print(f"[skip L2-1] missing {emb_path} or {src_path}")
        return False

    sys.path.insert(0, str(HERE))
    import make_corpus as mc  # noqa: E402

    plt.rcParams.update(BASE_RC)
    emb = np.load(emb_path)
    x = emb["x"].astype(np.float64)
    n_tok = len(x)
    t_hr = np.arange(n_tok) * 5.0 / 3600.0
    k_mix = mc.K_MIX

    src = dict(np.load(src_path))
    sig = mc.synth(x, src, 7000)
    fpz = sig["BAS"][0].astype(np.float32).reshape(n_tok, mc.PATCH)  # (6000, 640) at 128 Hz

    # Find 30-s (6-token) windows near low (-1.1), mid (0.0), and high (+1.1) x
    win_mean = np.convolve(x, np.ones(6) / 6.0, mode="valid")
    win_std = np.array([x[i : i + 6].std() for i in range(n_tok - 5)])
    excerpts = []
    for label, target, col in (
        ("Low x (mostly wake)", -1.1, ORG),
        ("Middle x (mixed)", 0.0, TEAL),
        ("High x (mostly N3)", 1.1, NAVY),
    ):
        idx = int(np.argmin(np.abs(win_mean - target) + 0.5 * win_std))
        xm = float(win_mean[idx])
        wm = float(1.0 / (1.0 + np.exp(-k_mix * xm)))
        seg = fpz[idx : idx + 6].reshape(-1)
        excerpts.append((label, idx, xm, wm, col, seg))

    # Delta-band power (0.5-4 Hz) per 5-s token
    freqs = np.fft.rfftfreq(mc.PATCH, d=1.0 / 128.0)
    win = np.hanning(mc.PATCH)[None, :]
    psd = np.abs(np.fft.rfft(fpz * win, axis=1)) ** 2
    delta_mask = (freqs >= 0.5) & (freqs <= 4.0)
    delta_log = np.log10(psd[:, delta_mask].mean(axis=1) + 1e-12)
    r_delta = float(np.corrcoef(x, delta_log)[0, 1])

    ro_path = L2_OUT / "readouts" / "S1_00.npz"
    has_readouts = ro_path.exists()

    if has_readouts:
        fig = plt.figure(figsize=(11.0, 9.2), layout="constrained")
        gs = GridSpec(3, 2, figure=fig, height_ratios=[1.05, 1.35, 1.35], width_ratios=[1.35, 1.0])
    else:
        fig = plt.figure(figsize=(11.0, 6.4), layout="constrained")
        gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.35], width_ratios=[1.35, 1.0])

    # ---- Panel A: Hidden state x(t) and mixing weight w(t) ----
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.plot(t_hr, x, color=NAVY, lw=0.75)
    ax_a.axhline(0.0, color=GREY, lw=0.7, ls="--", zorder=1)
    ax_a.set_xlim(0, t_hr[-1])
    ax_a.set_ylim(-2.05, 2.05)
    ax_a.set_xlabel("Time (hours)")
    ax_a.set_ylabel("Hidden state x(t)", color=NAVY)
    ax_a.tick_params(axis="y", colors=NAVY)

    for short, (_, idx, xm, wm, col, _) in zip(("Low", "Mid", "High"), excerpts):
        t0 = idx * 5.0 / 3600.0
        ax_a.axvline(t0, color=col, lw=1.0, ls=":", alpha=0.85)
        ax_a.plot(t0, xm, "o", color=col, ms=5.0, mec="white", mew=0.7, zorder=5)
        ax_a.text(
            t0 + 0.08,
            1.88,
            short,
            color=col,
            fontsize=8.2,
            fontweight="bold",
            va="top",
            ha="left",
        )

    def x_to_w(val):
        return 1.0 / (1.0 + np.exp(-k_mix * np.clip(val, -10.0, 10.0)))

    def w_to_x(val):
        v = np.clip(val, 1e-6, 1.0 - 1e-6)
        return np.log(v / (1.0 - v)) / k_mix

    sec_y = ax_a.secondary_yaxis("right", functions=(x_to_w, w_to_x))
    sec_y.set_ylabel("Mixing weight w (N3 share)", color=TEAL)
    sec_y.set_yticks([0.05, 0.15, 0.5, 0.85, 0.95])
    sec_y.tick_params(axis="y", colors=TEAL)
    sec_y.spines["right"].set_visible(True)
    sec_y.spines["right"].set_color(TEAL)
    add_panel_label(ax_a, "A", x=-0.045, y=1.04)

    # ---- Panel B: Three 30-s Fpz-Cz excerpts (stacked vertically) ----
    ax_b = fig.add_subplot(gs[1, 0])
    t_seg = np.arange(6 * mc.PATCH) / 128.0
    offsets = [7.5, 0.0, -7.5]
    for off, (label, idx, xm, wm, col, seg) in zip(offsets, excerpts):
        ax_b.plot(t_seg, np.clip(seg, -3.5, 3.5) + off, color=col, lw=0.65)
        ax_b.axhline(off, color=GREY, lw=0.4, alpha=0.45, zorder=0)
        x_str = "0.00" if abs(xm) < 0.005 else f"{xm:+.2f}"
        ax_b.text(
            0.3,
            off + 2.85,
            f"{label}  (x = {x_str}, w = {wm:.2f})",
            color=col,
            fontsize=8.2,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
    ax_b.set_xlim(0, 30.0)
    ax_b.set_ylim(-11.2, 11.8)
    ax_b.set_yticks([])
    ax_b.set_xlabel("Time within 30-s excerpt (s)")
    ax_b.set_ylabel("Fpz-Cz (z-scored, offset)")
    ax_b.grid(axis="x", alpha=0.18)
    ax_b.grid(axis="y", visible=False)
    add_panel_label(ax_b, "B", x=-0.06, y=1.04)

    # ---- Panel C: Delta-band power of Fpz-Cz vs x ----
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.scatter(x, delta_log, s=4, alpha=0.14, color=LT, edgecolors="none", rasterized=True)
    edges = np.linspace(-1.55, 1.55, 22)
    centers, med, q25, q75 = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() >= 15:
            centers.append(0.5 * (lo + hi))
            med.append(np.median(delta_log[m]))
            q25.append(np.quantile(delta_log[m], 0.25))
            q75.append(np.quantile(delta_log[m], 0.75))
    ax_c.fill_between(centers, q25, q75, color=NAVY, alpha=0.18, label="Binned IQR")
    ax_c.plot(centers, med, color=NAVY, lw=2.0, label="Binned median")
    ax_c.set_xlabel("Hidden state x")
    ax_c.set_ylabel(r"$\log_{10}$ delta power (0.5–4 Hz)")
    ax_c.set_xlim(-1.75, 1.75)
    ax_c.text(
        0.04,
        0.94,
        f"r = {r_delta:.2f} (n = {n_tok:,} tokens)",
        transform=ax_c.transAxes,
        fontsize=8.4,
        va="top",
        ha="left",
        color=NAVY,
    )
    ax_c.legend(loc="lower right", frameon=False)
    add_panel_label(ax_c, "C", x=-0.10, y=1.04)

    # ---- Panel D (when /tmp/l2/readouts/S1_00.npz exists): readouts over time ----
    if has_readouts:
        ro = np.load(ro_path)
        ax_d = fig.add_subplot(gs[2, :])
        series_spec = [
            ("x", "Truth (x)", NAVY),
            ("oracle", "Oracle (ridge)", TEAL),
            ("psi_real", "ψ (CAP)", PUR),
            ("psi_real_nc", "ψ (CAP, nc)", RUST),
        ]
        avail = [(k, lab, col) for k, lab, col in series_spec if k in ro.files]
        step = 4.8
        yticks, ylabs = [], []
        x_ref = ro["x"].astype(np.float64) if "x" in ro.files else x
        for i, (k, lab, col) in enumerate(avail):
            off = (len(avail) - 1 - i) * step
            v = _zscore_finite(ro[k])
            ok = np.isfinite(v) & np.isfinite(x_ref)
            r_val = float(np.corrcoef(x_ref[ok], v[ok])[0, 1]) if ok.sum() > 2 else np.nan
            ax_d.plot(t_hr, np.clip(v, -2.5, 2.5) + off, color=col, lw=0.58)
            ax_d.axhline(off, color=GREY, lw=0.4, alpha=0.45, zorder=0)
            if k == "x":
                tag = lab
            else:
                r_str = "0.00" if abs(r_val) < 0.005 else f"{r_val:+.2f}"
                tag = f"{lab}\n(r = {r_str})"
            yticks.append(off)
            ylabs.append(tag)
        ax_d.set_xlim(0, t_hr[-1])
        ax_d.set_ylim(-2.8, (len(avail) - 1) * step + 2.8)
        ax_d.set_yticks(yticks, ylabs)
        ax_d.set_xlabel("Time (hours)")
        ax_d.set_ylabel("Standardized readout")
        ax_d.grid(axis="x", alpha=0.18)
        ax_d.grid(axis="y", visible=False)
        add_panel_label(ax_d, "D", x=-0.045, y=1.04)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_l2_1_chain.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path} (panels={'A-D' if has_readouts else 'A-C'})")
    return True


# =====================================================================
# Figure L2-2: Readout fidelity to x by group and between-record share
# =====================================================================
def make_fig_l2_2():
    fid_path = RES_DIR / "fidelity.csv"
    sum_path = RES_DIR / "readout_summary.csv"
    if not fid_path.exists():
        print(f"[skip L2-2] missing {fid_path}")
        return False

    plt.rcParams.update(BASE_RC)
    fid = pd.read_csv(fid_path)
    if "split" in fid.columns:
        fid_eval = fid[fid["split"] == "eval"].copy()
        if fid_eval.empty:
            fid_eval = fid.copy()
    else:
        fid_eval = fid.copy()

    ro_order_l2 = [
        "oracle",
        "oracle_bas",
        "oracle_emg",
        "psi_syn_rc",
        "psi_syn",
        "psi_real_nc",
        "psi_real",
        "pc1_syn",
        "pc1_syn_rc",
        "pc1_real",
        "pc1_real_nc",
    ]
    readouts = [r for r in ro_order_l2 if r in fid_eval["readout"].unique()]
    groups_pref = ["S1", "N0", "S2", "S3", "S1fast", "IID", "ONEBAS", "ONEEMG", "NOSHARED"]
    groups = [g for g in groups_pref if g in fid_eval["group"].unique()]

    has_sum = sum_path.exists()
    fig, axes = plt.subplots(
        1, 2, figsize=(11.8, 5.2), width_ratios=[1.48, 1.0], layout="constrained"
    )

    # Panel A: median |r| matrix (readout x group)
    mat = np.full((len(readouts), len(groups)), np.nan)
    val_col = "abs_r" if "abs_r" in fid_eval.columns else "r"
    for i, ro in enumerate(readouts):
        for j, g in enumerate(groups):
            sub = fid_eval[(fid_eval["readout"] == ro) & (fid_eval["group"] == g)][val_col].dropna()
            if len(sub):
                mat[i, j] = float(np.median(np.abs(sub)))

    ax = axes[0]
    im = ax.imshow(mat, aspect="auto", vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ax.set_xticks(range(len(groups)), groups, rotation=32, ha="right")
    ax.set_yticks(range(len(readouts)), [READOUT_LABELS.get(r, r) for r in readouts])
    ax.grid(False)
    # Visual separators between dynamical groups, IID null, and modality ablations
    for split_g in ("IID", "ONEBAS"):
        if split_g in groups:
            idx_s = groups.index(split_g)
            ax.axvline(idx_s - 0.5, color="white", lw=2.0)
    for i in range(len(readouts)):
        for j in range(len(groups)):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if v > 0.56 else "#111111"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.6, color=txt_col)
    cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label("Median per-record |r| with x")
    add_panel_label(ax, "A", x=-0.16, y=1.04)

    # Panel B: between-record variance share + pooled |r| + median per-record |r|
    ax2 = axes[1]
    y_pos = np.arange(len(readouts))
    if has_sum:
        sm = pd.read_csv(sum_path).set_index("readout")
        med_r = [float(sm.loc[r, "median_abs_r_eval"]) if r in sm.index else np.nan for r in readouts]
        pool_r = [abs(float(sm.loc[r, "pooled_r_eval"])) if r in sm.index else np.nan for r in readouts]
        btw = [float(sm.loc[r, "between_share_eval"]) if r in sm.index else np.nan for r in readouts]
        ax2.barh(y_pos - 0.19, btw, height=0.35, color=RUST, alpha=0.85, label="Between-record variance share")
        ax2.barh(y_pos + 0.19, pool_r, height=0.35, color=TEAL, alpha=0.85, label="Pooled |r| with x")
        ax2.plot(med_r, y_pos, "o", color=NAVY, ms=5.0, mec="white", mew=0.6, zorder=5, label="Median per-record |r|")
        ax2.set_xlim(0, 1.06)
        ax2.set_xlabel("Proportion / correlation (eval split)")
        ax2.legend(
            loc="lower right",
            bbox_to_anchor=(0.99, 0.02),
            frameon=True,
            framealpha=0.94,
            edgecolor="#dddddd",
            fontsize=7.8,
        )
    else:
        med_r = [
            float(np.median(np.abs(fid_eval[fid_eval["readout"] == r][val_col].dropna())))
            for r in readouts
        ]
        ax2.barh(y_pos, med_r, height=0.6, color=TEAL, alpha=0.85)
        ax2.set_xlim(0, 1.06)
        ax2.set_xlabel("Median |r| with x (eval)")

    ax2.set_yticks(y_pos, [READOUT_LABELS.get(r, r) for r in readouts])
    ax2.invert_yaxis()
    add_panel_label(ax2, "B", x=-0.20, y=1.04)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_l2_2_fidelity.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path}")
    return True


# =====================================================================
# Figure L2-3: Recovered vs true dynamical quantities per readout
# =====================================================================
def make_fig_l2_3():
    km_path = RES_DIR / "km_records.csv"
    cl_path = RES_DIR / "classification.csv"
    if not km_path.exists() or not cl_path.exists():
        print(f"[skip L2-3] waiting for {km_path} and {cl_path}")
        return False

    plt.rcParams.update(BASE_RC)
    km = pd.read_csv(km_path)
    cl = pd.read_csv(cl_path)

    km_lag1 = km[(km["estimator"] == "km_real") & (km["lag_tokens"] == 1)]
    cl_lag1 = cl[(cl["estimator"] == "km_real") & (cl["lag_tokens"] == 1)]
    km_msm30 = km[(km["estimator"] == "msm") & (km["lag_tokens"] == 30)]

    readouts = ["truth_raw", "truth", "oracle", "psi_syn_rc", "psi_real_nc", "pc1_real"]
    readouts = [r for r in readouts if r in km_lag1["readout"].unique()]
    x_pos = np.arange(len(readouts))
    x_labs = [READOUT_LABELS.get(r, r) for r in readouts]
    grp_specs = [("S1", TEAL, "S1"), ("N0", GREY, "N0"), ("S2", NAVY, "S2"), ("S3", RUST, "S3")]
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(12.2, 8.2), layout="constrained")
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.05])

    # ---- Panel A: S1 barrier/D against exact (2.0) ----
    ax_a = fig.add_subplot(gs[0, 0:2])
    s1 = km_lag1[km_lag1["group"] == "S1"]
    for i, ro in enumerate(readouts):
        vals = s1[s1["readout"] == ro]["barrier_over_D"].dropna().to_numpy()
        if len(vals):
            jit = rng.uniform(-0.16, 0.16, len(vals))
            col = READOUT_COLORS.get(ro, TEAL)
            ax_a.scatter(np.full(len(vals), i) + jit, vals, s=18, alpha=0.55, color=col, edgecolors="none")
            ax_a.plot(i, np.median(vals), "o", color=NAVY, ms=5.8, mec="white", mew=0.7, zorder=5)
    ax_a.axhline(2.0, color=NAVY, lw=1.1, ls=":", label="Exact (2.0)")
    ax_a.set_xticks(x_pos, x_labs, rotation=32, ha="right")
    ax_a.set_ylabel("S1 barrier/D (lag 1)")
    ax_a.set_ylim(-0.15, 3.8)
    ax_a.legend(loc="upper right", frameon=False)
    add_panel_label(ax_a, "A", x=-0.16, y=1.04)

    # ---- Panel B: Fraction of records called bistable (S1, N0, S2, S3) ----
    ax_b = fig.add_subplot(gs[0, 2:4])
    w_bar = 0.19
    for k, (grp, col, lab) in enumerate(grp_specs):
        sub = cl_lag1[cl_lag1["group"] == grp].set_index("readout")
        vals = [float(sub.loc[r, "frac_bistable"]) if r in sub.index else np.nan for r in readouts]
        ax_b.bar(x_pos + (k - 1.5) * w_bar, vals, width=w_bar, color=col, alpha=0.88, label=lab)
    ax_b.set_ylim(0, 1.12)
    ax_b.set_xticks(x_pos, x_labs, rotation=32, ha="right")
    ax_b.set_ylabel("Fraction called bistable")
    ax_b.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.8)
    add_panel_label(ax_b, "B", x=-0.16, y=1.04)

    # ---- Panel C: Fraction of records with d2 > 0 (S1, N0, S2, S3) ----
    ax_c = fig.add_subplot(gs[0, 4:6])
    for k, (grp, col, lab) in enumerate(grp_specs):
        sub = cl_lag1[cl_lag1["group"] == grp].set_index("readout")
        vals = [float(sub.loc[r, "frac_d2_pos"]) if r in sub.index else np.nan for r in readouts]
        ax_c.bar(x_pos + (k - 1.5) * w_bar, vals, width=w_bar, color=col, alpha=0.88, label=lab)
    ax_c.set_ylim(0, 1.12)
    ax_c.set_xticks(x_pos, x_labs, rotation=32, ha="right")
    ax_c.set_ylabel("Fraction with $d_2 > 0$")
    ax_c.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.8)
    add_panel_label(ax_c, "C", x=-0.16, y=1.04)

    # ---- Panel D: MSM t2 (lag 30) as ratio to exact (S1, N0, S2, S3) ----
    ax_d = fig.add_subplot(gs[1, 0:3])
    offsets = [-0.24, -0.08, 0.08, 0.24]
    for off, (grp, col, lab) in zip(offsets, grp_specs):
        sub_g = km_msm30[km_msm30["group"] == grp]
        meds, err_lo, err_hi = [], [], []
        for ro in readouts:
            v = sub_g[sub_g["readout"] == ro]["t2_ratio_exact"].replace([np.inf, -np.inf], np.nan).dropna()
            v = v[v > 0]
            if len(v):
                m, q1, q3 = float(np.median(v)), float(np.quantile(v, 0.25)), float(np.quantile(v, 0.75))
                meds.append(m); err_lo.append(max(0.0, m - q1)); err_hi.append(max(0.0, q3 - m))
            else:
                meds.append(np.nan); err_lo.append(0.0); err_hi.append(0.0)
        ax_d.errorbar(
            x_pos + off,
            meds,
            yerr=[err_lo, err_hi],
            fmt="o",
            ms=4.8,
            lw=1.2,
            capsize=2.5,
            color=col,
            label=lab,
        )
    ax_d.axhline(1.0, color=NAVY, lw=1.0, ls=":")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.008, 4.5)
    ax_d.set_xticks(x_pos, x_labs, rotation=28, ha="right")
    ax_d.set_ylabel("MSM $t_2$ (lag 30) / exact")
    ax_d.legend(loc="lower left", ncol=4, frameon=True, framealpha=0.92, edgecolor="none", fontsize=8.0)
    add_panel_label(ax_d, "D", x=-0.10, y=1.04)

    # ---- Panel E: S3 jump hit rate and flag rate per hour ----
    ax_e = fig.add_subplot(gs[1, 3:6])
    s3 = km_lag1[km_lag1["group"] == "S3"]
    hit_med = [float(np.nanmedian(s3[s3["readout"] == r]["hit_rate"])) for r in readouts]
    flag_med = [float(np.nanmedian(s3[s3["readout"] == r]["flag_rate_per_h"])) for r in readouts]
    true_j_rate = float(np.nanmedian(s3[s3["readout"] == "truth"]["true_jumps_per_h"]))

    ax_e.bar(x_pos - 0.18, hit_med, width=0.35, color=TEAL, alpha=0.88, label="Hit rate (left axis)")
    ax_e.set_ylim(0, 1.08)
    ax_e.set_xticks(x_pos, x_labs, rotation=28, ha="right")
    ax_e.set_ylabel("S3 jump hit rate (fraction)", color=TEAL)
    ax_e.tick_params(axis="y", colors=TEAL)

    ax_er = ax_e.twinx()
    ax_er.spines["top"].set_visible(False)
    ax_er.spines["right"].set_visible(True)
    ax_er.spines["right"].set_color(RUST)
    ax_er.bar(x_pos + 0.18, flag_med, width=0.35, color=RUST, alpha=0.80, label="Flags / h (right axis)")
    ax_er.axhline(true_j_rate, color=RUST, lw=1.0, ls=":", label=f"True jump rate ({true_j_rate:.2f}/h)")
    ax_er.set_yscale("log")
    ax_er.set_ylim(0.3, 1200)
    ax_er.set_ylabel("S3 |z| > 3 flags per hour", color=RUST)
    ax_er.tick_params(axis="y", colors=RUST)
    ax_er.grid(False)

    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_er.get_legend_handles_labels()
    ax_e.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.8)
    add_panel_label(ax_e, "E", x=-0.10, y=1.04)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_l2_3_recovery.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path}")
    return True


# =====================================================================
# Figure L2-4: Pipeline signatures, trend across levels, OU calibration
# =====================================================================
def make_fig_l2_4():
    km_path = RES_DIR / "km_records.csv"
    tr_path = RES_DIR / "trend.csv"
    cal_path = RES_DIR / "calibration.csv"
    if not (km_path.exists() and tr_path.exists() and cal_path.exists()):
        print(f"[skip L2-4] waiting for {km_path}, {tr_path}, {cal_path}")
        return False

    plt.rcParams.update(BASE_RC)
    km = pd.read_csv(km_path)
    tr = pd.read_csv(tr_path)
    cal = pd.read_csv(cal_path)

    k1 = km[(km["estimator"] == "km_real") & (km["lag_tokens"] == 1)]
    all_grps = ["S1", "S1lo", "S1hi", "S1fast", "N0", "N0m", "S2", "S2lo", "S2hi", "S3", "S3lo", "S3hi", "IID", "CONST"]
    all_grps = [g for g in all_grps if g in k1["group"].unique()]
    gx = np.arange(len(all_grps))

    fig = plt.figure(figsize=(12.4, 8.4), layout="constrained")
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.0, 1.05])

    # ---- Panel A: Fraction with d2 < 0 across all groups (psi_real_nc vs truth) ----
    ax_a = fig.add_subplot(gs[0, 0:3])
    d2neg_truth, d2neg_psi = [], []
    for g in all_grps:
        st = k1[(k1["group"] == g) & (k1["readout"] == "truth")]["d2"].dropna()
        sp = k1[(k1["group"] == g) & (k1["readout"] == "psi_real_nc")]["d2"].dropna()
        d2neg_truth.append(float((st < 0).mean()) if len(st) else np.nan)
        d2neg_psi.append(float((sp < 0).mean()) if len(sp) else np.nan)
    ax_a.bar(gx - 0.19, d2neg_truth, width=0.36, color=NAVY, alpha=0.85, label="Truth (z)")
    ax_a.bar(gx + 0.19, d2neg_psi, width=0.36, color=RUST, alpha=0.88, label="ψ (CAP, nc)")
    ax_a.axhline(0.94, color=TEAL, lw=1.3, ls="--", label="Real nights (94%)")
    if "IID" in all_grps:
        ax_a.axvline(all_grps.index("IID") - 0.5, color=GREY, lw=0.9, ls=":")
    ax_a.set_ylim(0, 1.25)
    ax_a.set_xticks(gx, all_grps, rotation=40, ha="right", fontsize=8.0)
    ax_a.set_ylabel("Fraction with $d_2 < 0$")
    ax_a.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.93, edgecolor="none", fontsize=7.6)
    add_panel_label(ax_a, "A", x=-0.10, y=1.04)

    # ---- Panel B: Relaxation-time ratio lag 6 : lag 1 across all groups ----
    ax_b = fig.add_subplot(gs[0, 3:6])
    rr_truth, rr_psi = [], []
    for g in all_grps:
        st = k1[(k1["group"] == g) & (k1["readout"] == "truth")]["relax_ratio_6_1"].dropna()
        sp = k1[(k1["group"] == g) & (k1["readout"] == "psi_real_nc")]["relax_ratio_6_1"].dropna()
        rr_truth.append(float(np.median(st)) if len(st) else np.nan)
        rr_psi.append(float(np.median(sp)) if len(sp) else np.nan)
    ax_b.plot(gx, rr_truth, "s-", color=NAVY, ms=5.0, lw=1.3, label="Truth (z)")
    ax_b.plot(gx, rr_psi, "o-", color=RUST, ms=5.2, lw=1.5, label="ψ (CAP, nc)")
    ax_b.axhline(1.76, color=TEAL, lw=1.3, ls="--", label="Real nights (1.8)")
    ax_b.axhline(1.0, color=GREY, lw=0.8, ls=":")
    if "IID" in all_grps:
        ax_b.axvline(all_grps.index("IID") - 0.5, color=GREY, lw=0.9, ls=":")
    ax_b.set_ylim(0, 6.6)
    ax_b.set_xticks(gx, all_grps, rotation=40, ha="right", fontsize=8.0)
    ax_b.set_ylabel("Relaxation-time ratio (lag 6 / lag 1)")
    ax_b.legend(loc="upper left", frameon=True, framealpha=0.93, edgecolor="none", fontsize=7.8)
    add_panel_label(ax_b, "B", x=-0.10, y=1.04)

    # ---- Panel C: S1 barrier/D trend across D levels ----
    ax_c = fig.add_subplot(gs[1, 0:2])
    tr_s1 = tr[(tr["family"] == "S1") & (tr["quantity"] == "barrier_over_D") & (tr["estimator"] == "level1") & (tr["lag_tokens"] == 1)].set_index("readout")
    x_lev = np.array([0, 1, 2])
    ax_c.plot(x_lev, [3.0, 2.0, 1.0], "k:", lw=1.6, label="Exact")
    trend_ros = [
        ("truth_raw", "Truth (raw)", "#0f202f", "o-"),
        ("truth", "Truth (z)", ORG, "s--"),
        ("oracle", "Oracle", TEAL, "^-"),
        ("psi_real_nc", "ψ (CAP, nc)", RUST, "D-"),
    ]
    for ro, lab, col, fmt in trend_ros:
        if ro in tr_s1.index:
            r = tr_s1.loc[ro]
            ax_c.plot(x_lev, [r["med_lo"], r["med_mid"], r["med_hi"]], fmt, color=col, ms=5.2, lw=1.5, label=lab)
    ax_c.set_xticks(x_lev, ["S1lo\n(D=0.083)", "S1\n(D=0.125)", "S1hi\n(D=0.25)"])
    ax_c.set_ylabel("S1 barrier/D (level1, lag 1)")
    ax_c.set_ylim(-0.15, 3.25)
    ax_c.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.6)
    add_panel_label(ax_c, "C", x=-0.16, y=1.04)

    # ---- Panel D: S2 d2 trend across d2 levels ----
    ax_d = fig.add_subplot(gs[1, 2:4])
    tr_s2 = tr[(tr["family"] == "S2") & (tr["quantity"] == "d2") & (tr["estimator"] == "level1") & (tr["lag_tokens"] == 1)].set_index("readout")
    ax_d.plot(x_lev, [0.0, 0.1, 0.2], "k:", lw=1.6, label="Exact")
    for ro, lab, col, fmt in trend_ros:
        if ro in tr_s2.index:
            r = tr_s2.loc[ro]
            ax_d.plot(x_lev, [r["med_lo"], r["med_mid"], r["med_hi"]], fmt, color=col, ms=5.2, lw=1.5, label=lab)
    ax_d.axhline(0.0, color=GREY, lw=0.7, ls="-", alpha=0.5)
    ax_d.set_xticks(x_lev, ["S2lo\n($d_2$=0)", "S2\n($d_2$=0.1)", "S2hi\n($d_2$=0.2)"])
    ax_d.set_ylabel("S2 fitted $d_2$ (level1, lag 1)")
    ax_d.set_ylim(-1.55, 0.32)
    ax_d.legend(loc="center right", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.6)
    add_panel_label(ax_d, "D", x=-0.16, y=1.04)

    # ---- Panel E: OU-reference calibration of S1 d0 ----
    ax_e = fig.add_subplot(gs[1, 4:6])
    cal_d0 = cal[(cal["family"] == "S1") & (cal["group"] == "S1") & (cal["quantity"] == "d0")].set_index("readout")
    cal_ros = [r for r in ["truth_raw", "truth", "oracle", "psi_syn_rc", "psi_real_nc", "pc1_real"] if r in cal_d0.index]
    xp = np.arange(len(cal_ros))
    raw_v = [float(cal_d0.loc[r, "raw"]) for r in cal_ros]
    ou_v = [float(cal_d0.loc[r, "cal_ou"]) for r in cal_ros]
    ax_e.bar(xp - 0.18, raw_v, width=0.35, color=GREY, alpha=0.88, label="Raw (latent-scaled)")
    ax_e.bar(xp + 0.18, ou_v, width=0.35, color=TEAL, alpha=0.88, label="OU-reference calibrated")
    ax_e.axhline(0.125, color=NAVY, lw=1.1, ls=":", label="Exact $d_0$ (0.125)")
    ax_e.set_yscale("log")
    ax_e.set_ylim(0.05, 45)
    ax_e.set_xticks(xp, [READOUT_LABELS.get(r, r) for r in cal_ros], rotation=32, ha="right")
    ax_e.set_ylabel("S1 fitted $d_0$ (model units)")
    ax_e.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="none", fontsize=7.6)
    add_panel_label(ax_e, "E", x=-0.16, y=1.04)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig_l2_4_nulls_calib.png"
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"wrote {out_path}")
    return True


if __name__ == "__main__":
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"l2_1", "l2_2", "l2_3", "l2_4"}
    if "l2_1" in targets:
        make_fig_l2_1()
    if "l2_2" in targets:
        make_fig_l2_2()
    if "l2_3" in targets:
        make_fig_l2_3()
    if "l2_4" in targets:
        make_fig_l2_4()
