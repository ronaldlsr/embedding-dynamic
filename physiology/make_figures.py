"""Figures of the development stage. Reads cached tables and result files only.

    python make_figures.py

fig1_branch_a_dev.png    learned readout by stage on the six development nights (no slow-wave quantity)
fig2_branch_b_dev.png    slow-wave events and participation on the same nights (no learned quantity)
fig3_gate1_reliability.png   reliability of the candidate targets against the threshold fixed beforehand
fig4_rehearsal_edfx.png  the model ladder and its nulls on Sleep-EDFx telemetry (a test of the machinery)

fig5_rehearsal_dev.png   the development rehearsal (made only after the detector lock)

Figures 1 to 4 show no learned quantity and ANPHY slow-wave quantity together.
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import analysis  # noqa: E402
import common  # noqa: E402
from src.data.anphy import read_positions  # noqa: E402
from src.learned.epochs import epoch_means  # noqa: E402
from src.physiology.weights import fit_sphere  # noqa: E402

INK = "#1f2933"
MUTED = "#7b8794"
GRID = "#d9dee4"
BLUE = "#2f6fb0"
ORANGE = "#d1782a"
RED = "#b83232"
PEOPLE = ["#2f6fb0", "#d1782a", "#3d9a6c", "#8a5fb5", "#b83232", "#6b7785"]
STAGES = ["W", "N1", "N2", "N3", "R"]
HYPNO_ROW = {0: 4, 4: 3, 1: 2, 2: 1, 3: 0}          # W on top, N3 at the bottom
EXAMPLE = "EPCTL21"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 150,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    os.makedirs(common.FIGURES, exist_ok=True)
    path = os.path.join(common.FIGURES, name)
    fig.savefig(path)
    plt.close(fig)
    print(path)


def hypnogram(ax, hours, stage):
    row = np.array([HYPNO_ROW.get(int(s), np.nan) if s >= 0 else np.nan for s in stage])
    ax.step(hours, row, where="post", color=INK, lw=0.8)
    ax.set_yticks(range(5), ["N3", "N2", "N1", "R", "W"])
    ax.set_ylim(-0.4, 4.4)


def tokens(p, variant):
    return np.load(os.path.join(common.CACHE, "anphy", variant, "tokens", f"{p}.npz"))


def figure_branch_a(people):
    fig = plt.figure(figsize=(10, 6.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.1, 1], hspace=0.32)
    top = outer[0].subgridspec(1, 2, wspace=0.08)
    bottom = outer[1].subgridspec(2, 1, height_ratios=[0.7, 1.3], hspace=0.12)
    titles = {"p_raw": "Primary front end: P9/P10, no notch",
              "tp_notch": "Robustness front end: TP9/TP10, 60 Hz notch"}
    first = None
    for k, variant in enumerate(("p_raw", "tp_notch")):
        ax = fig.add_subplot(top[0, k], sharey=first)
        first = first or ax
        for i, p in enumerate(people):
            t = tokens(p, variant)
            ok = t["valid"].astype(bool)
            med = [np.median(t["psi"][ok & (t["stage"] == s)]) if (ok & (t["stage"] == s)).sum() >= 12 else np.nan
                   for s in range(5)]
            ax.plot(range(5), med, "-o", color=PEOPLE[i], lw=1.3, ms=4, label=p)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(range(5), STAGES)
        ax.set_title(titles[variant])
        if k == 0:
            ax.set_ylabel("ψ, median of 5 s tokens\n(night-centred CAP ruler)")
            ax.legend(ncol=2, fontsize=7.5, loc="upper right", handlelength=1.4, columnspacing=1.0)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    t = tokens(EXAMPLE, "p_raw")
    n_ep = len(t["psi"]) // 6
    hours = np.arange(n_ep) * common.EPOCH_S / 3600.0
    stage = t["stage"][: n_ep * 6].reshape(n_ep, 6)[:, 0]
    ax = fig.add_subplot(bottom[0])
    hypnogram(ax, hours, stage)
    ax.set_title(f"One night ({EXAMPLE}): scored stage, and ψ per 30 s epoch")
    plt.setp(ax.get_xticklabels(), visible=False)
    ax2 = fig.add_subplot(bottom[1], sharex=ax)
    for variant, colour, label in (("tp_notch", ORANGE, "robustness"), ("p_raw", BLUE, "primary")):
        t = tokens(EXAMPLE, variant)
        psi = np.where(t["valid"].astype(bool), t["psi"], np.nan)
        e, _, _, ok = epoch_means(psi, float(t["t"][0]), n_ep)
        ax2.plot(hours, np.where(ok, e, np.nan), color=colour, lw=0.8, label=label)
    ax2.axhline(0, color=MUTED, lw=0.6)
    ax2.set_xlabel("Hours from the start of the recording")
    ax2.set_ylabel("ψ")
    ax2.set_xlim(0, hours[-1])
    ax2.legend(ncol=2, loc="upper right", fontsize=8)
    fig.suptitle("Branch A, six development nights: the frozen readout separates stages under both front ends",
                 x=0.06, y=0.96, ha="left", fontsize=11, fontweight="bold")
    save(fig, "fig1_branch_a_dev.png")


def head_xy(names):
    pos_names, xyz = read_positions(os.path.join(common.ANPHY, "Co-registered average positions.pos"))
    centre, _ = fit_sphere(xyz)
    index = {n: i for i, n in enumerate(pos_names)}
    u = xyz[[index[n] for n in names]] - centre
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    theta = np.arccos(np.clip(u[:, 2], -1, 1)) / (np.pi / 2)
    planar = np.hypot(u[:, 0], u[:, 1])
    return -theta * u[:, 1] / planar, theta * u[:, 0] / planar


def figure_branch_b(people):
    fig = plt.figure(figsize=(10.5, 8))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.28)
    grid = outer[0].subgridspec(1, 3, wspace=0.34)
    lower = outer[1].subgridspec(3, 1, height_ratios=[0.7, 1, 1], hspace=0.14)
    prob, per_min, q_events = [], [], []
    names = None
    for p in people:
        ev = np.load(os.path.join(common.branch_b_dir(p), "events.npz"), allow_pickle=True)
        names = [str(n) for n in ev["names"]]
        seen = ev["valid"][ev["epoch"]].astype(bool)
        with np.errstate(invalid="ignore"):
            prob.append((ev["member"].astype(bool) & seen).sum(0) / seen.sum(0))
        tab = analysis.read_epochs(p)
        counted = tab["n_events"] >= 0
        per_min.append([2 * tab["n_events"][counted & (tab["stage"] == s)].mean() for s in (2, 3)])
        q_events.append(ev["q"])
    prob = np.nanmean(prob, axis=0)

    ax = fig.add_subplot(grid[0, 0])
    x, y = head_xy(names)
    ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color=MUTED, lw=0.8))
    ax.plot([-0.08, 0, 0.08], [0.995, 1.09, 0.995], color=MUTED, lw=0.8)
    sc = ax.scatter(x, y, c=prob, s=46, cmap="Blues", vmin=0, edgecolors=MUTED, linewidths=0.4)
    for label in ("Fz", "Cz", "Pz", "Oz"):
        if label in names:
            i = names.index(label)
            ax.annotate(label, (x[i], y[i]), xytext=(5, 4), textcoords="offset points", ha="left", fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    ax.set_title("Where slow waves are detected")
    bar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, shrink=0.8)
    bar.set_label("Share of events that include the electrode", fontsize=8)
    bar.outline.set_visible(False)

    ax = fig.add_subplot(grid[0, 1])
    top = max(v[1] for v in per_min)
    label_y = {}
    for i in sorted(range(len(people)), key=lambda i: per_min[i][1]):
        label_y[i] = max(per_min[i][1], max(label_y.values(), default=-np.inf) + 0.05 * top)
    for i, (p, v) in enumerate(zip(people, per_min)):
        ax.plot([0, 1], v, "-o", color=PEOPLE[i], lw=1.3, ms=4)
        ax.annotate(p, (1, label_y[i]), xytext=(7, 0), textcoords="offset points", va="center", fontsize=7,
                    color=PEOPLE[i])
    ax.set_xticks([0, 1], ["N2", "N3"])
    ax.set_xlim(-0.3, 1.75)
    ax.set_ylim(0, None)
    ax.set_ylabel("Events per minute")
    ax.set_title("More events in N3 than in N2")

    ax = fig.add_subplot(grid[0, 2])
    edges = np.logspace(np.log10(0.004), 0, 32)
    for i, q in enumerate(q_events):
        h, _ = np.histogram(np.clip(q, edges[0], 1), edges)
        ax.step(edges[:-1], h / h.sum(), where="post", color=PEOPLE[i], lw=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Participation of one event, Q_e\n(weighted share of electrodes)")
    ax.set_ylabel("Share of events")
    ax.set_title("One wave to the next: a wide spread")

    tab = analysis.read_epochs(EXAMPLE)
    hours = tab["t"] / 3600.0
    ok = tab["n_events"] >= 0
    axes = [fig.add_subplot(lower[0])]
    hypnogram(axes[0], hours, tab["stage"])
    axes[0].set_title(f"One night ({EXAMPLE}), 30 s epochs")
    series = ((np.where(ok, tab["n_events"], np.nan), "Events\nper epoch", BLUE),
              (tab["q_w"], "Q_w, mean\nparticipation", ORANGE))
    for k, (v, label, colour) in enumerate(series):
        a = fig.add_subplot(lower[1 + k], sharex=axes[0])
        a.plot(hours, v, ".", color=colour, ms=2.5)
        a.set_ylabel(label)
        a.set_ylim(0, None)
        axes.append(a)
    for a in axes[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    axes[-1].set_xlabel("Hours from the start of the recording")
    axes[-1].set_xlim(0, hours[-1])
    fig.suptitle("Branch B, six development nights: the detector behaves as the literature describes",
                 x=0.06, y=0.95, ha="left", fontsize=11, fontweight="bold")
    save(fig, "fig2_branch_b_dev.png")


TARGET_LABELS = {"q_w": "Mean participation Q_w\n(the brief's primary target)",
                 "ap_q": "Front-minus-back participation", "amplitude": "Mean event amplitude",
                 "ap_power": "Front-minus-back slow-wave power", "count": "Event count",
                 "density": "Participation density (sum of Q_e)", "log_power": "Global slow-wave power"}
SHORT = {"q_w": "Q_w", "ap_q": "front−back\nparticipation", "amplitude": "amplitude",
         "ap_power": "front−back power", "count": "event count", "density": "participation density",
         "log_power": "global power"}


def figure_gate1():
    sec = {r["target"]: r for r in read_csv(os.path.join(common.GATE1, "secondary_targets.csv"))}
    dev = read_csv(os.path.join(common.GATE1, "target_development.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.42})

    ax = axes[0]
    order = ["q_w", "ap_q", "amplitude", "ap_power", "count", "density", "log_power"]
    for i, t in enumerate(order):
        r = sec[t]
        for dy, key, colour in ((0.16, "reliability_within_stage", MUTED), (-0.16, "reliability_330s", BLUE)):
            lo, hi, med = (float(r[f"{key}_{s}"]) for s in ("min", "max", "median"))
            ax.plot([lo, hi], [i + dy, i + dy], color=colour, lw=1.6, solid_capstyle="round")
            ax.plot(med, i + dy, "o", color=colour, ms=6)
    ax.axvline(0.6, color=RED, lw=1.0, ls="--")
    ax.text(0.61, len(order) - 0.45, "threshold 0.6", color=RED, fontsize=8, va="center")
    ax.plot([], [], "-o", color=MUTED, label="one 30 s epoch")
    ax.plot([], [], "-o", color=BLUE, label="325 s around the epoch")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_yticks(range(len(order)), [TARGET_LABELS[t] for t in order])
    ax.set_ylim(-0.6, len(order) - 0.1)
    ax.set_xlim(-0.7, 1.0)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("Odd/even reliability within stage\n(median and range of six participants)")
    ax.set_title("Which targets can be measured reliably")

    ax = axes[1]
    styles = {"default": (INK, "-", "as specified"), "thresholds x 0.8": (BLUE, "-", "thresholds × 0.8"),
              "thresholds x 0.5": (BLUE, "--", "thresholds × 0.5"), "thresholds x 1.2": (BLUE, ":", "thresholds × 1.2"),
              "per-electrode relative thresholds": (ORANGE, "-", "relative thresholds"),
              "events of at least 3 electrodes": (ORANGE, ":", "≥ 3 electrodes per event"),
              "at least 5 events": (ORANGE, "--", "≥ 5 events per epoch")}
    for name in sorted({r["variant"] for r in dev}):
        rows = sorted((r for r in dev if r["variant"] == name), key=lambda r: float(r["window_s"]))
        xs = [float(r["window_s"]) for r in rows]
        ys = [float(r["reliability_median"]) for r in rows]
        if name in styles:
            colour, ls, label = styles[name]
            ax.plot(xs, ys, marker="o", ms=3.5, color=colour, ls=ls, lw=1.4, label=label, zorder=3)
        else:
            ax.plot(xs, ys, color=GRID, lw=1.0, zorder=1)
    ax.axhline(0.6, color=RED, lw=1.0, ls="--")
    ax.set_xticks([30, 90, 150, 330])
    ax.set_ylim(-0.1, 1.0)
    ax.set_xlabel("Window over which events are pooled (s)")
    ax.set_ylabel("Reliability of Q_w, median of six")
    ax.set_title("No prespecified variant rescues Q_w")
    ax.legend(fontsize=7, loc="upper left", ncol=2, handlelength=2.2, columnspacing=0.8)

    ax = axes[2]
    for t in order:
        r = sec[t]
        x, y = float(r["reliability_330s_median"]), float(r["left_after_M1_330s_median"])
        passes = x >= 0.6 and float(r["left_after_M1_330s_min"]) >= 0.04
        ax.plot(x, y, "o", color=BLUE if passes else MUTED, ms=7)
        right = x < 0.5
        dy = {"log_power": 9, "density": -9}.get(t, 0)
        ax.annotate(SHORT[t], (x, y), xytext=(7 if right else -7, dy), textcoords="offset points",
                    ha="left" if right else "right", va="center", fontsize=7.5)
    ax.axvline(0.6, color=RED, lw=1.0, ls="--")
    ax.axhline(0.04, color=RED, lw=1.0, ls="--")
    ax.set_xlim(-0.05, 1.0)
    ax.set_ylim(-0.02, 0.7)
    ax.set_xlabel("Reliability over 325 s")
    ax.set_ylabel("Reproducible share that conventional\nfeatures (M1) do not explain")
    ax.set_title("What is left for a learned readout")
    ax.text(0.03, 0.03, "blue: passes both thresholds\nin every participant", transform=ax.transAxes, fontsize=7.5,
            color=BLUE, va="bottom")
    fig.suptitle("Gate 1, six development nights: the participation target fails the reliability threshold "
                 "fixed beforehand (no learned quantity involved)", x=0.02, y=1.0, ha="left", fontsize=11,
                 fontweight="bold")
    save(fig, "fig3_gate1_reliability.png")


def figure_rehearsal():
    people = read_csv(os.path.join(common.GATE1, "rehearsal_edfx_participants.csv"))
    nulls = read_csv(os.path.join(common.GATE1, "rehearsal_edfx_nulls.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.3, 1, 1], "wspace": 0.35})
    comparisons = [("dr2_M0_M1", "M0 → M1\nconventional\nfeatures"), ("dr2_M0_M0psi", "M0 → M0ψ\nψ"),
                   ("dr2_M1_M2", "M1 → M2\nψ"), ("dr2_M1_M3", "M1 → M3\n16 components")]
    rng = np.random.default_rng(0)
    ax = axes[0]
    observed = {}
    for i, (key, label) in enumerate(comparisons):
        d = np.array([float(r[key]) for r in people])
        observed[key] = d.mean()
        ax.plot(i + rng.uniform(-0.16, 0.16, len(d)), d, "o", color=MUTED, ms=3, alpha=0.8)
        ax.plot([i - 0.26, i + 0.26], [d.mean(), d.mean()], color=BLUE, lw=2.2)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(len(comparisons)), [c[1] for c in comparisons], fontsize=8)
    ax.set_ylabel("Gain in held-out R² per subject")
    ax.set_title("22 held-out subjects (bar: mean)")
    for ax, model, key, title in ((axes[1], "M2", "dr2_M1_M2", "ψ added to M1"),
                                  (axes[2], "M3", "dr2_M1_M3", "16 components added to M1")):
        values = {k: np.array([float(r["mean_delta_r2"]) for r in nulls if r["null"] == k and r["model"] == model])
                  for k in ("shift", "swap")}
        both = np.concatenate(list(values.values()) + [[observed[key]]])
        edges = np.linspace(both.min() - 0.0005, both.max() + 0.0005, 45)
        for k, colour, label in (("shift", MUTED, "shifted in time"), ("swap", ORANGE, "another subject's night")):
            ax.hist(values[k], edges, color=colour, histtype="step", lw=1.4, label=label)
        ax.axvline(observed[key], color=BLUE, lw=2)
        ax.annotate("observed", (observed[key], 0.97), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="top", color=BLUE, fontsize=8)
        ax.set_xlabel("Mean gain in held-out R²")
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[1].set_ylabel("Null draws")
    axes[1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    fig.suptitle("Machinery check on Sleep-EDFx telemetry (outcome: global slow-wave power). "
                 "Telemetry was used to build the ruler: not a finding", x=0.02, y=1.02, ha="left", fontsize=11,
                 fontweight="bold")
    save(fig, "fig4_rehearsal_edfx.png")


def figure_rehearsal_dev():
    comp = read_csv(os.path.join(common.GATE1, "rehearsal_dev_comparisons.csv"))
    nulls = read_csv(os.path.join(common.GATE1, "rehearsal_dev_nulls.csv"))
    checks = read_csv(os.path.join(common.GATE1, "rehearsal_dev_checks.csv"))

    def values(table, key, analysis_, comparison):
        row = next(r for r in table if r[key] == analysis_ and r.get("comparison", comparison) == comparison)
        return np.array([float(v) for v in row["per_participant"].split(";")])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={"width_ratios": [1.2, 1, 1], "wspace": 0.36})
    rng = np.random.default_rng(1)
    dev = common.development()
    colour_of = [PEOPLE[dev.index(p)] for p in sorted(dev)]      # per-participant values are stored in sorted order
    ax = axes[0]
    shown = [("M0 -> M1", "M0 → M1\nconventional\nfeatures"), ("M1 -> M2", "M1 → M2\nψ (H1)"),
             ("M1 -> M3", "M1 → M3\n16 components\n(H2)")]
    for i, (c, _) in enumerate(shown):
        d = values(comp, "analysis", "primary", c)
        for j, v in enumerate(d):
            ax.plot(i + rng.uniform(-0.15, 0.15), v, "o", color=colour_of[j], ms=5)
        ax.plot([i - 0.26, i + 0.26], [d.mean(), d.mean()], color=INK, lw=2.2)
    ax.axhline(0, color=INK, lw=0.7)
    ax.axhline(0.02, color=RED, lw=1.0, ls="--")
    ax.text(2.45, 0.024, "smallest effect\nof interest", color=RED, fontsize=7.5, ha="right", va="bottom")
    ax.set_xticks(range(len(shown)), [s[1] for s in shown], fontsize=8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Gain in held-out R² per participant")
    ax.set_title("Front-minus-back power: no gain from ψ")

    ax = axes[1]
    obs = values(comp, "analysis", "primary", "M1 -> M2").mean()
    draws = {k: np.array([float(r["mean_delta_r2"]) for r in nulls if r["null"] == k and r["model"] == "M2"])
             for k in ("shift", "swap")}
    edges = np.linspace(min(v.min() for v in draws.values()) - 0.002, max(v.max() for v in draws.values()) + 0.002, 40)
    for k, colour, label in (("shift", MUTED, "time-shifted"), ("swap", ORANGE, "swapped night")):
        ax.hist(draws[k], edges, color=colour, histtype="step", lw=1.4, label=label)
    ax.axvline(obs, color=BLUE, lw=2)
    ax.annotate("observed", (obs, 0.97), xycoords=("data", "axes fraction"), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="top", color=BLUE, fontsize=8)
    ax.set_xlabel("Mean gain in held-out R², ψ added to M1")
    ax.set_ylabel("Null draws")
    ax.set_title("Observed sits inside both nulls")
    ax.legend(fontsize=7.5, loc="upper right", handlelength=1.2)

    ax = axes[2]
    pairs = [("global slow-wave power per epoch: M0 -> M0scores", "Global power\n(positive control)"),
             ("primary target: M0 -> M0scores", "Front-minus-back\npower (primary)")]
    for i, (c, _) in enumerate(pairs):
        d = values(checks, "check", c, None)
        for j, v in enumerate(d):
            ax.plot(i + rng.uniform(-0.12, 0.12), v, "o", color=colour_of[j], ms=5)
        ax.plot([i - 0.22, i + 0.22], [d.mean(), d.mean()], color=INK, lw=2.2)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(range(2), [p[1] for p in pairs], fontsize=8)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("Gain in held-out R²,\n16 components added to stage and time")
    ax.set_title("The join works: the control is found")
    fig.suptitle("Development rehearsal, six participants (bar: mean). A rehearsal, not the test: "
                 "the test is on the 23 evaluation participants", x=0.02, y=1.02, ha="left", fontsize=11,
                 fontweight="bold")
    save(fig, "fig5_rehearsal_dev.png")


def main():
    people = common.development()
    figure_branch_a(people)
    figure_branch_b(people)
    figure_gate1()
    if os.path.exists(os.path.join(common.GATE1, "rehearsal_edfx_nulls.csv")):
        figure_rehearsal()
    if os.path.exists(os.path.join(common.GATE1, "rehearsal_dev_checks.csv")):
        figure_rehearsal_dev()


if __name__ == "__main__":
    main()
