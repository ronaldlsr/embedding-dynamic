"""Figure 9: structure of the 1-D bottleneck MLP autoencoder used in encoder_check.py."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
HERE = Path(__file__).resolve().parent
fig, ax = plt.subplots(figsize=(10.5, 3.9)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.0); ax.axis("off")
xs = [1.0, 3.0, 5.25, 7.5, 9.5]; ys_full = [3.1, 2.6, 2.1, 1.6, 1.1]
names = ["Input\n64 channels\n(128 with nuisance)", "Hidden\n64 units, tanh", "Bottleneck\n1 unit (linear)", "Hidden\n64 units, tanh", "Output\nsame size as input"]
cols = ["#8aa0b4", "#d9993b", "#c0392b", "#d9993b", "#8aa0b4"]
for i, (x, nm, c) in enumerate(zip(xs, names, cols)):
    pts = [2.1] if i == 2 else ys_full
    for y in pts: ax.add_patch(plt.Circle((x, y), .13 if i != 2 else .2, color=c, zorder=3))
    if i != 2: ax.text(x, 0.62, "⋮", ha="center", va="center", fontsize=14, color="#555")
    ax.text(x, 0.12, nm, ha="center", va="bottom", fontsize=8.8, linespacing=1.15) if False else ax.text(x, 3.62, nm, ha="center", va="bottom", fontsize=8.8, linespacing=1.15)
    if i > 0:
        for y0 in ([2.1] if i-1 == 2 else ys_full):
            for y1 in pts: ax.plot([xs[i-1], x], [y0, y1], color="#aaa", lw=.5, zorder=1)
ax.annotate("", xy=(5.0, .35), xytext=(0.8, .35), arrowprops=dict(arrowstyle="-", color="#1b344a", lw=1.6))
ax.text(2.9, .1, "Encoder: the observed coordinate y(t) is the bottleneck value", ha="center", fontsize=8.8, color="#1b344a")
ax.annotate("", xy=(9.7, .35), xytext=(5.5, .35), arrowprops=dict(arrowstyle="-", color="#6a4c9c", lw=1.6))
ax.text(7.6, .1, "Decoder: rebuilds the input from y(t)", ha="center", fontsize=8.8, color="#6a4c9c")
fig.suptitle("Figure 9 | Autoencoder used as the trained encoder", fontsize=11.5, y=.99)
fig.savefig(HERE/"fig9_encoder_structure.png", dpi=170, bbox_inches="tight")
