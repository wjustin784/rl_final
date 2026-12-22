"""Figure: people, S3-A version 3 and R on the three metrics, raw values, one panel per cell of judgement A. Games of the formal likeness run. Report only.

  python -W ignore -m s3.v3.fig_compare OUT.png

One dot is one 400-step segment of a person or one game of a partner. At most 100 dots per group are drawn (a fixed random sample); the averages and the middle 80% use all values.
R partners that finish fewer than 3 standard subtasks in a game have no value (51% of R's games).
"""
import sys, zlib
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS
from s3.v3.partners import NAMES
from s3.v3.validate import games, people

INK, GREY, LINE, DOTS = "#191919", "#666666", "#e7e7e7", 100
ROWS = (("speed", "Speed", "effective steps ÷\nsteps without waiting"), ("path", "Path", "shortest ÷\neffective steps"), ("efficiency", "Overall\nefficiency", "shortest ÷\nall steps"))
GROUPS = (("Humans", "#666666"), ("S3-A", "#00b894"), ("R", "#6a4ce2"))


def main(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    d = pd.read_csv("results/s3a_v3_likeness_v1.csv"); T = {"Humans": people()[0], "S3-A": games(d[d.partner.isin(NAMES)]), "R": games(d[d.partner.str.startswith("bias")])}
    rng = np.random.default_rng(zlib.crc32(b"S3A-v3-fig-v1"))
    fig, axes = plt.subplots(3, 3, figsize=(13.33, 7.6), sharex=True, sharey=True); fig.subplots_adjust(left=.235, right=.985, top=.855, bottom=.075, wspace=.08, hspace=.14)
    for row, (c, name, how) in zip(axes, ROWS):
        for ax, l in zip(row, LAYOUTS):
            for y, (g, col) in enumerate(GROUPS):
                v = T[g][T[g].layout == l][c].dropna().to_numpy(); s = v if len(v) <= DOTS else rng.choice(v, DOTS, replace=False)
                ax.scatter(s, y + rng.uniform(-.25, .25, len(s)), s=20, c=col, alpha=.5, linewidths=0, zorder=3)
                lo, hi = np.percentile(v, [10, 90]); ax.plot([lo, hi], [y, y], color=INK, lw=2, solid_capstyle="round", zorder=5)
                ax.scatter([v.mean()], [y], s=105, c=col, edgecolors=INK, linewidths=2, zorder=6)
            ax.set_xlim(0, 1.04); ax.set_ylim(2.5, -.5); ax.set_xticks(np.arange(0, 1.01, .2), ["0", "0.2", "0.4", "0.6", "0.8", "1"]); ax.set_yticks(range(3), [g for g, _ in GROUPS]); ax.grid(axis="x", color=LINE, lw=.8); ax.set_axisbelow(True)
            ax.tick_params(length=0, labelsize=13, labelcolor=GREY); ax.tick_params(axis="y", labelsize=14.5, labelcolor=INK)
            for k, sp in ax.spines.items(): sp.set_visible(k == "bottom"); sp.set_color("#c2c2c2")
            if c == "speed": ax.set_title(l, fontsize=18, fontweight="bold", pad=8)
        b = row[0].get_position(); lines = name.count("\n") + 1
        fig.text(.015, b.y1 - .012, name, fontsize=20, fontweight="bold", va="top", linespacing=1.1); fig.text(.015, b.y1 - .02 - .043 * lines, how, fontsize=13, color=GREY, va="top", linespacing=1.3)
    dot = plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=GREY, mec="none", alpha=.6); mean = plt.Line2D([], [], ls="", marker="o", ms=10.5, mfc="white", mec=INK, mew=2); bar = plt.Line2D([], [], color=INK, lw=2)
    fig.legend([dot, mean, bar], ["one 400-step segment", "average", "middle 80%"], loc="center left", bbox_to_anchor=(.222, .957), ncol=3, frameon=False, fontsize=14, handletextpad=.5, columnspacing=2)
    fig.savefig(out, dpi=180, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1])
