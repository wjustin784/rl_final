"""Figures: the two figures of fig_source.py with one column per map. Same data, groups, dots and axes (post-hoc, report only).

  python -W ignore -m s3.v2.fig_maps HUMANS_AND_R.png HUMANS_AND_S3A.png
"""
import sys
import numpy as np, pandas as pd
from s3.h3a import LAYOUTS
from s3.v2.fig_source import GREY, INK, legend, panel, s3a_table, table

SAY = {"human": ("Humans", "Weak players are\nmainly slower"), "R": ("R", "Weak partners mainly\ntake detours"), "S3-A": ("S3-A", "Weak partners are\nslower by design\n(speeds set from\nhuman data)")}


def draw(t, out, other):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(13.33, 7.2), sharex=True, sharey=True); fig.subplots_adjust(left=.255, right=.99, top=.865, bottom=.105, wspace=.06, hspace=.09)
    for row, who in zip(axes, ("human", other)):
        for ax, l in zip(row, LAYOUTS):
            d = t[(t.who == who) & (t.layout == l)]; c = np.exp(d.groupby("group")[["log_m", "log_LM"]].mean())
            panel(ax, d[d.show], {g: tuple(c.loc[g]) for g in (0, 2)}, big=.42)
            if who == "human": ax.set_title(l, fontsize=18, fontweight="bold", pad=8)
        fig.canvas.draw(); box = row[0].get_position(); name, say = SAY[who]
        fig.text(.015, box.y1 - .045, name, fontsize=22, fontweight="bold", va="center"); fig.text(.015, box.y1 - .09, say, fontsize=14.5, va="top", linespacing=1.35)
    if other == "R":
        odd = t[(t.who == "R") & (t.pid == "bias7_final") & (t.layout == "unident_s")].iloc[0]
        axes[1][2].annotate("Almost only delivers soup:\nmostly waiting", (np.exp(odd.log_m), np.exp(odd.log_LM)), xytext=(.32, .62), fontsize=11.5, color=GREY, va="top", linespacing=1.25,
                            arrowprops=dict(arrowstyle="-", color=GREY, lw=.8, shrinkA=4, shrinkB=5), bbox=dict(facecolor="white", edgecolor="none", pad=1), zorder=5)
    mid = axes[1][1].get_position(); fig.text((mid.x0 + mid.x1) / 2, .025, "← slower        Speed ÷ strong-group average", fontsize=14, color=GREY, ha="center", va="center")
    fig.text(.218, (axes[0][0].get_position().y1 + axes[1][0].get_position().y0) / 2, "\u2190 more detours        Path efficiency (1 = no detour)", fontsize=14, color=GREY, ha="center", va="center", rotation=90)
    legend(fig, .015); fig.savefig(out, dpi=180, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    t = pd.concat([table().assign(show=True), s3a_table()], ignore_index=True)
    for out, other in zip(sys.argv[1:], ("R", "S3-A")): draw(t, out, other)
