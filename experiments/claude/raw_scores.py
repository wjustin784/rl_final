"""Mean score of every condition of the memory transplant, recomputed from the raw games (results/transplant), and a bar
chart of own / same / other / ghost for each ego agent. python raw_scores.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from analyze import RES, games
from figures import GREY, INK, OUT

CONDS = ["own", "same", "other", "wipe", "ghost"]
NAME = dict(mep="MEP", fcp="FCP", traj="TrajeDi", hsp="HSP", cole="COLE", e3t="E3T", sp="SP")
BARS = dict(own=("#AEB6BF", "Own: its own memory (normal play)"), same=("#0F766E", "Same: memory from another game with the same partner"),
            other=("#5B7FD1", "Other: memory from a game with a different partner"), ghost=("#D98A1F", "Ghost: its own memory, but the partner in view is replaced"))


def table():
    d = games("transplant", "*-R-*"); g = d.groupby(["layout", "method", "cond"]).score.mean().unstack()[CONDS]   # equal weight for every map
    t = g.groupby("method").mean().loc[list(NAME)]; t["games_per_condition"] = d.groupby(["method", "cond"]).size().unstack()["own"]
    t.round(4).to_csv(f"{RES}/tables/transplant_scores.csv"); return t


def draw(t):
    f, ax = plt.subplots(figsize=(13, 6.3), facecolor="#FAFAF7"); ax.set_facecolor("#FAFAF7"); x, ticks, edge = 0, [], {}
    for m in NAME:
        if m == "e3t": x += .9                                     # a wider gap between the agents with and without memory
        c = [k for k in BARS if t.loc[m, k] == t.loc[m, k]]        # agents without memory have no same and no other
        for i, k in enumerate(c):
            ax.bar(x + i, t.loc[m, k], width=.92, color=BARS[k][0]); ax.text(x + i, t.loc[m, k] + 2.5, f"{t.loc[m, k]:.0f}", ha="center", fontsize=14.5, color=INK)
        ticks.append((x + (len(c) - 1) / 2, NAME[m])); edge[m] = (x - .46, x + len(c) - .54); x += len(c) + .9
    for a, b, h in (("mep", "cole", "With memory (GRU)"), ("e3t", "sp", "No memory")):
        ax.plot([edge[a][0], edge[b][1]], [205, 205], color=GREY, lw=1); ax.text((edge[a][0] + edge[b][1]) / 2, 208, h, ha="center", fontsize=14.5, color=GREY)
    ax.set_xticks([p for p, _ in ticks], [n for _, n in ticks], fontsize=16, fontweight="bold"); ax.tick_params(axis="x", length=0, pad=8); ax.set_yticks([])
    ax.set_xlim(-.7, x - .7); ax.set_ylim(0, 222); ax.spines["bottom"].set_color(GREY)
    f.text(.03, .945, "Average score in each condition (points per game)", fontsize=19, fontweight="bold", color=INK)
    f.legend(handles=[Patch(color=c, label=l) for c, l in BARS.values()], loc="upper left", bbox_to_anchor=(.0165, .925), ncol=2, frameon=False, fontsize=14.5, handlelength=1, handleheight=1, columnspacing=2.5, labelspacing=.45)
    f.text(.03, .025, "Mean of three maps with the official partners; 3,000 games per bar. E3T and SP have no memory, so Same and Other do not apply.", fontsize=13.5, color=GREY)
    f.subplots_adjust(left=.03, right=.98, top=.80, bottom=.145); f.savefig(f"{OUT}/7_raw_scores.png", dpi=200, facecolor=f.get_facecolor()); plt.close(f)


if __name__ == "__main__":
    t = table(); print(t.round(1).to_string()); draw(t)
