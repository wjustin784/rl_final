"""Figures: are weak people slow or wandering, and what about the weak partners of R and of S3-A? (post-hoc, report only)

  python -W ignore -m s3.v2.fig_source HUMANS_AND_R.png HUMANS_AND_S3A.png

Humans and R: same data, groups and numbers as s3/posthoc/weak_strong_values.py (humans) and s3/posthoc/r_same_grouping.py (R).
Groups: lowest and highest third by overall efficiency L/T on each map, formed on one half of the data and drawn from the other half.
S3-A (version 2, the games of verdict A): the same thirds by overall efficiency, which on every map are exactly the three slowest, middle
and fastest partners (checked below). One dot is one game, because a game holds about as many subtasks as a human dot. 108 of the games
are drawn, four per partner and map (p = 1 counts twice), so that both panels have about the same number of dots; averages use all games.
"""
import sys, zlib
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table, unit_table
from s3.validate import agent_units


def table():
    """One row per dot: who, layout, group (0 weak, 1 middle, 2 strong), log path, log speed (the strong group of the map = 0)."""
    u, rows = unit_table(subtask_table()), []
    r = agent_units(pd.read_csv("results/s3a_h3b_v1.csv")); r = r[r.partner != "normal_partner"]
    r = r[~((r.layout == "random1") & (r.partner == "bias10_mid"))]          # the same file as bias10_final
    for l in LAYOUTS:
        h = u[u.layout == l].sort_values("group_LT", kind="stable")[["log_LM", "log_e", "log_m", "pid"]].assign(who="human")
        half = lambda k: r[(r.layout == l) & (r.unit % 2 == k)].groupby("partner")[["log_LM", "log_e", "log_m"]].mean().dropna()
        a, b = half(0), half(1); ok = a.index.intersection(b.index); o = a.loc[ok].sum(axis=1).sort_values().index
        for x in (h, b.loc[o][["log_LM", "log_e", "log_m"]].assign(who="R", pid=o)):
            k = len(x) // 3; x = x.reset_index(drop=True).assign(layout=l, group=1)
            x.loc[:k - 1, "group"], x.loc[len(x) - k:, "group"] = 0, 2
            rows.append(x.assign(log_m=x.log_m - x[x.group == 2].log_m.mean()))
    return pd.concat(rows, ignore_index=True)


def s3a_table():
    """Same columns for S3-A, one row per game; show = the games that are drawn as dots."""
    d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); d = d[d.partner.str.startswith("near_")]
    d = pd.concat([d, d[d.partner == "near_1000"].assign(partner="near_1000b")], ignore_index=True)                       # two of the nine partners are p = 1
    both = lambda k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"]
    x = add_terms(pd.DataFrame({k: both(k) for k in COUNTS}).where(both("n") >= MIN_SUB))[["log_LM", "log_e", "log_m", "log_LT"]].assign(who="S3-A", pid=d.partner, layout=d.layout).dropna()
    rng, rows = np.random.default_rng(zlib.crc32(b"S3A-fig-v1")), []
    for l in LAYOUTS:
        g = x[x.layout == l]; order = list(g.groupby("pid").log_LT.mean().sort_values(kind="stable").index)
        assert [n.rstrip("b") for n in order] == sorted(n.rstrip("b") for n in order)                                       # least efficient = slowest
        g = g.assign(group=g.pid.map({n: i // 3 for i, n in enumerate(order)}), show=False)
        for n in order: g.loc[rng.choice(g.index[g.pid == n], 4, replace=False), "show"] = True
        rows.append(g.assign(log_m=g.log_m - g[g.group == 2].log_m.mean()))
    return pd.concat(rows, ignore_index=True)


def centres(t, who):
    """{group: (speed, path)}: geometric mean inside each map, then over the three maps."""
    c = t[t.who == who].groupby(["group", "layout"])[["log_m", "log_LM"]].mean().groupby("group").mean()
    return {g: tuple(np.exp(c.loc[g, ["log_m", "log_LM"]])) for g in (0, 1, 2)}


INK, GREY, LINE, WEAK, MID, STRONG = "#191919", "#666666", "#e7e7e7", "#f47230", "#c2c2c2", "#257de0"


TITLE = {"R": "R: weak partners mainly take detours", "S3-A": "S3-A: weak partners are slower by design"}


def panel(ax, d, c, big=1):
    """Dots d, their group averages c, and the axes that all panels of all figures share."""
    for g, col, mk, size in ((1, MID, "o", 46), (2, STRONG, "D", 52), (0, WEAK, "o", 66)):
        x = d[d.group == g]; ax.scatter(np.exp(x.log_m), np.exp(x.log_LM), s=size, c=col, marker=mk, edgecolors="white", linewidths=1.1, zorder=3)
    for g, col, mk, size in ((2, STRONG, "D", 230), (0, WEAK, "o", 330)):                      # the two group averages
        ax.scatter(*c[g], s=size * big, c=col, marker=mk, edgecolors=INK, linewidths=2, zorder=6)
    ax.set_xlim(.3, 1.3); ax.set_ylim(.2, 1.05); ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(.4, 1.21, .2)); ax.set_yticks(np.arange(.2, 1.01, .2)); ax.grid(color=LINE, lw=.8); ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=13, labelcolor=GREY)
    for k, sp in ax.spines.items(): sp.set_visible(k in ("left", "bottom")); sp.set_color("#c2c2c2")


def legend(fig, left):
    import matplotlib.pyplot as plt
    mark = lambda col, mk, s, e="white", w=1.1: plt.Line2D([], [], ls="", marker=mk, ms=s, mfc=col, mec=e, mew=w)
    head = fig.text(left, .955, "Grouped by overall efficiency:", fontsize=14, va="center"); fig.canvas.draw()
    x = fig.transFigure.inverted().transform((head.get_window_extent().x1, 0))[0]
    fig.legend([mark(WEAK, "o", 10), mark(MID, "o", 8.5), mark(STRONG, "D", 8.5), mark("white", "o", 13, INK, 2)], ["Weak (lowest third)", "Middle third", "Strong (highest third)", "Group average"],
               loc="center left", bbox_to_anchor=(x, .955), ncol=4, frameon=False, fontsize=14, handletextpad=.3, columnspacing=1.6)


def draw(t, out, other):
    """English labels, no ratios and no footnote; what the reader still has to be told is in S3_A_v2_結果.md, next to the figure's name."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.95), sharex=True, sharey=True); fig.subplots_adjust(left=.07, right=.985, top=.84, bottom=.118, wspace=.07)
    for ax, who, title in zip(axes, ("human", other), ("Humans: weak players are mainly slower", TITLE[other])):
        d, c = t[t.who == who], centres(t, who); d = d[d.show]
        panel(ax, d, c)
        ax.set_title(title, fontsize=20, fontweight="bold", loc="left", pad=12)
        ax.set_xlabel("\u2190 slower        Speed \u00f7 strong-group average", fontsize=14, color=GREY, labelpad=8)
    note = dict(fontsize=13, color=GREY, va="top", linespacing=1.3, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=5)
    if other == "R":
        odd = t[(t.who == "R") & (t.pid == "bias7_final") & (t.layout == "unident_s")].iloc[0]
        axes[1].annotate("Almost only delivers soup:\nmostly waiting, not really slow", (np.exp(odd.log_m), np.exp(odd.log_LM)), xytext=(.335, .70),
                         arrowprops=dict(arrowstyle="-", color=GREY, lw=.8, shrinkA=7, shrinkB=5), **note)
    else:
        axes[1].text(.335, .45, "Speeds were set from human data", **note)
    axes[0].set_ylabel("\u2190 more detours        Path efficiency (1 = no detour)", fontsize=14, color=GREY, labelpad=8)
    legend(fig, .07)
    fig.savefig(out, dpi=180, facecolor="white"); print("wrote", out)


if __name__ == "__main__":
    t = pd.concat([table().assign(show=True), s3a_table()], ignore_index=True); pd.set_option("display.width", 160)
    for out, other in zip(sys.argv[1:], ("R", "S3-A")):
        draw(t, out, other)
    print(t.groupby(["who", "layout", "group"]).size().unstack().to_string())
    for who in ("human", "R", "S3-A"):
        c = centres(t, who); d = t[t.who == who]; w, s = d[d.group == 0], d[d.group == 2]
        print(f"{who}: strong {c[2][0]:.2f}, {c[2][1]:.2f}; weak {c[0][0]:.2f}, {c[0][1]:.2f}; weak / strong speed {c[0][0] / c[2][0]:.3f}, path {c[0][1] / c[2][1]:.3f}")
        gap = d.groupby(["group", "layout"])[["log_m", "log_LM", "log_e"]].mean().groupby("group").mean(); gap = gap.loc[0] - gap.loc[2]
        print(f"   weak / strong overall {np.exp(gap.sum()):.3f}, waiting {np.exp(gap.log_e):.3f}; share of the gap: speed {gap.log_m / gap.sum():.0%}, path {gap.log_LM / gap.sum():.0%}, waiting {gap.log_e / gap.sum():.0%}")
        q = lambda x: "{:.2f}-{:.2f}".format(*np.exp(x).quantile([.05, .95])); print(f"   middle 90% of all dots: speed {q(d.log_m)}, path {q(d.log_LM)}")
        lo = d.loc[(d[d.group == 0].log_LM if who == "human" else d[d.group == 0].log_m).idxmin()]; e = d.drop(lo.name)
        g2 = e.groupby(["group", "layout"])[["log_m", "log_LM"]].mean().groupby("group").mean(); g2 = np.exp(g2.loc[0] - g2.loc[2])
        print(f"   without the odd one ({lo.pid}, {lo.layout}, speed {np.exp(lo.log_m):.2f}, path {np.exp(lo.log_LM):.2f}): weak / strong speed {g2.log_m:.2f}, path {g2.log_LM:.2f}")
        for k, name in (("log_m", "speed"), ("log_LM", "path")):
            auc = np.mean([(a > b) + .5 * (a == b) for l in LAYOUTS for a in s[s.layout == l][k] for b in w[w.layout == l][k]])
            print(f"   {name}: a strong one beats a weak one of the same map {auc:.0%} of the time; weak range {np.exp(w[k]).min():.2f}-{np.exp(w[k]).max():.2f}, strong range {np.exp(s[k]).min():.2f}-{np.exp(s[k]).max():.2f}")
    print("axis range:", np.exp(t.log_m).min().round(2), np.exp(t.log_m).max().round(2), np.exp(t.log_LM).min().round(2), np.exp(t.log_LM).max().round(2))
