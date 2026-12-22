"""Figure: the exploratory ranking with R, with S3-A's fast partners and with its slow partners (three-map average).

  python -W ignore -m s3.v2.fig_rank OUT.png
"""
import sys
import numpy as np
from scipy.stats import rankdata
from s3.v2 import rank_report as R
from s3.v2.rank_pairs import M, N, load

INK, GREY, LINE, MAIN = "#191919", "#666666", "#b9b9b9", "#f47230"
S = load(); K = {p: rankdata(-S[p]["all"][0].round(9)) for p in ("R", "fast", "slow")}; tau = [R.tau_b(S[a]["all"], S[b]["all"])[0] for a, b in (("R", "fast"), ("fast", "slow"))]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "Liberation Sans", "text.color": INK})
fig, ax = plt.subplots(figsize=(13.33, 6.95)); fig.subplots_adjust(left=.03, right=.97, top=.88, bottom=.03)
X = (0, 1, 2)
for i, m in sorted(enumerate(M), key=lambda t: t[1] == "e3t"):
    y = [K[p][i] for p in ("R", "fast", "slow")]; hot = m == "e3t"; c = MAIN if hot else LINE
    ax.plot(X, y, color=c, lw=4.5 if hot else 2.2, zorder=4 if hot else 2, solid_capstyle="round")
    ax.scatter(X, y, s=190 if hot else 110, color=c, edgecolors="white", linewidths=2, zorder=5 if hot else 3)
    for x, k, ha in ((X[0] - .05, y[0], "right"), (X[2] + .05, y[2], "left")):
        ax.text(x, k, f"{k:g}   {N[m]}" if ha == "right" else f"{N[m]}   {k:g}", ha=ha, va="center", fontsize=17, fontweight="bold" if hot else "normal")
for x, name in zip(X, ("R", "S3-A fast", "S3-A slow")): ax.text(x, .35, name, ha="center", va="center", fontsize=18, fontweight="bold")
for x, what, t in ((.5, "different kind of partner", tau[0]), (1.5, "same script, only slower", tau[1])):
    ax.text(x, .35, f"{what}\nτ = {t:.2f}", ha="center", va="center", fontsize=14, color=GREY, linespacing=1.35)
ax.set_xlim(-.42, 2.42); ax.set_ylim(7.4, 0); ax.axis("off")
fig.text(.03, .945, "Ranking of the seven methods (exploratory, average of three maps, 1 = best)", fontsize=20, fontweight="bold", va="center")
fig.savefig(sys.argv[1], dpi=180, facecolor="white"); print("wrote", sys.argv[1], {p: dict(zip([N[m] for m in M], map(float, K[p]))) for p in K}, [round(float(t), 2) for t in tau])
