"""Figure for Step 1: player specialisation (SI) by population and layout."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).parent / "results/analysis/s2_roles"
s = pd.read_csv(OUT / "summary.csv"); p = pd.read_csv(OUT / "player_si.csv")
groups = ["Human", "R (HSP bias)", "RL self-play", "S2 bots (pilot)"]
cols = dict(zip(groups, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
layouts = ["random1", "random3", "unident_s"]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
w = 0.2
for ax, key, title in [(axes[0], "mean", "Mean player specialisation SI (95% CI)"),
                       (axes[1], "frac", "Share of fully specialised players (SI ≥ 0.8)")]:
    for gi, g in enumerate(groups):
        xs = np.arange(3) + (gi - 1.5) * w
        d = s[(s.metric == "SI") & (s.group == g)].set_index("layout").loc[layouts]
        if key == "mean":
            ax.errorbar(xs, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="o", ms=9, lw=2,
                        color=cols[g], label=g, capsize=0, markeredgecolor="white", markeredgewidth=2)
        else:
            ax.bar(xs, d["frac_SI_ge_0_8"], width=w - 0.03, color=cols[g], label=g)
    ax.set_xticks(range(3)); ax.set_xticklabels(layouts); ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=13, loc="left"); ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
axes[0].set_ylabel("0 = does both sides · 1 = one side only")
axes[1].legend(frameon=False, loc="upper left", fontsize=11)
fig.text(0.01, 0.01, "Human: Carroll et al. 2019 human–human trials, 400-step segments (n≈100 players-segments/layout). "
         "Agents: pilot_v1 episodes. CI = bootstrap over trials / partners.", fontsize=9.5, color="#666")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "s2_specialisation.png", dpi=160)
print("saved")
