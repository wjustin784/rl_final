"""Slide version of the Step-3 figure: raw team reward only (the ratio panels are in probe_validity.png)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
OUT = Path(__file__).parent / "results/analysis/s2_roles"
res = pd.read_csv(OUT / "probe_scores.csv"); res = res[res.metric == "raw"]
L = ["random1", "random3", "unident_s"]
order = [("probe_adapt", "adapts to partner", "#257de0", False), ("probe_random", "ignores partner", "#f47230", False),
         ("probe_adapt_eps0.2", "adapts + 20% random actions", "#257de0", True),
         ("probe_random_eps0.2", "ignores + 20% random actions", "#f47230", True)]
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
for ax, s, t in zip(axes, ["rigid", "fluid"], ["vs rigid specialists (R-like)", "vs fluid partner q=0.45 (human-calibrated)"]):
    for k, (pr, lab, c, hollow) in enumerate(order):
        d = res[(res.partners == s) & (res.probe == pr)].set_index("layout").loc[L]
        xs = np.arange(3) + (k - 1.5) * 0.18
        ax.errorbar(xs, d.value, yerr=[d.value - d.lo, d.hi - d.value], fmt="o", ms=10, lw=2, color=c,
                    markerfacecolor="white" if hollow else c, markeredgewidth=2, label=lab)
    ax.set_xticks(range(3)); ax.set_xticklabels(L); ax.set_title("Team reward " + t, loc="left", fontsize=13)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
axes[0].legend(frameon=False, fontsize=11, loc="upper left")
fig.text(0.01, 0.01, "Scripted probe egos, 30 episodes × 2 positions per cell, 95% bootstrap CI.", fontsize=10, color="#555")
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "probe_raw.png", dpi=160)
