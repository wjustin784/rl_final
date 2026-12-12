"""Role-switch rate for agents (from results/trace_v1.csv, per-50-step event counts) vs humans.

Definition (same as human_roles.py): per player per 400-step episode, label each 50-step window by its
dominant side (onion vs dish; ties/empty windows skipped); switch rate = fraction of consecutive labelled
windows whose label changes. Players with < 3 labelled windows are skipped.

usage: python switch_rate.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from human_roles import cluster_boot

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_roles"
NWIN = 8


def rates(df, who):
    on = df[[f"{who}_won{w}" for w in range(NWIN)]].to_numpy()
    di = df[[f"{who}_wdi{w}" for w in range(NWIN)]].to_numpy()
    out = []
    for o, d in zip(on, di):
        lab = [a > b for a, b in zip(o, d) if a != b]
        out.append(np.mean(np.diff(lab) != 0) if len(lab) >= 3 else np.nan)
    return np.array(out)


def main():
    t = pd.read_csv(ROOT / "results/trace_v1.csv")
    rows = []
    groups = [("R (HSP bias)", t.pool == "R", "partner", "partner_id"),
              ("RL self-play", t.pool == "SELF", "ego", "ego_method"),
              ("S2 bots (pilot)", t.pool.isin(["S2_conv", "S2_role"]), "partner", "partner_id"),
              ("RL egos with R", t.pool == "R", "ego", "ego_method")]
    per = []
    for g, mask, who, unit in groups:
        d = t[mask]
        r = rates(d, who)
        per.append(pd.DataFrame(dict(group=g, layout=d.layout.values, unit=d[unit].values, switch_rate=r)))
    h = pd.read_csv(OUT / "human_persistence.csv")
    per.append(pd.DataFrame(dict(group="Human", layout=h.layout, unit=h.unit, switch_rate=h.switch_rate)))
    per = pd.concat(per).dropna()
    per.to_csv(OUT / "switch_rate_per_player.csv", index=False)
    for (g, L), d in per.groupby(["group", "layout"]):
        m, lo, hi = cluster_boot(d.switch_rate.values, d.unit.values)
        rows.append(dict(layout=L, group=g, n=len(d), units=d.unit.nunique(), mean=m, lo=lo, hi=hi,
                         frac_never_switch=(d.switch_rate == 0).mean()))
    s = pd.DataFrame(rows).sort_values(["layout", "group"])
    s.to_csv(OUT / "switch_rate_summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(s.round(3).to_string(index=False))

    groups = ["Human", "R (HSP bias)", "RL self-play", "S2 bots (pilot)"]
    cols = dict(zip(groups, ["#257de0", "#f47230", "#00b894", "#f2a600"]))
    layouts = ["random1", "random3", "unident_s"]
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.2
    for gi, g in enumerate(groups):
        d = s[s.group == g].set_index("layout").reindex(layouts)
        xs = np.arange(3) + (gi - 1.5) * w
        ax.errorbar(xs, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="o", ms=9, lw=2, color=cols[g],
                    label=g, markeredgecolor="white", markeredgewidth=2)
    ax.set_xticks(range(3)); ax.set_xticklabels(layouts); ax.set_ylim(0, 0.7)
    ax.set_ylabel("Role-switch rate between 50-step windows")
    ax.set_title("How often a player changes side (onion ↔ dish) within an episode", loc="left", fontsize=13)
    ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=4, fontsize=10.5, loc="upper left")
    fig.text(0.01, 0.01, "CI = bootstrap over trials (human) / partners or methods (agents). Players with < 3 labelled windows skipped.",
             fontsize=9.5, color="#666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "switch_rate.png", dpi=160)


if __name__ == "__main__":
    main()
