"""Switching cost: reward vs fluid_q0.1 (rarely switches) minus reward vs fluid_q0.45 (human switch rate).
Both partners are the SAME scripts (hard onion-only / deliver-only roles); only the switch frequency differs,
so the difference isolates "partner changes role" from "partner is scripted" and from the ego's own skill.

RL egos  : results/s2v2_fluid.csv, paired by ego seed and position (hierarchical bootstrap: seeds, then episodes).
Probes   : results/probe_v1.csv, paired by position.
Also: pairwise significant rank flips of RL methods, fluid_q0.45 vs R (non-paired: different partners).

usage: python switch_cost.py
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_roles"
B = 1000
LAYOUTS = ["random1", "random3", "unident_s"]
METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
LAB = {"sp": "SP", "e3t": "E3T", "fcp": "FCP", "mep": "MEP", "hsp": "HSP", "cole": "COLE"}


def boot_units(groups, rng):
    """groups: list of arrays (one per unit). Bootstrap units then values within unit -> mean."""
    out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(groups), len(groups))
        out[b] = np.mean([(v := groups[k])[rng.integers(0, len(v), len(v))].mean() for k in pick])
    return out


def main():
    rng = np.random.default_rng(0)
    s = pd.read_csv(ROOT / "results/s2v2_fluid.csv")
    rows = []
    for L in LAYOUTS:
        for m in METHODS:
            d = s[(s.layout == L) & (s.ego_method == m)]
            # per (seed, pos): mean(q0.1) - mean(q0.45)  -> unit-level paired differences, episodes resampled
            groups = []
            for (seed, pos), g in d.groupby(["ego_seed", "ego_pos"]):
                a = g[g.partner_id == "fluid_q0.1"].reward.to_numpy()
                b = g[g.partner_id == "fluid_q0.45"].reward.to_numpy()
                groups.append((a, b))
            bs = np.empty(B)
            for i in range(B):
                pick = rng.integers(0, len(groups), len(groups))
                bs[i] = np.mean([groups[k][0][rng.integers(0, len(groups[k][0]), len(groups[k][0]))].mean()
                                 - groups[k][1][rng.integers(0, len(groups[k][1]), len(groups[k][1]))].mean()
                                 for k in pick])
            pt = np.mean([a.mean() - b.mean() for a, b in groups])
            base = np.mean([a.mean() for a, _ in groups])
            rows.append(dict(layout=L, ego=m, kind="RL", cost=pt, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                             rel_cost=pt / base, reward_q01=base))
    p = pd.read_csv(ROOT / "results/probe_v1.csv")
    for L in LAYOUTS:
        for pr in ["probe_adapt", "probe_random", "probe_fixed_onion", "probe_adapt_eps0.2", "probe_random_eps0.2"]:
            d = p[(p.layout == L) & (p.probe == pr)]
            a = d[d.partner_id == "fluid_q0.1"].reward.to_numpy(); b = d[d.partner_id == "fluid_q0.45"].reward.to_numpy()
            bs = np.array([a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean()
                           for _ in range(B)])
            rows.append(dict(layout=L, ego=pr, kind="probe", cost=a.mean() - b.mean(), lo=np.percentile(bs, 2.5),
                             hi=np.percentile(bs, 97.5), rel_cost=(a.mean() - b.mean()) / a.mean(), reward_q01=a.mean()))
    r = pd.DataFrame(rows)
    r["excludes_0"] = (r.lo > 0) | (r.hi < 0)
    r.to_csv(OUT / "switch_cost.csv", index=False)
    pd.set_option("display.width", 200)
    print("=== Switching cost = reward(q0.1) - reward(q0.45); > 0 means the ego loses when the partner switches roles")
    print(r.round(3).to_string(index=False))

    # pairwise significant flips: fluid_q0.45 vs R (RL egos)
    pilot = pd.read_csv(ROOT / "results/pilot_v1.csv")
    R = pilot[pilot.pool == "R"]
    fl = []
    for L in LAYOUTS:
        bf, br = {}, {}
        for m in METHODS:
            d = s[(s.layout == L) & (s.ego_method == m) & (s.partner_id == "fluid_q0.45")]
            bf[m] = boot_units([g.reward.to_numpy() for _, g in d.groupby("ego_seed")], rng)
            dr = R[(R.layout == L) & (R.ego_method == m)]
            # R: units = partners (as in analyze.py), episodes pooled over seeds within partner
            br[m] = boot_units([g.reward.to_numpy() for _, g in dr.groupby("partner_id")], rng)
        for a, b in itertools.combinations(METHODS, 2):
            cf = np.percentile(bf[a] - bf[b], [2.5, 97.5]); cr = np.percentile(br[a] - br[b], [2.5, 97.5])
            sig = (cf[0] > 0 and cr[1] < 0) or (cf[1] < 0 and cr[0] > 0)
            if sig:
                fl.append(dict(layout=L, winner_under_fluid=a if cf[0] > 0 else b, loser_under_fluid=b if cf[0] > 0 else a,
                               diff_fluid=float(np.mean(bf[a] - bf[b])), diff_R=float(np.mean(br[a] - br[b]))))
    fl = pd.DataFrame(fl); fl.to_csv(OUT / "s2v2_sig_flips_vs_R.csv", index=False)
    print("\n=== Significant flips (fluid_q0.45 vs R)")
    print(fl.round(1).to_string(index=False) if len(fl) else "none")

    # figure: switching cost per RL method per layout
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, L in zip(axes, LAYOUTS):
        d = r[(r.layout == L) & (r.kind == "RL")].set_index("ego").loc[METHODS]
        ys = np.arange(len(METHODS))
        ax.axvline(0, color="#999", lw=1)
        for y, (m, row) in zip(ys, d.iterrows()):
            c = "#f47230" if row.excludes_0 and row.cost > 0 else ("#257de0" if row.excludes_0 else "#8a8a8a")
            ax.plot([row.lo, row.hi], [y, y], color=c, lw=2.5)
            ax.plot(row.cost, y, "o", color=c, ms=9, markeredgecolor="white", markeredgewidth=2)
        ax.set_yticks(ys); ax.set_yticklabels([LAB[m] for m in METHODS]); ax.invert_yaxis()
        ax.set_title(L, loc="left"); ax.grid(axis="x", color="#e5e5e5"); ax.set_axisbelow(True)
    axes[1].set_xlabel("Switching cost = reward vs rarely-switching partner − reward vs human-rate switching partner")
    fig.text(0.01, 0.01, "Orange: significant loss when partner switches roles; blue: significant gain; gray: CI includes 0. "
             "95% bootstrap CI over seeds × positions, then episodes.", fontsize=10, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "switch_cost.png", dpi=160)


if __name__ == "__main__":
    main()
