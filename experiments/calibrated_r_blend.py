"""Robustness of human-calibrated R: blend w(lam) = (1-lam)*uniform + lam*w_human (5 bins), lam in 0..1.
Tracks pool mean SI, effective #partners and each method's score/rank, with bootstrap CI at each lam.
Also: which partners carry the human weight, and a leave-top-partner-out re-fit.

usage: python calibrated_r_blend.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from calibrated_r import ROOT, OUT, METHODS, si_of, fit_weights, boot, point, ranks

LAMS = [0, 0.25, 0.5, 0.75, 1.0]
BINS = np.linspace(0, 1, 6)
COL = {"sp": "#8a8a8a", "e3t": "#f47230", "fcp": "#257de0", "mep": "#00b894", "hsp": "#f2a600", "cole": "#ee7fac"}
LAB = {"sp": "SP", "e3t": "E3T", "fcp": "FCP", "mep": "MEP", "hsp": "HSP", "cole": "COLE"}


def main():
    pilot = pd.read_csv(ROOT / "results/pilot_v1.csv")
    human = pd.read_csv(OUT / "player_si.csv"); human = human[human.group == "Human"]
    rows, top, loo = [], [], []
    for L in ["random1", "random3", "unident_s"]:
        r = pilot[(pilot.layout == L) & (pilot.pool == "R")].copy()
        r["psi"] = si_of(r, "partner")
        part_si = {p: g.psi.dropna().values for p, g in r.groupby("partner_id")}
        cells = {m: {p: g.reward.values for p, g in r[r.ego_method == m].groupby("partner_id")} for m in METHODS}
        hsi = human[human.layout == L].SI.values
        wh, _, _ = fit_weights(part_si, hsi, BINS)
        for p, v in sorted(wh.items(), key=lambda x: -x[1])[:4]:
            top.append(dict(layout=L, partner=p, weight=round(v, 3), partner_mean_SI=round(part_si[p].mean(), 3)))
        for lam in LAMS:
            w = {p: (1 - lam) / len(wh) + lam * wh[p] for p in wh}
            bs = boot(cells, w, np.random.default_rng(0)); pt = point(cells, w)
            vp = [p for p in w if len(part_si[p])]; psi = sum(w[p] * part_si[p].mean() for p in vp) / sum(w[p] for p in vp)
            for j, m in enumerate(METHODS):
                rows.append(dict(layout=L, lam=lam, method=m, mean=pt[j], lo=np.percentile(bs[:, j], 2.5),
                                 hi=np.percentile(bs[:, j], 97.5), rank=ranks(pt)[j],
                                 n_eff=1 / sum(v ** 2 for v in w.values()), pool_SI=psi, human_SI=hsi.mean(),
                                 p_e3t_beats_fcp=np.mean(bs[:, 1] > bs[:, 2]), p_e3t_beats_mep=np.mean(bs[:, 1] > bs[:, 3])))
        # leave the top-weighted partner out and re-fit
        p0 = max(wh, key=wh.get)
        ps2 = {p: v for p, v in part_si.items() if p != p0}
        w2, _, _ = fit_weights(ps2, hsi, BINS)
        c2 = {m: {p: v for p, v in cells[m].items() if p != p0} for m in METHODS}
        pt2 = point(c2, w2)
        loo.append(dict(layout=L, dropped=p0, n_eff=1 / sum(v ** 2 for v in w2.values()),
                        pool_SI=sum(w2[p] * ps2[p].mean() for p in w2 if len(ps2[p])) / sum(w2[p] for p in w2 if len(ps2[p])),
                        **{f"rank_{m}": ranks(pt2)[j] for j, m in enumerate(METHODS)}))
    df = pd.DataFrame(rows); df.to_csv(OUT / "calibrated_r_blend.csv", index=False)
    pd.DataFrame(top).to_csv(OUT / "calibrated_r_top_partners.csv", index=False)
    pd.DataFrame(loo).to_csv(OUT / "calibrated_r_loo.csv", index=False)
    pd.set_option("display.width", 200)
    for L in ["random1", "random3", "unident_s"]:
        d = df[df.layout == L]
        print(f"\n=== {L}")
        print(d.pivot_table(index="method", columns="lam", values="rank").loc[METHODS])
        print(d.groupby("lam")[["pool_SI", "n_eff", "p_e3t_beats_fcp", "p_e3t_beats_mep"]].first().round(3))
    print("\nTop-weighted partners:\n", pd.DataFrame(top).to_string(index=False))
    print("\nLeave-top-partner-out re-fit:\n", pd.DataFrame(loo).round(3).to_string(index=False))

    # figure: rank of each method vs pool SI (x = lam), one panel per layout
    plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for ax, L in zip(axes, ["random1", "random3", "unident_s"]):
        d = df[df.layout == L]
        for m in METHODS:
            dm = d[d.method == m].sort_values("lam")
            lw = 3.2 if m == "e3t" else 1.8
            ax.plot(dm.lam, dm["rank"], "-o", color=COL[m], lw=lw, ms=7, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(1.04, dm["rank"].iloc[-1], LAB[m], color="#333", va="center", fontsize=11)
        si = d.groupby("lam").pool_SI.first()
        ax.set_xticks(LAMS); ax.set_xticklabels([f"{l:g}\nSI {si[l]:.2f}" for l in LAMS], fontsize=10)
        ax.set_title(f"{L}  (human SI {d.human_SI.iloc[0]:.2f})", loc="left", fontsize=13)
        ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True); ax.set_xlim(-0.08, 1.2)
    axes[0].set_ylim(6.5, 0.5); axes[0].set_yticks(range(1, 7)); axes[0].set_ylabel("Rank (1 = best)")
    fig.text(0.5, 0.005, "λ: 0 = official R (uniform)  →  1 = R re-weighted to human role-specialisation distribution",
             ha="center", fontsize=11, color="#555")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(OUT / "calibrated_r_blend.png", dpi=160)


if __name__ == "__main__":
    main()
