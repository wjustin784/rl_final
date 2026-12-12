"""Analysis for pilot v1.

Outputs (per layout) into results/analysis/:
  scores.csv          method x pool mean team reward + 95% hierarchical-bootstrap CI
  ranks.csv           method rank per pool
  tau.csv             Kendall tau-b of each pool's ranking vs R, bootstrap CI, size-matched split-half noise floor
  flips.csv           per method pair: P(rank flip vs R), and whether the flip is "significant"
  behavior.csv        partner event counts per scripted bot (validates the shift axes)
  figs/*.png
usage: python analyze.py results/pilot_v1.csv
"""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

B = 1000
RNG = np.random.default_rng(0)
METHOD_ORDER = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
POOL_ORDER = ["R", "S0_seed", "S1_algo", "S2_conv", "S2_soft", "S3_eps", "S3_spmid", "S4_switch", "S4_soft", "SELF"]
POOL_LABEL = {"R": "R (ZSC-Eval)", "S0_seed": "S0 seed", "S1_algo": "S1 algorithm", "S2_conv": "S2 role",
              "S2_soft": "S2 soft-pref",
              "S3_eps": "S3 ε-noise", "S3_spmid": "S3 SP-mid", "S4_switch": "S4 role-switch",
              "S4_soft": "S4 soft-switch", "SELF": "self-play"}


def cells(df):
    """{method: {partner_id: np.array(episode rewards over seeds x positions x episodes)}}"""
    out = {}
    for (m, p), g in df.groupby(["ego_method", "partner_id"]):
        out.setdefault(m, {})[p] = g.reward.to_numpy()
    return out


def boot_means(c, methods, b=B, paired=None):
    """Hierarchical bootstrap: resample partners, then episodes within each partner.
    Returns array [b, len(methods)] of method means. If partners are shared across methods (paired),
    the same partner draw is used for every method so that rankings are compared on the same partners."""
    res = np.zeros((b, len(methods)))
    if paired is None:
        sets = [set(c[m]) for m in methods]
        paired = all(s == sets[0] for s in sets)
    if paired:
        parts = sorted(c[methods[0]])
        for i in range(b):
            pick = RNG.integers(0, len(parts), len(parts))
            for j, m in enumerate(methods):
                vals = [c[m][parts[k]] for k in pick]
                res[i, j] = np.mean([v[RNG.integers(0, len(v), len(v))].mean() for v in vals])
    else:
        for j, m in enumerate(methods):
            parts = sorted(c[m])
            for i in range(b):
                pick = RNG.integers(0, len(parts), len(parts))
                vals = [c[m][parts[k]] for k in pick]
                res[i, j] = np.mean([v[RNG.integers(0, len(v), len(v))].mean() for v in vals])
    return res


def point_means(c, methods):
    return np.array([np.mean([v.mean() for v in c[m].values()]) for m in methods])


def ranks(x):
    # rank 1 = best (highest reward)
    return (-x).argsort().argsort() + 1


def split_half_floor(c, methods, k, n=B):
    """Null distribution of tau between two disjoint random k-partner subsets of R.
    Answers: how different can two rankings look purely from WHICH partners you sampled?"""
    parts = sorted(c[methods[0]])
    k = min(k, len(parts) // 2)
    taus = []
    for _ in range(n):
        perm = RNG.permutation(len(parts))
        a, b = perm[:k], perm[k:2 * k]
        ma = [np.mean([c[m][parts[i]].mean() for i in a]) for m in methods]
        mb = [np.mean([c[m][parts[i]].mean() for i in b]) for m in methods]
        taus.append(kendalltau(ma, mb, variant="b")[0])
    return np.array(taus), k


def analyze_layout(df, L, outdir):
    methods = [m for m in METHOD_ORDER if m in df.ego_method.unique()]
    pools = [p for p in POOL_ORDER if p in df.pool.unique()]
    C = {p: cells(df[df.pool == p]) for p in pools}
    pt = {p: point_means(C[p], methods) for p in pools}
    bs = {p: boot_means(C[p], methods) for p in pools}

    score_rows, rank_rows, tau_rows, flip_rows = [], [], [], []
    for p in pools:
        lo, hi = np.percentile(bs[p], [2.5, 97.5], axis=0)
        r = ranks(pt[p])
        for j, m in enumerate(methods):
            score_rows.append(dict(layout=L, pool=p, method=m, mean=pt[p][j], ci_lo=lo[j], ci_hi=hi[j],
                                   rel_to_R=pt[p][j] / pt["R"][j]))
            rank_rows.append(dict(layout=L, pool=p, method=m, rank=r[j]))

    for p in pools:
        if p == "R":
            continue
        n_part = int(np.median([len(C[p][m]) for m in methods]))
        tau = kendalltau(pt["R"], pt[p], variant="b")[0]
        tb = np.array([kendalltau(bs["R"][i], bs[p][i], variant="b")[0] for i in range(B)])
        null, k = split_half_floor(C["R"], methods, n_part)
        floor5 = np.nanpercentile(null, 5)
        tau_rows.append(dict(layout=L, pool=p, n_partners=n_part, tau=tau, tau_ci_lo=np.nanpercentile(tb, 2.5),
                             tau_ci_hi=np.nanpercentile(tb, 97.5), noise_k=k, noise_floor_p5=floor5,
                             noise_median=np.nanmedian(null), beyond_noise=bool(tau < floor5)))
        for (i, a), (j, b_) in itertools.combinations(enumerate(methods), 2):
            ref_sign = np.sign(pt["R"][i] - pt["R"][j])
            d_pool = bs[p][:, i] - bs[p][:, j]
            d_ref = bs["R"][:, i] - bs["R"][:, j]
            p_flip = np.mean(np.sign(d_pool) != ref_sign)
            ref_sig = np.percentile(d_ref, 2.5) > 0 or np.percentile(d_ref, 97.5) < 0
            pool_sig_opposite = (np.percentile(d_pool, 97.5) < 0) if ref_sign > 0 else (np.percentile(d_pool, 2.5) > 0)
            flip_rows.append(dict(layout=L, pool=p, a=a, b=b_, R_diff=pt["R"][i] - pt["R"][j],
                                  pool_diff=pt[p][i] - pt[p][j], p_flip=p_flip,
                                  significant_flip=bool(ref_sig and pool_sig_opposite)))
    return (pd.DataFrame(score_rows), pd.DataFrame(rank_rows), pd.DataFrame(tau_rows), pd.DataFrame(flip_rows))


def behavior(df):
    """Partner event counts per scripted bot (averaged over all egos): does each axis change what we intended?"""
    bots = df[df.pool.isin(["S2_conv", "S2_soft", "S3_eps", "S4_switch", "S4_soft"])].drop_duplicates(
        ["layout", "ego_method", "ego_seed", "partner_id", "ego_pos", "episode"])
    cols = {"partner_PLACEMENT_IN_POT": "onion_in_pot", "partner_USEFUL_DISH_PICKUP": "dish_pickup",
            "partner_SOUP_PICKUP": "soup_pickup", "partner_delivery": "delivery",
            "partner_IDLE_MOVEMENT": "idle_move", "partner_STAY": "stay"}
    g = bots.groupby(["layout", "partner_id"])[list(cols)].mean().rename(columns=cols)
    g["reward"] = bots.groupby(["layout", "partner_id"]).reward.mean()
    return g.reset_index()


def figures(scores, ranks_df, tau, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(outdir, "figs"), exist_ok=True)
    for L, s in scores.groupby("layout"):
        pools = [p for p in POOL_ORDER if p in s.pool.unique()]
        methods = [m for m in METHOD_ORDER if m in s.method.unique()]
        M = s.pivot(index="method", columns="pool", values="mean").loc[methods, pools]
        Rk = ranks_df[ranks_df.layout == L].pivot(index="method", columns="pool", values="rank").loc[methods, pools]
        fig, ax = plt.subplots(figsize=(1.25 * len(pools) + 2, 0.6 * len(methods) + 1.6))
        im = ax.imshow(M.values, cmap="viridis", aspect="auto")
        for i in range(len(methods)):
            for j in range(len(pools)):
                ax.text(j, i, f"{M.values[i, j]:.0f}\n#{Rk.values[i, j]}", ha="center", va="center",
                        color="w" if M.values[i, j] < M.values.max() * 0.6 else "k", fontsize=8)
        ax.set_xticks(range(len(pools)), [POOL_LABEL[p] for p in pools], rotation=30, ha="right")
        ax.set_yticks(range(len(methods)), [m.upper() for m in methods])
        ax.set_title(f"{L}: mean team reward (#rank within pool)")
        fig.colorbar(im, ax=ax, fraction=0.03)
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "figs", f"{L}_heatmap.png"), dpi=150)
        plt.close(fig)

        # rank bump chart
        fig, ax = plt.subplots(figsize=(1.1 * len(pools) + 2, 3.6))
        for m in methods:
            ax.plot(range(len(pools)), Rk.loc[m].values, marker="o", label=m.upper())
        ax.set_xticks(range(len(pools)), [POOL_LABEL[p] for p in pools], rotation=30, ha="right")
        ax.set_yticks(range(1, len(methods) + 1))
        ax.invert_yaxis()
        ax.set_ylabel("rank (1 = best)")
        ax.set_title(f"{L}: method rank across partner pools")
        ax.legend(ncol=3, fontsize=8, loc="lower left")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "figs", f"{L}_ranks.png"), dpi=150)
        plt.close(fig)

    # tau vs noise floor
    t = tau[tau.pool != "SELF"]
    lays = list(t.layout.unique())
    fig, axes = plt.subplots(1, len(lays), figsize=(5.5 * len(lays), 3.6), squeeze=False)
    for ax, L in zip(axes[0], lays):
        d = t[t.layout == L]
        x = np.arange(len(d))
        ax.bar(x, d.tau, color=["#c0392b" if b else "#7f8c8d" for b in d.beyond_noise])
        ax.errorbar(x, d.tau, yerr=[d.tau - d.tau_ci_lo, d.tau_ci_hi - d.tau], fmt="none", ecolor="k", capsize=3)
        ax.scatter(x, d.noise_floor_p5, marker="_", s=600, color="#2c7fb8", label="noise floor (5th pct)", zorder=5)
        ax.set_xticks(x, [POOL_LABEL[p] for p in d.pool], rotation=30, ha="right")
        ax.set_ylim(-1.05, 1.05)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"{L}: Kendall τ-b vs R")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "figs", "tau_vs_noise.png"), dpi=150)
    plt.close(fig)


def regroup(df):
    """S2 as analyzed: hard roles (onion-only, balanced, deliver-only); the soft-p bots become 'S2_soft'."""
    soft = df[df.pool == "S2_conv"].copy()
    soft["pool"] = "S2_soft"
    hard = pd.concat([df[df.pool == "S2_role"], df[(df.pool == "S2_conv") & (df.partner_id == "bot_p0.5")]])
    hard["pool"] = "S2_conv"
    # S4 likewise: main = hard-role switch at step 200; soft-p switch kept as 'S4_soft'
    s4soft = df[df.pool == "S4_switch"].copy()
    s4soft["pool"] = "S4_soft"
    s4 = df[df.pool == "S4_role"].copy()
    s4["pool"] = "S4_switch"
    rest = df[~df.pool.isin(["S2_conv", "S2_role", "S4_switch", "S4_role"])]
    return pd.concat([rest, hard, soft, s4, s4soft], ignore_index=True)


def main():
    df = regroup(pd.read_csv(sys.argv[1]))
    outdir = sys.argv[2] if len(sys.argv) > 2 else "results/analysis"
    os.makedirs(outdir, exist_ok=True)
    parts = [analyze_layout(df[df.layout == L], L, outdir) for L in sorted(df.layout.unique())]
    scores, rk, tau, flips = (pd.concat(x) for x in zip(*parts))
    scores.to_csv(f"{outdir}/scores.csv", index=False)
    rk.to_csv(f"{outdir}/ranks.csv", index=False)
    tau.to_csv(f"{outdir}/tau.csv", index=False)
    flips.to_csv(f"{outdir}/flips.csv", index=False)
    behavior(df).to_csv(f"{outdir}/behavior.csv", index=False)
    figures(scores, rk, tau, outdir)
    pd.set_option("display.width", 200)
    print(rk.pivot_table(index=["layout", "method"], columns="pool", values="rank").to_string())
    print(tau.round(2).to_string())
    print(flips[flips.significant_flip].round(2).to_string())


if __name__ == "__main__":
    main()
