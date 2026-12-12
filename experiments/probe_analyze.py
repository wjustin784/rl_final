"""Step 3 + Step 4 analysis for S2.

Step 3 (iff validity, probe egos, results/probe_v1.csv):
  raw   = mean team reward vs a partner set
  ratio = reward vs partner set / reward vs the balanced bot (bot_p0.5) -> cancels the ego's own motor skill
  Partner sets: rigid = {place_onion_in_pot, deliver_soup}; fluid = {fluid_q0.45}
  2x2 contrasts (bootstrap over episodes within cells, B=1000):
    capability effect = M(adapt) - M(random)            at eps 0 and eps 0.2   -> want > 0 (if / only if)
    skill effect      = M(x) - M(x + eps0.2)            for x in adapt, random -> want ~ 0 (other causes excluded)
Step 4 (RL egos vs S2 v2 fluid partners, results/s2v2_fluid.csv; denominator bot_p0.5 from pilot_v1):
  per method: raw reward vs fluid_q0.45, ratio vs bot_p0.5, rank; compared to R.
Manipulation check: SI and switch rate of fluid partners vs humans.

usage: python probe_analyze.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from switch_rate import rates
from calibrated_r import si_of

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_roles"
B = 1000
LAYOUTS = ["random1", "random3", "unident_s"]
SETS = {"rigid": ["place_onion_in_pot", "deliver_soup"], "fluid": ["fluid_q0.45"], "base": ["bot_p0.5"]}
PROBES = ["probe_adapt", "probe_random", "probe_adapt_eps0.2", "probe_random_eps0.2", "probe_fixed_onion",
          "probe_fixed_onion_eps0.2"]
PLAB = {"probe_adapt": "adapt", "probe_random": "random", "probe_adapt_eps0.2": "adapt+ε",
        "probe_random_eps0.2": "random+ε", "probe_fixed_onion": "fixed", "probe_fixed_onion_eps0.2": "fixed+ε"}


def set_mean_boot(d, partners, rng):
    """bootstrap distribution of the mean over partners (equal weight) of per-partner episode means"""
    vals = [d[d.partner_id == p].reward.to_numpy() for p in partners]
    if any(len(v) == 0 for v in vals):
        return np.full(B, np.nan), np.nan
    bs = np.mean([[v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)] for v in vals], axis=0)
    return bs, np.mean([v.mean() for v in vals])


def step3():
    p = pd.read_csv(ROOT / "results/probe_v1.csv")
    rng = np.random.default_rng(0)
    rows, boots = [], {}
    for L in LAYOUTS:
        for pr in PROBES:
            d = p[(p.layout == L) & (p.probe == pr)]
            bb, pb = set_mean_boot(d, SETS["base"], rng)
            for s in ("rigid", "fluid"):
                bs, pt = set_mean_boot(d, SETS[s], rng)
                boots[(L, pr, s, "raw")] = bs
                boots[(L, pr, s, "ratio")] = bs / bb
                for metric, b_, v in (("raw", bs, pt), ("ratio", bs / bb, pt / pb)):
                    rows.append(dict(layout=L, probe=pr, partners=s, metric=metric, value=v,
                                     lo=np.nanpercentile(b_, 2.5), hi=np.nanpercentile(b_, 97.5)))
    res = pd.DataFrame(rows); res.to_csv(OUT / "probe_scores.csv", index=False)
    con = []
    for L in LAYOUTS:
        for s in ("rigid", "fluid"):
            for metric in ("raw", "ratio"):
                g = lambda pr: boots[(L, pr, s, metric)]
                tests = {
                    "capability (adapt - random), eps 0": g("probe_adapt") - g("probe_random"),
                    "capability (adapt - random), eps 0.2": g("probe_adapt_eps0.2") - g("probe_random_eps0.2"),
                    "skill (adapt - adapt+eps)": g("probe_adapt") - g("probe_adapt_eps0.2"),
                    "skill (random - random+eps)": g("probe_random") - g("probe_random_eps0.2"),
                }
                for t, b_ in tests.items():
                    lo, hi = np.nanpercentile(b_, [2.5, 97.5])
                    con.append(dict(layout=L, partners=s, metric=metric, test=t, mean=np.nanmean(b_), lo=lo, hi=hi,
                                    excludes_0=(lo > 0) or (hi < 0)))
    con = pd.DataFrame(con); con.to_csv(OUT / "probe_validity.csv", index=False)
    pd.set_option("display.width", 200)
    print("=== Step 3 probe scores")
    print(res.pivot_table(index=["partners", "metric", "probe"], columns="layout", values="value").round(2))
    print("\n=== Step 3 validity contrasts (want: capability CI > 0, skill CI ∋ 0)")
    print(con.round(3).to_string(index=False))

    # figure: rows = partner set, cols = raw / ratio; x = layout, points = 4 probes of the 2x2
    order = ["probe_adapt", "probe_random", "probe_adapt_eps0.2", "probe_random_eps0.2"]
    col = {"probe_adapt": "#257de0", "probe_random": "#f47230", "probe_adapt_eps0.2": "#257de0",
           "probe_random_eps0.2": "#f47230"}
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for i, s in enumerate(("rigid", "fluid")):
        for j, metric in enumerate(("raw", "ratio")):
            ax = axes[i, j]
            for k, pr in enumerate(order):
                d = res[(res.partners == s) & (res.metric == metric) & (res.probe == pr)].set_index("layout").loc[LAYOUTS]
                xs = np.arange(3) + (k - 1.5) * 0.18
                hollow = "eps" in pr
                ax.errorbar(xs, d.value, yerr=[d.value - d.lo, d.hi - d.value], fmt="o", ms=9, lw=2, color=col[pr],
                            markerfacecolor="white" if hollow else col[pr], markeredgewidth=2, label=PLAB[pr])
            ax.set_xticks(range(3)); ax.set_xticklabels(LAYOUTS)
            ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True)
            pname = "rigid specialists (R-like)" if s == "rigid" else "fluid partner q=0.45 (human-calibrated)"
            ax.set_title(f"{'Raw team reward' if metric == 'raw' else 'Ratio to balanced-bot reward'} · {pname}",
                         loc="left", fontsize=12)
            if metric == "ratio":
                ax.axhline(1, color="#999", lw=1, ls="--")
    axes[0, 0].legend(frameon=False, ncol=4, fontsize=10, loc="lower left")
    fig.text(0.01, 0.005, "Filled = good motor skill, hollow = +20% random actions. Blue = adapts to partner, "
             "orange = same scripts but ignores partner. 95% bootstrap CI.", fontsize=10, color="#555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "probe_validity.png", dpi=160)


def step4():
    f = ROOT / "results/s2v2_fluid.csv"
    if not f.exists():
        print("s2v2_fluid.csv missing; skip step 4"); return
    s = pd.read_csv(f)
    pilot = pd.read_csv(ROOT / "results/pilot_v1.csv")
    base = pilot[(pilot.pool == "S2_conv") & (pilot.partner_id == "bot_p0.5")]
    R = pilot[pilot.pool == "R"]
    rng = np.random.default_rng(0)
    rows = []
    methods = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]

    def boot_seed(d):
        # hierarchical: seeds, then episodes within seed
        g = [x.reward.to_numpy() for _, x in d.groupby("ego_seed")]
        out = np.empty(B)
        for b in range(B):
            pick = rng.integers(0, len(g), len(g))
            out[b] = np.mean([(v := g[k])[rng.integers(0, len(v), len(v))].mean() for k in pick])
        return out, np.mean([v.mean() for v in g])

    for L in LAYOUTS:
        for m in methods:
            for part in ("fluid_q0.45", "fluid_q0.1"):
                d = s[(s.layout == L) & (s.ego_method == m) & (s.partner_id == part)]
                bf, pf = boot_seed(d)
                bb, pb = boot_seed(base[(base.layout == L) & (base.ego_method == m)])
                br, pr_ = boot_seed(R[(R.layout == L) & (R.ego_method == m)])
                rows.append(dict(layout=L, method=m, partner=part, raw=pf, raw_lo=np.percentile(bf, 2.5),
                                 raw_hi=np.percentile(bf, 97.5), ratio=pf / pb, ratio_lo=np.percentile(bf / bb, 2.5),
                                 ratio_hi=np.percentile(bf / bb, 97.5), R=pr_))
    r = pd.DataFrame(rows)
    for (L, part), d in r.groupby(["layout", "partner"]):
        r.loc[d.index, "rank_raw"] = d.raw.rank(ascending=False).astype(int)
        r.loc[d.index, "rank_ratio"] = d.ratio.rank(ascending=False).astype(int)
        r.loc[d.index, "rank_R"] = d.R.rank(ascending=False).astype(int)
    r.to_csv(OUT / "s2v2_rl_scores.csv", index=False)
    print("\n=== Step 4: RL egos vs S2 v2 fluid partners")
    print(r.round(2).to_string(index=False))

    # manipulation check: SI and switch rate of the fluid partner itself
    mc = []
    probe = pd.read_csv(ROOT / "results/probe_v1.csv")
    for src, df in (("vs RL egos", s), ("vs probe_random", probe[probe.probe == "probe_random"])):
        for (L, part), d in df[df.partner_id.isin(["fluid_q0.45", "fluid_q0.1"])].groupby(["layout", "partner_id"]):
            mc.append(dict(layout=L, partner=part, source=src, SI=si_of(d, "partner").mean(),
                           switch_rate=np.nanmean(rates(d, "partner"))))
    mc = pd.DataFrame(mc); mc.to_csv(OUT / "s2v2_manipulation.csv", index=False)
    print("\n=== Manipulation check (human: SI 0.42-0.49, switch rate 0.38-0.49)")
    print(mc.round(3).to_string(index=False))


if __name__ == "__main__":
    step3()
    step4()
