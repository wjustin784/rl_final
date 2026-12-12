"""Analysis for partner_likeness.py (Phase B / C / V) + human switching-time analysis.

Writes into results/analysis/s2_likeness/ and prints a log. Each part runs only if its input exists.
  B1 phaseB_distance.csv      every Phase-B partner (group) x metric: distance to humans / noise ceiling
  B2 reactivity_check.csv     sw_same - sw_diff and react for every partner: does the metric detect the
                              known-reactive ComplementAgent (probe_adapt)?
  B3 bias_weights_behavior.csv  decoded HSP bias reward weights of the 20 R agents vs their behaviour
     bsw_pairs.json           most onion-leaning / most dish-leaning R agent per layout (for bsw_pair)
  H  human_spells.csv         human role-spell durations in steps; exponential (memoryless) fit test
  C  hazard_sweep.csv         BiasSwitch partner, SR vs hazard; bsw_hazard.json = SR-calibrated hazard
  V  validation.csv           calibrated BiasSwitch partners on held-out egos, all metrics vs ceiling
usage: python likeness_analyze.py
"""
import ast, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import wasserstein_distance

from human_roles import HH, LAYOUT_MAP, ONION, human_events, cluster_boot
from partner_likeness import OUT, ROOT, load_metrics, bias_weights, dist_table, HAZARDS

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400)
VAL_METRICS = ["SI", "dwell", "react", "sw_same", "sw_diff", "idle", "interact", "soups"]
ALL_METRICS = ["SR"] + VAL_METRICS
# candidate low-level metrics normalised by non-stay steps (human idle is inflated by real-time play);
# reported separately, not counted in the pass totals until the TA agrees to the redefinition
CAND = ["interact_active", "ev_per_active"]
TAB_METRICS = ALL_METRICS + CAND
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.append(s)


def derive(d):
    d = d.copy()
    act = (1 - d.idle).replace(0, np.nan)
    d["interact_active"] = d.interact / act
    d["ev_per_active"] = d.n_ev / (act * 400)
    return d


def human():
    from human_likeness import noise_ceiling
    h = derive(pd.read_csv(OUT / "human_metrics.csv"))
    ceil = pd.read_csv(OUT / "noise_ceiling.csv")
    rng = np.random.default_rng(1)
    extra = [dict(layout=L, metric=m, role="candidate", ceiling_median=a, ceiling_p95=b, n_half=c)
             for m in CAND for L, (a, b, c) in noise_ceiling(h, m, rng).items()]
    return h, pd.concat([ceil, pd.DataFrame(extra)], ignore_index=True)


def label(df):
    """Partner label for tables: R and RL agents pooled per group, scripts individually."""
    return np.where(df.group.isin(["R", "RL agent"]), df.group, df.partner)


# ------------------------------------------------------------------ B
def part_b(h, ceil, rng):
    m = derive(load_metrics("B"))
    p = m[m.who == "partner"].copy()
    p["label"] = label(p)
    say("\n=== B1. Phase B: distance to humans / noise ceiling (ratio <= 1: within human noise) ===")
    d = dist_table(h, ceil, p, ["label"], TAB_METRICS, rng)
    d.to_csv(OUT / "phaseB_distance.csv", index=False)
    piv = d.pivot_table(index=["label"], columns="metric", values="ratio", aggfunc="mean")[TAB_METRICS]
    piv["n_within(of 9)"] = (d[d.metric.isin(ALL_METRICS)].assign(ok=lambda x: x.ratio <= 1).groupby("label").ok.sum() / 3).round(1)
    say("mean ratio over the 3 layouts (per-layout values in phaseB_distance.csv):")
    say(piv.round(2).sort_values("n_within(of 9)", ascending=False).to_string())
    # the egos too (what the methods themselves look like, paired with the partners)
    e = m[(m.who == "ego") & (m.group == "R")].copy(); e["label"] = "ego(" + e.ego + ")"
    de = dist_table(h, ceil, e, ["label"], ALL_METRICS, rng)
    de.to_csv(OUT / "phaseB_ego_distance.csv", index=False)
    say("\nRL egos (paired with R) on the same metrics, mean ratio over layouts:")
    say(de.pivot_table(index="label", columns="metric", values="ratio")[ALL_METRICS].round(2).to_string())

    say("\n=== B2. Reactivity metric check (known-reactive: probe_adapt = ComplementAgent) ===")
    rows = []
    for (lab, L), d0 in p.groupby(["label", "layout"]):
        q = d0.dropna(subset=["sw_same", "sw_diff"])
        r = d0.dropna(subset=["react"])
        a = cluster_boot((q.sw_same - q.sw_diff).values, q.unit.values) if len(q) > 3 else (np.nan,) * 3
        b = cluster_boot(r.react.values, r.unit.values) if len(r) > 3 else (np.nan,) * 3
        rows.append(dict(label=lab, layout=L, diff=a[0], diff_lo=a[1], diff_hi=a[2], react=b[0], react_lo=b[1],
                         react_hi=b[2]))
    hx = pd.read_csv(OUT / "human_reactivity.csv")
    for L in hx.layout.unique():
        a = hx[(hx.layout == L) & (hx.test == "sw_same - sw_diff")].iloc[0]
        b = hx[(hx.layout == L) & (hx.test == "comp - comp_null")].iloc[0]
        rows.append(dict(label="HUMAN", layout=L, diff=a["mean"], diff_lo=a.lo, diff_hi=a.hi, react=b["mean"],
                         react_lo=b.lo, react_hi=b.hi))
    rx = pd.DataFrame(rows)
    rx["react_sig"] = (rx.react_lo > 0) | (rx.react_hi < 0)
    rx["diff_sig"] = (rx.diff_lo > 0) | (rx.diff_hi < 0)
    rx.to_csv(OUT / "reactivity_check.csv", index=False)
    say("sw_same - sw_diff (>0: switches away when partner is on my side) and react = comp - comp_null")
    say(rx.round(3).to_string(index=False))

    say("\n=== B3. HSP bias reward weights of R agents vs behaviour ===")
    import re
    from partner_likeness import r_pool
    rows = []
    for L in p.layout.unique():
        R = r_pool(L)
        for name, spec in R.items():
            seed = int(re.search(r"hsp(\d+)_", spec["actor"]).group(1))
            w = bias_weights(seed)
            d0 = p[(p.layout == L) & (p.partner == name)]
            rows.append(dict(layout=L, partner=name, hsp_seed=seed, w_onion=w["pickup_onion_from_O"],
                             w_dish=w["pickup_dish_from_D"], w_delivery=w["delivery"], w_stay=w["STAY"],
                             w_sparse=w["sparse_reward"], onion_share=d0.onion_share.mean(), SI=d0.SI.mean(),
                             SR=d0.SR.mean(), n_ev=d0.n_ev.mean(), idle=d0.idle.mean(), soups=d0.soups.mean(), reward=d0.reward.mean()))
    bw = pd.DataFrame(rows)
    bw.to_csv(OUT / "bias_weights_behavior.csv", index=False)
    say(bw.round(2).to_string(index=False))
    bw["w_od"] = bw.w_onion - bw.w_dish
    r, pv = stats.spearmanr(bw.w_od, bw.onion_share, nan_policy="omit")
    say(f"Spearman(w_onion - w_dish, onion_share) over 60 R agents = {r:.2f} (p = {pv:.3g})")
    for col in ("w_stay",):
        r2, p2 = stats.spearmanr(bw[col], bw.idle, nan_policy="omit")
        say(f"Spearman(w_stay, idle) = {r2:.2f} (p = {p2:.3g})")
    # bsw_pair: the most onion-leaning and most dish-leaning R agent per layout (that still delivers soups)
    pairs = {}
    for L, d0 in bw.groupby("layout"):
        d0 = d0.dropna(subset=["onion_share", "SI"])
        d0 = d0[(d0.n_ev >= 8) & (d0.soups >= 2.5)]  # members must be active and competent
        pairs[L] = [d0.loc[d0.onion_share.idxmax(), "partner"], d0.loc[d0.onion_share.idxmin(), "partner"]]
        say(f"bsw_pair {L}: {pairs[L]}  onion_share {d0.onion_share.max():.2f} / {d0.onion_share.min():.2f}")
    json.dump(pairs, open(OUT / "bsw_pairs.json", "w"), indent=1)


# ------------------------------------------------------------------ H
def part_h():
    """Human role spells in steps. Spell = maximal run of same-side events; duration = time from the
    first event of a spell to the first event of the next one (completed spells only)."""
    say("\n=== H. Human role-spell durations (is a memoryless hazard a reasonable model?) ===")
    hh = pd.read_csv(HH)
    hh = hh[hh.layout_name.isin(LAYOUT_MAP) & hh.player_0_is_human & hh.player_1_is_human]
    rows = []
    for (lname, trial), d in hh.groupby(["layout_name", "trial_id"]):
        d = d.sort_values("cur_gameloop")
        grid = [r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d["layout"].iloc[0])]
        evs = human_events(d, grid)
        for i in range(2):
            mine = [(t, e in ONION) for t, j, e in evs if j == i]
            starts = [mine[0]] if mine else []
            for a, b in zip(mine, mine[1:]):
                if a[1] != b[1]:
                    starts.append(b)
            for a, b in zip(starts, starts[1:]):
                rows.append(dict(layout=LAYOUT_MAP[lname], unit=f"h{trial}", player=i, dur=b[0] - a[0],
                                 side="onion" if a[1] else "dish", n_steps=len(d)))
    sp = pd.DataFrame(rows)
    sp.to_csv(OUT / "human_spells.csv", index=False)
    res = []
    for L, d in sp.groupby("layout"):
        x = d.dur.values
        mu = x.mean()
        ks = stats.kstest(x, "expon", args=(0, mu))
        cv = x.std() / mu  # exponential: CV = 1
        res.append(dict(layout=L, n_spells=len(x), mean_steps=mu, median_steps=np.median(x), cv=cv,
                        ks_D=ks.statistic, ks_p=ks.pvalue, hazard_per_step=1 / mu))
        for side, dd in d.groupby("side"):
            res[-1][f"mean_{side}"] = dd.dur.mean()
    res = pd.DataFrame(res)
    res.to_csv(OUT / "human_spells_summary.csv", index=False)
    say("spell duration in steps (exponential => CV = 1, KS p large); hazard_per_step = 1 / mean")
    say(res.round(3).to_string(index=False))


# ------------------------------------------------------------------ C
def isotonic(y, w):
    """Weighted non-decreasing least-squares fit (pool-adjacent-violators)."""
    blocks = [[float(v), float(ww), 1] for v, ww in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * k for v, _, k in blocks])


def part_c(h, ceil, rng):
    m = load_metrics("C")
    p = m[m.who == "partner"].copy()
    say("\n=== C. BiasSwitch partner: hazard sweep (calibration egos, seed 1-2) ===")
    d = dist_table(h, ceil, p, ["group", "hazard"], ALL_METRICS, rng)
    d.to_csv(OUT / "hazard_sweep.csv", index=False)
    piv = d[d.metric == "SR"].pivot_table(index=["layout", "group"], columns="hazard", values="mean")
    say("partner SR (mean) by hazard; human SR:",
        {L: round(h[h.layout == L].SR.mean(), 3) for L in h.layout.unique()})
    say(piv.round(3).to_string())
    say("ratio on SR:")
    say(d[d.metric == "SR"].pivot_table(index=["layout", "group"], columns="hazard", values="ratio").round(2).to_string())
    sw = p.groupby(["layout", "group", "hazard"]).agg(n_switch=("n_switch", "mean"), reward=("reward", "mean"))
    say("realised member switches per episode and team reward:")
    say(sw.unstack("hazard").round(1).to_string())
    # choose h on a smoothed curve: isotonic (non-decreasing in h) fit of mean SR, then the h whose
    # fitted SR is closest to the human mean SR (raw argmin over a noisy grid would pick noise)
    chosen = {}
    for (L, g), dd in p.dropna(subset=["SR"]).groupby(["layout", "group"]):
        hs = np.array(sorted(dd.hazard.unique()))
        mu = dd.groupby("hazard").SR.mean().reindex(hs).values
        n = dd.groupby("hazard").SR.size().reindex(hs).values
        fit = isotonic(mu, n)
        target = h[h.layout == L].SR.mean()
        chosen.setdefault(L, {})[g] = float(hs[np.argmin(np.abs(fit - target))])
        say(f"  {L} {g}: isotonic SR fit {dict(zip(hs.tolist(), fit.round(3).tolist()))}  human {target:.3f}")
    say("SR-calibrated hazard:", chosen)
    json.dump(chosen, open(OUT / "bsw_hazard.json", "w"), indent=1)


# ------------------------------------------------------------------ V
def part_v(h, ceil, rng):
    m = derive(load_metrics("V"))
    p = m[m.who == "partner"].copy()
    p["label"] = p.group + "(h=" + p.hazard.astype(str) + ")"
    say("\n=== V. Validation: calibrated BiasSwitch partners, held-out egos (seed 3-4), fresh episodes ===")
    d = dist_table(h, ceil, p, ["label"], TAB_METRICS, rng)
    d["label"] = d.label.str.replace(r"\(h=.*\)", "", regex=True)
    b = pd.read_csv(OUT / "phaseB_distance.csv")
    b = b[b.label.isin(["R", "RL agent", "fluid_q0.45", "fluid_q0.1", "probe_adapt"])]
    allv = pd.concat([d, b], ignore_index=True)
    allv["pass"] = allv.ratio <= 1
    allv.to_csv(OUT / "validation.csv", index=False)
    for L in sorted(allv.layout.unique()):
        say(f"\n[{L}] ratio = distance to humans / ceiling p95  (SR = calibration, others = validation)")
        piv = allv[allv.layout == L].pivot_table(index="label", columns="metric", values="ratio")[TAB_METRICS]
        piv["#val pass(of 8)"] = (piv[VAL_METRICS] <= 1).sum(axis=1)
        say(piv.round(2).sort_values("#val pass(of 8)", ascending=False).to_string())
    tot = allv[allv.metric.isin(VAL_METRICS)].groupby("label")["pass"].agg(["sum", "count"])
    say("\nvalidation metrics within the human noise ceiling, all layouts:")
    say(tot.sort_values("sum", ascending=False).to_string())
    pr = p.groupby(["layout", "group"]).agg(reward=("reward", "mean"), n_switch=("n_switch", "mean"), SR=("SR", "mean"))
    say("\nvalidation episodes: team reward, realised switches, SR")
    say(pr.round(2).to_string())


def main():
    """python likeness_analyze.py [B H C V]   (default: all parts whose input exists)"""
    import sys
    parts = sys.argv[1:] or ["B", "H", "C", "V"]
    rng = np.random.default_rng(0)
    h, ceil = human()
    if "B" in parts and (ROOT / "results/likeness_B.csv").exists(): part_b(h, ceil, rng)
    if "H" in parts: part_h()
    if "C" in parts and (ROOT / "results/likeness_C.csv").exists(): part_c(h, ceil, rng)
    if "V" in parts and (ROOT / "results/likeness_V.csv").exists(): part_v(h, ceil, rng)
    log = OUT / f"likeness_analyze_log_{''.join(parts)}.txt"
    log.write_text("\n".join(LOG))


if __name__ == "__main__":
    main()
