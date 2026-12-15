"""Phase A of the S2 partner-validation plan: human-likeness metric suite + noise ceiling.

No ego experiments here. Only human data (Carroll et al. 2019 human-human trials),
plus a discriminability check against R using the two metrics already measured for agents.

Per player per 400-step segment:
  division  SI          |2s-1|, s = onion-side / all role events            (validation)
            SR          fraction of consecutive labelled 50-step windows    (CALIBRATION)
                        whose dominant side changes
            dwell       mean number of consecutive same-side events (spell)  (validation)
  reaction  comp        P(my event side != partner's latest side in last 50 steps)
            comp_null   same, with the partner's event times circularly shifted by half a segment
            react       comp - comp_null  (>0: I complement what the partner is doing now)
            sw_same     P(I switch side at this event | partner's recent side == my previous side)
            sw_diff     P(I switch side at this event | partner's recent side != my previous side)
  low-level idle        fraction of steps with the stay action
            interact    fraction of steps with interact
            soups       team deliveries in the segment

Noise ceiling: split human trials into two random halves (B times); per metric, the
Wasserstein distance between the halves' per-player distributions. A partner is
"indistinguishable from humans" on a metric when its distance to humans (subsampled to
the same size) lies within the ceiling's 95th percentile.

Usage: conda run -n zsceval python human_likeness.py
"""
import ast, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance

from human_roles import HH, LAYOUT_MAP, ONION, DISH, SEG, WIN, MIN_EV, human_events, cluster_boot

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_likeness"
REACT_WIN = 50
B = 500
METRICS = {  # name -> role in the plan
    "SI": "validation", "SR": "calibration", "dwell": "validation",
    "react": "validation", "sw_same": "validation", "sw_diff": "validation",
    "idle": "validation", "interact": "validation", "soups": "validation",
}


def side_of(e):
    return "O" if e in ONION else "D"


def latest_side(evs, t, lo):
    """Side of the most recent event in evs (list of (t, side)) within (t-REACT_WIN, t)."""
    best = None
    for tt, s in evs:
        if t - REACT_WIN < tt < t and tt >= lo:
            best = s
    return best


def switch_rate(mine, lo, hi):
    # SR on 50-step windows (same definition as human_roles.py / switch_rate.py)
    labels = []
    for w in range(lo, hi, WIN):
        o = sum(s == "O" for t, s in mine if w <= t < w + WIN)
        d = sum(s == "D" for t, s in mine if w <= t < w + WIN)
        if o != d: labels.append(o > d)
    return np.mean(np.diff(labels) != 0) if len(labels) >= 3 else np.nan


def seg_metrics(seg_ev, actions, lo, hi, i):
    mine = [(t, side_of(e)) for t, j, e in seg_ev if j == i]
    other = [(t, side_of(e)) for t, j, e in seg_ev if j != i]
    r = dict(n_ev=len(mine))
    on = sum(s == "O" for _, s in mine)
    r["SI"] = abs(2 * on / len(mine) - 1) if len(mine) >= MIN_EV else np.nan
    r["SR"] = switch_rate(mine, lo, hi)
    # dwell: mean spell length in events
    if len(mine) >= MIN_EV:
        spells, cur = [], 1
        for a, b in zip(mine, mine[1:]):
            if a[1] == b[1]: cur += 1
            else: spells.append(cur); cur = 1
        spells.append(cur)
        r["dwell"] = np.mean(spells)
    else:
        r["dwell"] = np.nan
    # reaction
    L = hi - lo
    shifted = [(lo + (t - lo + L // 2) % L, s) for t, s in other]
    shifted.sort()
    comp, comp0, same, diff = [], [], [], []
    for k, (t, s) in enumerate(mine):
        ps = latest_side(other, t, lo)
        if ps is not None:
            comp.append(s != ps)
            if k > 0:
                prev = mine[k - 1][1]
                (same if ps == prev else diff).append(s != prev)
        p0 = latest_side(shifted, t, lo)
        if p0 is not None:
            comp0.append(s != p0)
    ok = len(comp) >= MIN_EV and len(comp0) >= MIN_EV
    r["comp"] = np.mean(comp) if ok else np.nan
    r["comp_null"] = np.mean(comp0) if ok else np.nan
    r["react"] = r["comp"] - r["comp_null"] if ok else np.nan
    r["sw_same"] = np.mean(same) if len(same) >= 3 else np.nan
    r["sw_diff"] = np.mean(diff) if len(diff) >= 3 else np.nan
    # low level
    acts = actions[lo:hi]
    r["idle"] = np.mean([a[i] == [0, 0] for a in acts])
    r["interact"] = np.mean([isinstance(a[i], str) for a in acts])
    r["soups"] = sum(e == "delivery" for _, _, e in seg_ev)
    return r


def human_metrics(*, full_segments_only=False):
    hh = pd.read_csv(HH)
    hh = hh[hh.layout_name.isin(LAYOUT_MAP) & hh.player_0_is_human & hh.player_1_is_human]
    rows = []
    for (lname, trial), d in hh.groupby(["layout_name", "trial_id"]):
        d = d.sort_values("cur_gameloop")
        grid = [r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d["layout"].iloc[0])]
        evs = human_events(d, grid)
        actions = [json.loads(a.replace("'", '"')) for a in d.joint_action]
        n = len(d)
        segment_count = n // SEG
        if not full_segments_only and n % SEG >= SEG // 2:
            segment_count += 1
        for k in range(segment_count):
            lo, hi = k * SEG, min((k + 1) * SEG, n)
            seg = [(t, i, e) for t, i, e in evs if lo <= t < hi]
            for i in range(2):
                rows.append(dict(layout=LAYOUT_MAP[lname], unit=f"h{trial}", seg=k, player=i,
                                 **seg_metrics(seg, actions, lo, hi, i)))
    return pd.DataFrame(rows)


def noise_ceiling(h, metric, rng):
    """Distances between random half-splits of human trials."""
    out = {}
    for la, d in h.groupby("layout"):
        d = d.dropna(subset=[metric])
        units = d.unit.unique()
        ds = []
        for _ in range(B):
            a = set(rng.choice(units, len(units) // 2, replace=False))
            x, y = d[d.unit.isin(a)][metric].values, d[~d.unit.isin(a)][metric].values
            if len(x) and len(y): ds.append(wasserstein_distance(x, y))
        out[la] = (np.median(ds), np.percentile(ds, 95), len(d) // 2)
    return out


def dist_to_human(h, other, metric, n_half, rng):
    """Half of the humans vs an equally sized subsample of `other` (by unit), median over B."""
    hd = h.dropna(subset=[metric]); od = other.dropna(subset=[metric])
    hu = hd.unit.unique(); ou = od.unit.unique()
    ds = []
    for _ in range(B):
        a = set(rng.choice(hu, len(hu) // 2, replace=False))
        x = hd[hd.unit.isin(a)][metric].values
        y = od[metric].values[rng.integers(0, len(od), len(x))]
        ds.append(wasserstein_distance(x, y))
    return np.median(ds)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    h = human_metrics()
    h.to_csv(OUT / "human_metrics.csv", index=False)
    pd.set_option("display.width", 200)

    # 1. human profile per layout (trial-clustered CI)
    prof = []
    for la, d in h.groupby("layout"):
        for m in list(METRICS) + ["comp", "comp_null"]:
            x = d.dropna(subset=[m])
            mean, lo, hi = cluster_boot(x[m].values, x.unit.values)
            prof.append(dict(layout=la, metric=m, role=METRICS.get(m, "detail"), n=len(x), mean=mean, lo=lo, hi=hi))
    prof = pd.DataFrame(prof)
    prof.to_csv(OUT / "human_profile.csv", index=False)
    print("[human profile] mean (95% CI, trial-clustered)")
    print(prof.round(3).to_string(index=False))

    # 2. is human switching reactive? sw_same vs sw_diff paired within player-segment
    print("\n[reactivity] paired difference sw_same - sw_diff, and react = comp - comp_null")
    rx = []
    for la, d in h.groupby("layout"):
        p = d.dropna(subset=["sw_same", "sw_diff"])
        m, lo, hi = cluster_boot((p.sw_same - p.sw_diff).values, p.unit.values)
        rx.append(dict(layout=la, test="sw_same - sw_diff", n=len(p), mean=m, lo=lo, hi=hi))
        q = d.dropna(subset=["react"])
        m, lo, hi = cluster_boot(q.react.values, q.unit.values)
        rx.append(dict(layout=la, test="comp - comp_null", n=len(q), mean=m, lo=lo, hi=hi))
    rx = pd.DataFrame(rx); rx["excludes_0"] = (rx.lo > 0) | (rx.hi < 0)
    rx.to_csv(OUT / "human_reactivity.csv", index=False)
    print(rx.round(3).to_string(index=False))

    # 3. noise ceiling for every metric
    ceil = []
    for m in METRICS:
        for la, (med, p95, nh) in noise_ceiling(h, m, rng).items():
            ceil.append(dict(layout=la, metric=m, role=METRICS[m], ceiling_median=med, ceiling_p95=p95, n_half=nh))
    ceil = pd.DataFrame(ceil)

    # 4. discriminability check: R vs humans on the two metrics agents already have
    si = pd.read_csv(ROOT / "results/analysis/s2_roles/player_si.csv")
    sr = pd.read_csv(ROOT / "results/analysis/s2_roles/switch_rate_per_player.csv").rename(columns={"switch_rate": "SR"})
    chk = []
    for m, src in (("SI", si), ("SR", sr)):
        for g in ("R (HSP bias)", "RL self-play"):
            for la in h.layout.unique():
                o = src[(src.group == g) & (src.layout == la)]
                if not len(o): continue
                c = ceil[(ceil.layout == la) & (ceil.metric == m)].iloc[0]
                dd = dist_to_human(h[h.layout == la], o, m, c.n_half, rng)
                chk.append(dict(layout=la, metric=m, group=g, dist=dd, ceiling_p95=c.ceiling_p95,
                                ratio=dd / c.ceiling_p95, within_ceiling=dd <= c.ceiling_p95))
    chk = pd.DataFrame(chk)
    ceil.to_csv(OUT / "noise_ceiling.csv", index=False)
    chk.to_csv(OUT / "discriminability_check.csv", index=False)
    print("\n[noise ceiling] Wasserstein distance between two random halves of human trials")
    print(ceil.round(3).to_string(index=False))
    print("\n[discriminability] distance to humans vs ceiling (ratio > 1 = distinguishable from humans)")
    print(chk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
