"""Step 1 of S2_PLAN: how strongly do players divide labour (onion side vs dish side)?

Same event definitions for humans (Carroll et al. 2019 human-human trials, re-derived
from state transitions) and for agents (event counts already in results/pilot_v1.csv).

  onion-side events = pickup_onion_from_O + PLACEMENT_IN_POT
  dish-side events  = pickup_dish_from_D  + SOUP_PICKUP + delivery
  s  = onion / (onion + dish)          per player per 400-step segment
  SI = |2s - 1|                        player specialisation (0 = does both, 1 = one side only)
  D  = |s_p0 - s_p1|                   team differentiation (0 = same mix, 1 = full split)

Humans only (agents have no per-step logs yet): role persistence = fraction of
50-step windows whose dominant side differs from the previous labelled window.

Usage: python human_roles.py   (reads external/human_data/hh2019.csv, results/pilot_v1.csv)
"""
import ast, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).parent
HH = ROOT / "external/human_data/hh2019.csv"
if not HH.exists():  # repo ships a gzipped copy (pandas reads .gz directly)
    HH = ROOT / "data/hh2019.csv.gz"
PILOT = ROOT / "results/pilot_v1.csv"
OUT = ROOT / "results/analysis/s2_roles"
LAYOUT_MAP = {"coordination_ring": "random1", "random3": "random3", "asymmetric_advantages": "unident_s"}
SEG, WIN, MIN_EV = 400, 50, 4
ONION = ["pickup_onion_from_O", "PLACEMENT_IN_POT"]
DISH = ["pickup_dish_from_D", "SOUP_PICKUP", "delivery"]


# ---------------------------------------------------------------- humans
def held(p):
    o = p.get("held_object")
    return None if o is None else o["name"]


def human_events(df_trial, grid):
    """Per-step list of (player, event) from consecutive state pairs."""
    states = [json.loads(s) for s in df_trial["state"]]
    out = []
    for t in range(1, len(states)):
        for i in range(2):
            a, b = states[t - 1]["players"][i], states[t]["players"][i]
            h0, h1 = held(a), held(b)
            if h0 == h1:
                continue
            x, y = b["position"]; dx, dy = b["orientation"]
            tile = grid[y + dy][x + dx]
            ev = None
            if h0 is None and h1 == "onion" and tile == "O": ev = "pickup_onion_from_O"
            elif h0 == "onion" and h1 is None and tile == "P": ev = "PLACEMENT_IN_POT"
            elif h0 is None and h1 == "dish" and tile == "D": ev = "pickup_dish_from_D"
            elif h0 == "dish" and h1 == "soup" and tile == "P": ev = "SOUP_PICKUP"
            elif h0 == "soup" and h1 is None and tile == "S": ev = "delivery"
            if ev: out.append((t, i, ev))
    return out


def human_table():
    hh = pd.read_csv(HH)
    hh = hh[hh.layout_name.isin(LAYOUT_MAP) & hh.player_0_is_human & hh.player_1_is_human]
    rows, persist, checks = [], [], []
    for (lname, trial), d in hh.groupby(["layout_name", "trial_id"]):
        d = d.sort_values("cur_gameloop")
        grid = [r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d["layout"].iloc[0])]
        evs = human_events(d, grid)
        n = len(d)
        # sanity: every scoring step should be one detected delivery (2019 data: 5 pts/soup)
        checks.append((lname, trial, sum(e == "delivery" for _, _, e in evs), int((d["reward"] > 0).sum())))
        for k in range(n // SEG + (n % SEG >= SEG // 2)):
            lo, hi = k * SEG, (k + 1) * SEG
            seg = [(t, i, e) for t, i, e in evs if lo <= t < hi]
            for i in range(2):
                on = sum(e in ONION for t, j, e in seg if j == i)
                di = sum(e in DISH for t, j, e in seg if j == i)
                rows.append(dict(group="Human", layout=LAYOUT_MAP[lname], unit=f"h{trial}", seg=k, player=i, onion=on, dish=di))
                labels = []
                for w in range(lo, hi, WIN):
                    o = sum(e in ONION for t, j, e in seg if j == i and w <= t < w + WIN)
                    s = sum(e in DISH for t, j, e in seg if j == i and w <= t < w + WIN)
                    if o != s: labels.append(o > s)
                if len(labels) >= 3:
                    persist.append(dict(layout=LAYOUT_MAP[lname], unit=f"h{trial}", switch_rate=np.mean(np.diff(labels) != 0)))
    return pd.DataFrame(rows), pd.DataFrame(persist), pd.DataFrame(checks, columns=["layout", "trial", "deliveries", "scoring_steps"])


# ---------------------------------------------------------------- agents
def side(df, who):
    on = sum(df[f"{who}_{e}"] for e in ONION)
    di = sum(df[f"{who}_{e}"] for e in DISH)
    return on, di


def agent_table():
    p = pd.read_csv(PILOT)
    rows = []
    def add(sub, group, unit_col, who_a, who_b):
        oa, da = side(sub, who_a); ob, db = side(sub, who_b)
        for (u, la), o1, d1, o2, d2 in zip(zip(unit_col, sub.layout), oa, da, ob, db):
            rows.append(dict(group=group, layout=la, unit=u, onion=o1, dish=d1, onion_b=o2, dish_b=d2))
    # R partners (their own role), paired with whichever ego they met
    r = p[p.pool == "R"]
    add(r, "R (HSP bias)", r.partner_id, "partner", "ego")
    # RL egos in self-play (both seats are the same policy)
    s = p[p.pool == "SELF"]
    add(s, "RL self-play", s.ego_method, "ego", "partner")
    # our S2 bots (scripted)
    b = p[p.pool.isin(["S2_conv", "S2_role"])]
    add(b, "S2 bots (pilot)", b.partner_id, "partner", "ego")
    return pd.DataFrame(rows)


def metrics(df):
    tot = df.onion + df.dish
    df = df[tot >= MIN_EV].copy()
    df["s"] = df.onion / (df.onion + df.dish)
    df["SI"] = (2 * df.s - 1).abs()
    return df


def cluster_boot(x, units, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(x).groupby(np.asarray(units))
    means, sizes = g.mean().values, g.size().values
    k = len(means)
    bs = [np.average(means[i], weights=sizes[i]) for i in (rng.integers(0, k, k) for _ in range(B))]
    return np.mean(x), *np.percentile(bs, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h, persist, checks = human_table()
    checks["ok"] = checks.deliveries == checks.scoring_steps
    print(f"[check] detected deliveries == scoring steps in {checks.ok.mean():.0%} of {len(checks)} trials")
    a = agent_table()

    # player-level SI
    hp = metrics(h)
    ap = metrics(a)
    allp = pd.concat([hp[["group", "layout", "unit", "SI", "s"]], ap[["group", "layout", "unit", "SI", "s"]]])
    allp.to_csv(OUT / "player_si.csv", index=False)

    # team-level D
    hw = h.pivot_table(index=["layout", "unit", "seg"], columns="player", values=["onion", "dish"]).dropna()
    ht = pd.DataFrame({"layout": hw.index.get_level_values(0), "unit": hw.index.get_level_values(1),
                       "on0": hw["onion"][0].values, "di0": hw["dish"][0].values,
                       "on1": hw["onion"][1].values, "di1": hw["dish"][1].values, "group": "Human"})
    at = a.rename(columns={"onion": "on0", "dish": "di0", "onion_b": "on1", "dish_b": "di1"})
    team = pd.concat([ht, at[["layout", "unit", "on0", "di0", "on1", "di1", "group"]]])
    team = team[(team.on0 + team.di0 >= MIN_EV) & (team.on1 + team.di1 >= MIN_EV)].copy()
    team["D"] = (team.on0 / (team.on0 + team.di0) - team.on1 / (team.on1 + team.di1)).abs()
    team.to_csv(OUT / "team_d.csv", index=False)

    summ = []
    for (g, la), d in allp.groupby(["group", "layout"]):
        m, lo, hi = cluster_boot(d.SI.values, d.unit.values)
        summ.append(dict(layout=la, group=g, metric="SI", n=len(d), units=d.unit.nunique(), mean=m, lo=lo, hi=hi,
                         frac_SI_ge_0_8=(d.SI >= 0.8).mean()))
    for (g, la), d in team.groupby(["group", "layout"]):
        m, lo, hi = cluster_boot(d.D.values, d.unit.values)
        summ.append(dict(layout=la, group=g, metric="D", n=len(d), units=d.unit.nunique(), mean=m, lo=lo, hi=hi,
                         frac_SI_ge_0_8=np.nan))
    summ = pd.DataFrame(summ).sort_values(["metric", "layout", "group"])
    summ.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 160)
    print(summ.round(3).to_string(index=False))
    print("\n[human persistence] switch rate between 50-step windows")
    print(persist.groupby("layout").switch_rate.describe().round(3))
    persist.to_csv(OUT / "human_persistence.csv", index=False)


if __name__ == "__main__":
    main()
