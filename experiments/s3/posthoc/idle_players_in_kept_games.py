"""Post-hoc, report only: do the kept games hold players who do (almost) nothing, and what if those games go too?"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import contrast, pair_weights, unit_table
from s3.replay import load_games
from s3.split import EXPECTED_EXCLUDED as EX, load_split
from s3.steplog import EV, STAY
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 200)
TASK = ("pickup_onion_from_O", "PLACEMENT_IN_POT", "pickup_dish_from_D", "SOUP_PICKUP", "delivery")
rows, sub = [], []
for meta, log in load_games():
    out = (meta["lname"], meta["trial"]) in EX
    for i in (0, 1):
        n = int(np.isin(log.ev[:, i], [EV[k] for k in TASK]).sum()); lab = M.subtasks(log, i)
        rows.append(dict(layout=meta["layout"], trial=meta["trial"], pid=meta["pid"][i], mate=meta["pid"][1 - i], stay=(log.act[:, i] == STAY).mean(), task_events=n,
                         std=sum(r["std"] and r["kept"] for r in lab), placed=int((log.ev[:, i] == EV["PLACEMENT_IN_POT"]).sum()), deliver=int((log.ev[:, i] == EV["delivery"]).sum()),
                         team_soups=log.reward // 20, out=out))
        sub += [dict(layout=meta["layout"], trial=meta["trial"], pair=tuple(sorted(meta["pid"])), pid=meta["pid"][i], out=out, **r) for r in lab if r["std"] and r["kept"]]
g, s = pd.DataFrame(rows), pd.DataFrame(sub); k = g[~g.out]
print("kept player-games with the fewest task events:"); print(k.sort_values("task_events").head(9).round(3).to_string(index=False))
print("\nkept games with the fewest soups:"); print(k.drop_duplicates(["layout", "trial"]).sort_values("team_soups").head(5)[["layout", "trial", "team_soups"]].to_string(index=False))
print("\ntask events: kept median", k.task_events.median(), "| excluded idle players", g[g.out & (g.stay > .9)].task_events.tolist())
bad = {(r.layout, r.trial) for r in k.itertuples() if r.std < 3}
print("kept games where one player has fewer than 3 standard subtasks:", sorted(bad))
cal, val = load_split()
def go(name, d, ps):
    u = unit_table(d); u = u[u.pair.isin(ps)].reset_index(drop=True); c = ["log_m_O", "log_m", "log_LM"]
    o = contrast(u, c, np.ones((1, len(u)))); b = contrast(u, c, pair_weights(u, sorted(u.pair.unique()), 5000, np.random.default_rng(3)))
    print("  ", name, {x[4:]: f"{np.exp(o[x][0, -1]):.2f} [{np.exp(np.nanpercentile(b[x][:, -1], 2.5)):.2f}, {np.exp(np.nanpercentile(b[x][:, -1], 97.5)):.2f}]" for x in c})
keep = s[~s.out]; less = keep[[(a, b) not in bad for a, b in zip(keep.layout, keep.trial)]]
for who, ps in (("calibration", cal), ("validation", val), ("all", set(keep.pair))):
    print(who); go("as decided          ", keep, ps); go("those games also out", less, ps)
