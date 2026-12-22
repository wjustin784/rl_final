"""Post-hoc, report only: what happened in the 5 excluded games, and what changes if they are kept."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import contrast, pair_weights, unit_table, LAYOUTS
from s3.replay import load_games
from s3.split import EXPECTED_EXCLUDED as EX
from s3.steplog import EV, STAY
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
rows, det, sub = [], [], []
for meta, log in load_games():
    out = (meta["lname"], meta["trial"]) in EX
    for i in (0, 1):
        a = log.act[:, i]; st = a == STAY
        ev = {k: int((log.ev[:, i] == EV[k]).sum()) for k in ("pickup_onion_from_O", "PLACEMENT_IN_POT", "pickup_dish_from_D", "SOUP_PICKUP", "delivery")}
        rows.append(dict(layout=meta["layout"], trial=meta["trial"], pid=meta["pid"][i], mate=meta["pid"][1 - i], steps=log.T, stay=st.mean(), not_stay=int((~st).sum()), out=out,
                         thirds="/".join(f"{x.mean():.2f}" for x in np.array_split(st, 3)), last_move=int(np.nonzero(~st)[0].max()) if (~st).any() else -1,
                         first_move=int(np.nonzero(~st)[0].min()) if (~st).any() else -1, **ev))
        for r in M.subtasks(log, i):
            if r["std"] and r["kept"]:
                sub.append(dict(layout=meta["layout"], trial=meta["trial"], pair=tuple(sorted(meta["pid"])), pid=meta["pid"][i], out=out, **r))
g = pd.DataFrame(rows); s = pd.DataFrame(sub)
print("== the 5 games, both players"); print(g[g.out].round(3).to_string(index=False))
p = sorted(set(g[g.out & (g.stay > .9)].pid)); print("\n== every game of the players with STAY > 0.9:", p); print(g[g.pid.isin(p)][["pid", "mate", "layout", "trial", "stay", "delivery", "PLACEMENT_IN_POT", "out"]].round(3).to_string(index=False))
k = g[~g.out].stay.sort_values(); print("\nkept: highest STAY", k.tail(6).round(3).tolist(), "median", round(k.median(), 3), "| excluded players' STAY", sorted(g[g.out & (g.stay > .9)].stay.round(3)))
soups = g.groupby(["layout", "trial", "out"]).delivery.sum().reset_index()
print("\nsoups per game, kept games:", soups[~soups.out].groupby("layout").delivery.describe()[["min", "25%", "50%", "max"]].to_string())
cols = ["log_LT", "log_LM", "log_e", "log_m"]
for name, d in (("5 games excluded (as decided)", s[~s.out]), ("all 55 games kept", s)):
    u = unit_table(d); o = contrast(u, cols, np.ones((1, len(u)))); b = contrast(u, cols, pair_weights(u, sorted(u.pair.unique()), 5000, np.random.default_rng(3)))
    print(f"\n{name}: units {u.groupby('layout').size().to_dict()}, pairs {u.pair.nunique()}")
    for c in cols:
        lo, hi = np.nanpercentile(b[c][:, -1], [2.5, 97.5]); print(f"   {c[4:]:3s} weak/strong {np.exp(o[c][0, -1]):.3f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]  per map {np.exp(o[c][0, :3]).round(2).tolist()}")
u = unit_table(s); n = s.groupby(["layout", "trial", "pid"]).size()
print("\nstandard subtasks of each player in the 5 games:"); print(g[g.out].assign(std=[int(n.get((r.layout, r.trial, r.pid), 0)) for r in g[g.out].itertuples()])[["layout", "trial", "pid", "stay", "std"]].round(2).to_string(index=False))
