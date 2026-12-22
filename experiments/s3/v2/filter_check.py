"""Post-hoc, report only: judgement A with the team's 2026-12-15 rule (drop a 400-step segment when either player records STAY on every step).

  python -W ignore -m s3.v2.filter_check
"""
import json
import numpy as np, pandas as pd
from s3.replay import MAP, games, load_hh
from s3.v2 import validate as V
from s3.v2.pool import names
seg, game = V.human_table(); print("segments per map:", seg.groupby("layout").size().to_dict(), "| seg values", sorted(seg.seg.unique()), "| layouts", MAP)
drop, n = set(), 0
for lname, trial, d in (g for g in games(load_hh()) if g[0] in MAP):
    ja = [json.loads(a.replace("'", '"')) for a in d.joint_action]
    for k in range(len(ja) // 400):
        n += 1; part = ja[400 * k:400 * (k + 1)]
        if min(sum(a[i] != [0, 0] for a in part) for i in (0, 1)) == 0: drop.add((MAP[lname], trial, k))
print(f"{n} complete segments, {len(drop)} dropped:", pd.Series([x[0] for x in drop]).value_counts().to_dict())
keep = seg[[(l, t, s) not in drop and s < 3 for l, t, s in zip(seg.layout, seg.trial, seg.seg)]]
d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); own, nine = list(dict.fromkeys(names())), names()
v2 = V.agent_table(d[d.partner.isin(own)], own[-1]); bias = V.agent_table(d[d.partner.str.startswith("bias") | (d.partner == V.PLAIN)], V.PLAIN); bias = bias[bias.partner != V.PLAIN]; bias = bias.assign(unit=np.arange(len(bias)))
for name, h in (("as locked", seg), ("with the team's filter", keep)):
    for who, p in (("S3", V.pick(v2, nine)), ("R", bias)):
        r = V.ruler(h, p); V.show(f"{who}, {name} ({len(h)} human rows)", r); print("cells passed:", int(r.ok.sum()))
