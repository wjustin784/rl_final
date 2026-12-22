"""S2 的補充數字(簡報第 2–4 頁和講稿用),全部從原始紀錄重算。寫出 results/tables/s2_facts.csv。

switch_rate   真人:相鄰兩個 50 步,主要工作換邊的比例
role_changes  一個人 400 步內,看得見的換工作次數(洋蔥邊 <-> 送餐邊)
member_swaps  S2 隊友一局內部換了幾次成員
score_gap     12/15 排名對局裡兩個方法的分數差,95% bootstrap(每次重抽 checkpoint,兩個方法用同一批 repeat)
"""
import ast, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); X = os.path.dirname(HERE); sys.path.insert(0, X); sys.dont_write_bytecode = True
import human_roles as H
MAPS = ["random1", "random3", "unident_s"]; out = []
def add(what, group, item, mean, lo=np.nan, hi=np.nan): out.append(dict(what=what, group=group, item=item, mean=mean, lo=lo, hi=hi))
def changes(sides): return sum(a != b for a, b in zip(sides, sides[1:]))

# people
for l, v in pd.read_csv(X + "/results/s2_20261214/human_metrics.csv").groupby("layout").SR.mean().items(): add("switch_rate", "human", l, v)
hh = pd.read_csv(H.HH)
for name, l in H.LAYOUT_MAP.items():
    d = hh[hh.layout_name == name]; grid = d.layout.iloc[0]; grid = ast.literal_eval(grid) if grid.strip().startswith("[") else grid.split("\n"); n = []
    for _, g in d.groupby("trial_id"):
        ev = H.human_events(g.sort_values("cur_gameloop"), grid)
        for s in range(len(g) // 400):
            for p in (0, 1):
                side = [e in H.ONION for t, i, e in ev if i == p and s * 400 <= t < (s + 1) * 400]
                if side: n.append(changes(side))
    add("role_changes", "human", l, np.mean(n))

# partners: the validation games (the 96 random1 Stochastic rows were replaced by the recovery file, see results/step4_20261214/README.md)
v = pd.read_csv(X + "/results/s2_20261214/validate.csv"); v = pd.concat([v[~((v.layout == "random1") & (v.group == "Stochastic"))], pd.read_csv(X + "/results/s2_20261214/validate_recovery.csv")])
def partner(e):
    side = [n in H.ONION for _, who, n in json.loads(e) if who == 1]; return changes(side) if side else np.nan
v["role"] = v.events.map(partner)
for (g, l), q in v.groupby(["group", "layout"]):
    add("role_changes", g, l, q.role.mean())
    if g != "R": add("member_swaps", g, l, q.switches.map(lambda s: len(json.loads(s)) - 1).mean())

# score differences between two methods, 12/15 ranking games
e = pd.read_csv(X + "/results/analysis/filtered_20261215/ranking/episodes.csv"); rng = np.random.default_rng(11)
def cube(pool, m, l): return e[(e.pool == pool) & (e.method == m) & (e.layout == l)].set_index(["ego_seed", "ego_pos", "rep"]).reward.unstack("rep").to_numpy().reshape(5, 2, 20)
for pool in ("R", "Stochastic", "Reactive"):
    for b in ("mep", "fcp"):
        A, B = [[cube(pool, m, l) for l in MAPS] for m in ("e3t", b)]; o = np.zeros(5000)
        for i in range(len(o)):
            for x, y in zip(A, B): r = rng.integers(0, 20, 20); o[i] += (x[rng.integers(0, 5, 5)][:, :, r].mean() - y[rng.integers(0, 5, 5)][:, :, r].mean()) / 3
        add("score_gap", pool, "e3t-" + b, np.mean([x.mean() - y.mean() for x, y in zip(A, B)]), *np.percentile(o, [2.5, 97.5]))
d = pd.DataFrame(out); d.round(4).to_csv(HERE + "/results/tables/s2_facts.csv", index=False); print(d.round(3).to_string())
