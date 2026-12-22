"""Independent recomputation of the two judgements of version 2, for comparison with validate.py and h3c.py.

Human subtasks are re-derived from the raw human csv (same code as s3/posthoc/indep_check.py, all 55 games); the agent
numbers are read from the raw result files. Nothing is imported from s3/ or human_likeness.py.

  python s3/v2/indep_check.py
"""
import gzip, csv, sys, json, ast, collections, math
csv.field_size_limit(sys.maxsize)
BASE = __import__("os").path.dirname(__import__("os").path.abspath(__file__)) + "/../../"
KEEP = {"coordination_ring": "random1", "random3": "random3", "asymmetric_advantages": "unident_s"}
G = collections.defaultdict(list)
with gzip.open(BASE + "data/hh2019.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        if r["layout_name"] in KEEP and r["player_0_is_human"] == "True" and r["player_1_is_human"] == "True":
            G[(r["layout_name"], int(r["trial_id"]))].append(r)
D = {"N": (0,-1), "S": (0,1), "E": (1,0), "W": (-1,0)}
def bfs(floor, src, dst):
    if src == dst: return 0
    seen, fr, k = {src}, [src], 0
    while fr:
        k += 1; nx = []
        for (x, y, o) in fr:
            for d in D.values():
                p = (x+d[0], y+d[1]); v = (*p, d) if p in floor else (x, y, d)
                if v in seen: continue
                if v == dst: return k
                seen.add(v); nx.append(v)
        fr = nx
units = {}
for (lay, tid), rows in G.items():
    rows.sort(key=lambda r: float(r["cur_gameloop"]))
    grid = [r.replace("1"," ").replace("2"," ") for r in ast.literal_eval(rows[0]["layout"])]
    floor = {(x,y) for y, r in enumerate(grid) for x, c in enumerate(r) if c == " "}
    S = [json.loads(r["state"])["players"] for r in rows]
    A = [ast.literal_eval(r["joint_action"]) for r in rows]
    n = len(rows); nseg = n//400 + (n%400 >= 200)
    P = [[(tuple(S[t][i]["position"]), tuple(S[t][i]["orientation"]), (S[t][i]["held_object"] or {}).get("name")) for i in (0,1)] for t in range(n)]
    # pots: count placements and pickups from hand changes; the clock starts with the third onion
    pot = collections.defaultdict(lambda: [0, 0]); potlog = []
    for t in range(n):
        potlog.append({k: tuple(v) for k, v in pot.items()})
        if t == n-1: break
        for i in (0,1):
            (p,o,h), (_,_,h2) = P[t][i], P[t+1][i]
            f = (p[0]+o[0], p[1]+o[1])
            if A[t][i] == "INTERACT" and grid[f[1]][f[0]] == "P":
                if h == "onion" and h2 is None: pot[f][0] += 1
                if h == "dish" and h2 == "soup": pot[f] = [0, 0]
        for k, v in pot.items():
            if v[0] == 3 and v[1] < 20: v[1] += 1
    pid = (int(rows[0]["player_0_id"]), int(rows[0]["player_1_id"]))
    for i in (0,1):
        cls, lastb = [], False
        for t in range(n-1):
            p,o,h = P[t][i]; p2,o2,h2 = P[t+1][i]; a = A[t][i]
            f = (p[0]+o[0], p[1]+o[1]); mate = P[t][1-i][0]
            if a == "INTERACT": idle, b = (h == h2), False
            elif tuple(a) == (0,0): idle, b = True, None
            else:
                tgt = (p[0]+a[0], p[1]+a[1]); b = p == p2 and tgt in floor; idle = p == p2 and o == o2
            if not idle: c = "eff"
            elif potlog[t].get(f, (0,0))[0] == 3 and potlog[t][f][1] < 20: c = "pot"
            elif b or lastb or f == mate: c = "coll"
            else: c = "oth"
            cls.append(c)
            if b is not None: lastb = b
        subs, start, ev = [], 0, []
        for t in range(n-1):
            p,o,h = P[t][i]; h2 = P[t+1][i][2]; f = (p[0]+o[0], p[1]+o[1])
            if h != h2:
                ev.append((t, h, h2, grid[f[1]][f[0]]))
                if h2 is None:
                    k = [(a,b,c) for _,a,b,c in ev]
                    side = {((None,"onion","O"),("onion",None,"P")): "O",
                            ((None,"dish","D"),("dish","soup","P"),("soup",None,"S")): "D"}.get(tuple(k))
                    if side and t//400 < nseg:
                        node = [(*P[u][i][0], P[u][i][1]) for u in [start]+[e[0] for e in ev]]
                        L = sum(bfs(floor, a, b) for a, b in zip(node, node[1:])) + len(ev)
                        c = collections.Counter(cls[start:t+1]); subs.append((side, L, t+1-start, c["eff"], c["pot"], c["coll"], c["oth"], t//400))
                    ev, start = [], t+1
        units[(KEEP[lay], tid, pid[i])] = (tuple(sorted(pid)), subs)

import random, statistics
def agg(s):
    L, T, M, wp, wc, wo = (sum(x[k] for x in s) for k in range(1, 7))
    return dict(efficiency=L/T, path=L/M, speed=1-wo/(T-wp-wc))
def half(subs, r):
    c = collections.Counter(); out = []
    for s in subs:
        c[s[0]] += 1
        if c[s[0]] % 2 == r: out.append(s)
    return out
MAPS, gm = ("random1", "random3", "unident_s"), lambda v: math.exp(sum(map(math.log, v)) / len(v))
human = {}                                                   # map -> list of (trial, {metric: value})
for m in MAPS:
    u = sorted(((agg(half(s, 1))["efficiency"], k, s) for k, (_, s) in units.items() if k[0] == m and len(s) >= 3), key=lambda x: x[0])
    fast = [agg(half(s, 0)) for _, _, s in u[-(len(u) // 3):]]
    ref = {c: gm([f[c] for f in fast]) for c in ("speed", "efficiency")}; ref["path"] = 1
    human[m] = []
    for k, (_, s) in units.items():
        if k[0] == m:
            for g in sorted({x[7] for x in s}):
                x = [y for y in s if y[7] == g]
                if len(x) >= 3: human[m].append((k[1], {c: v / ref[c] for c, v in agg(x).items()}))

rows = list(csv.DictReader(open(BASE + "results/s3a_v2_likeness_v1.csv")))
pool = json.load(open(BASE + "s3/v2/pool.json"))["p"]; own = [f"near_{round(p * 1000):04d}" for p in pool]
def values(r):
    g = lambda k: int(r[f"par_std_{k}_O"]) + int(r[f"par_std_{k}_D"])
    if int(r["par_std_n_O"]) + int(r["par_std_n_D"]) < 3: return None
    return agg([(None, g("L"), g("T"), g("M"), g("W_pot"), g("W_coll"), g("W_stay") + g("W_wall") + g("W_int"))])
def w1(a, b):                                               # 1-D Wasserstein distance from the two distribution functions
    a, b = sorted(a), sorted(b); pts = sorted(a + b); i = j = 0; out = 0.0
    for x, y in zip(pts, pts[1:]):
        while i < len(a) and a[i] <= x: i += 1
        while j < len(b) and b[j] <= x: j += 1
        out += abs(i / len(a) - j / len(b)) * (y - x)
    return out
def ratio(m, metric, sample, rnd, B=500):
    h = [(t, v[metric]) for t, v in human[m]]; trials = sorted({t for t, _ in h}); top, d = [], []
    for _ in range(B):
        a = set(rnd.sample(trials, len(trials) // 2)); top.append(w1([v for t, v in h if t in a], [v for t, v in h if t not in a]))
    for _ in range(B):
        a = set(rnd.sample(trials, len(trials) // 2)); x = [v for t, v in h if t in a]; d.append(w1(x, [rnd.choice(sample) for _ in x]))
    top.sort(); return statistics.median(d) / top[int(.95 * (B - 1))]
rnd = random.Random(7)
for title, names, base in (("S3 version 2", own, own[-1]), ("R", sorted({r["partner"] for r in rows if r["partner"].startswith("bias")}), "raw_1000")):
    print(title)
    by = collections.defaultdict(list)
    for r in rows: by[(r["layout"], r["partner"])].append(values(r))
    for c in ("speed", "path", "efficiency"):
        out = []
        for m in MAPS:
            b = [v[c] for v in by[(m, base)] if v]; k = 1 if c == "path" else sum(b) / len(b)
            out.append(ratio(m, c, [v[c] / k for n in names for v in by[(m, n)] if v], rnd))
        print(f"   {c:11s}" + "  ".join(f"{m} {x:.2f}" for m, x in zip(MAPS, out)))

cell = collections.defaultdict(list)
for r in csv.DictReader(open(BASE + "results/s3a_v2_h3c_v1.csv")):
    cell[(r["layout"], r["ego"], r["partner"], r["ego_pos"])].append((int(r["reward"]), int(r["ego_PLACEMENT_IN_POT"]) / 3 + int(r["ego_delivery"]), int(r["max_gap"]) >= 50))
def mean(m, e, p, k):
    return sum(sum(x[k] for x in cell[(m, e, p, s)]) / len(cell[(m, e, p, s)]) for s in "01") / 2
print("H3c: jammed games with the baseline (does both / onions only / serves only / fluid); I_M2 and I_M3' for p = 0.730, 0.611, 0.491")
E = ("normal_partner", "probe_fixed_onion", "deliver_soup", "fluid_q0.45"); base = "near_0947"
for m in MAPS:
    r = lambda e, p, k: mean(m, e, p, k) / mean(m, e, base, k)
    print(f"   {m:10s}", [round(mean(m, e, base, 2), 3) for e in E], [round(r(E[0], p, 0) - r(E[1], p, 0), 4) for p in own[:3][::-1]], [round(r(E[0], p, 1) - r(E[3], p, 1), 4) for p in own[:3][::-1]],
          "r(fluid, slowest)", round(r(E[3], own[0], 0), 3))
