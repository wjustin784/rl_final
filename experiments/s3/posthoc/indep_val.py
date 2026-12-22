"""Independent recomputation of m, e, L/M, L/T and the calibration deltas from the raw csv only.
Uses no module from s3/ except the saved split. Grid, pots, cooking clock and BFS are re-derived here.

  python s3/posthoc/indep_val.py          v1.4, all 55 games
  python s3/posthoc/indep_val.py v13      first version, five games left out"""
import gzip, csv, sys, json, ast, collections, math
csv.field_size_limit(sys.maxsize)
BASE = __import__("os").path.dirname(__import__("os").path.abspath(__file__)) + "/../../"
KEEP = {"coordination_ring": "random1", "random3": "random3", "asymmetric_advantages": "unident_s"}
V13 = "v13" in sys.argv
EXC = {} if not V13 else {("coordination_ring",47),("random3",33),("random3",48),("random3",73),("asymmetric_advantages",31)}
G = collections.defaultdict(list)
with gzip.open(BASE + "data/hh2019.csv.gz", "rt") as f:
    for r in csv.DictReader(f):
        if r["layout_name"] in KEEP and r["player_0_is_human"] == "True" and r["player_1_is_human"] == "True":
            G[(r["layout_name"], int(r["trial_id"]))].append(r)
split = json.load(open(BASE + ("s3/split.json" if V13 else "s3/split_v14.json"))); cal = {tuple(p) for p in split["calibration"]}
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
    if (lay, tid) in EXC: continue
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
                        c = collections.Counter(cls[start:t+1]); subs.append((side, L, t+1-start, c["eff"], c["pot"], c["coll"], c["oth"]))
                    ev, start = [], t+1
        units[(KEEP[lay], tid, pid[i])] = (tuple(sorted(pid)), subs)
def agg(s):
    L,T,M,wp,wc,wo = (sum(x[k] for x in s) for k in range(1,7))
    return dict(LT=L/T, LM=L/M, e=1-(wp+wc)/T, m=1-wo/(T-wp-wc))
def half(subs, r):  # r=1 odd, 0 even, numbered per side
    c = collections.Counter(); out = []
    for s in subs:
        c[s[0]] += 1
        if c[s[0]] % 2 == r: out.append(s)
    return out
def delta(sel, key, side=None):
    per = []
    for m in ("random1","random3","unident_s"):
        u = [(agg(half(s,1))["LT"], s) for k,(p,s) in units.items() if k[0]==m and sel(p) and len(s)>=3]
        u.sort(key=lambda x: x[0]); k = len(u)//3
        def val(s):
            if side and sum(x[0]==side for x in s) < 3: return None
            h = [x for x in half(s,0) if side is None or x[0]==side]
            return math.log(agg(h)[key])
        g = [[v for v in (val(s) for _,s in grp) if v is not None] for grp in (u[:k], u[-k:])]
        per.append(sum(g[0])/len(g[0]) - sum(g[1])/len(g[1]))
    return per, sum(per)/3
val = {tuple(p) for p in split["validation"]}
assert len(val) == 9 and not (val & cal)
for title, sel in (("VALIDATION pairs", lambda p: p in val), ("CALIBRATION pairs", lambda p: p in cal), ("all pairs", lambda p: True)):
    print("independent recomputation,", title)
    for nm, side in (("O","O"),("D","D"),("both",None)):
        for key in ("m", "LM"):
            per, a = delta(sel, key, side)
            print(f"  {key} {nm}: per map {[round(x,3) for x in per]} average {a:.4f} ratio {math.exp(a):.4f}")
