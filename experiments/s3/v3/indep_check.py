"""Independent recomputation of both judgements of version 3, for comparison with validate.py and h3c.py. Written while the formal run was going on.

Everything is derived again from the raw human csv and the raw result files: subtasks, raw speeds, the recordings, the ninths, the distances.
Nothing is imported from s3/ or human_likeness.py; rhythm.json is only read to compare it.

  python s3/v3/indep_check.py
"""
import gzip, csv, sys, json, ast, collections, math, random, statistics
csv.field_size_limit(sys.maxsize)
BASE = __import__("os").path.dirname(__import__("os").path.abspath(__file__)) + "/../../"
KEEP = {"coordination_ring": "random1", "random3": "random3", "asymmetric_advantages": "unident_s"}
MAPS = ("random1", "random3", "unident_s")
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
    pot = collections.defaultdict(lambda: [0, 0]); potlog = []      # placements and pickups from hand changes; the clock starts with the third onion
    for t in range(n):
        potlog.append({k: tuple(v) for k, v in pot.items()})
        if t == n-1: break
        for i in (0,1):
            (p,o,h), (_,_,h2) = P[t][i], P[t+1][i]; f = (p[0]+o[0], p[1]+o[1])
            if A[t][i] == "INTERACT" and grid[f[1]][f[0]] == "P":
                if h == "onion" and h2 is None: pot[f][0] += 1
                if h == "dish" and h2 == "soup": pot[f] = [0, 0]
        for k, v in pot.items():
            if v[0] == 3 and v[1] < 20: v[1] += 1
    pid = (int(rows[0]["player_0_id"]), int(rows[0]["player_1_id"]))
    for i in (0,1):
        cls, lastb = [], False
        for t in range(n-1):
            p,o,h = P[t][i]; p2,o2,h2 = P[t+1][i]; a = A[t][i]; f = (p[0]+o[0], p[1]+o[1]); mate = P[t][1-i][0]
            if a == "INTERACT": idle, b = (h == h2), False
            elif tuple(a) == (0,0): idle, b = True, None
            else: tgt = (p[0]+a[0], p[1]+a[1]); b = p == p2 and tgt in floor; idle = p == p2 and o == o2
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
                    side = {((None,"onion","O"),("onion",None,"P")): "O", ((None,"dish","D"),("dish","soup","P"),("soup",None,"S")): "D"}.get(tuple((a,b,c) for _,a,b,c in ev))
                    if side and t//400 < nseg:
                        node = [(*P[u][i][0], P[u][i][1]) for u in [start]+[e[0] for e in ev]]
                        L = sum(bfs(floor, a, b) for a, b in zip(node, node[1:])) + len(ev)
                        subs.append(dict(L=L, cls=cls[start:t+1], seg=t//400))
                    ev, start = [], t+1
        units[(KEEP[lay], tid, pid[i])] = (tuple(sorted(pid)), subs)

def values(L, T, eff, wait): return dict(speed=eff / (T - wait), path=L / eff, efficiency=L / T)
def of_people(subs):
    c = collections.Counter(x for s in subs for x in s["cls"]); return values(sum(s["L"] for s in subs), sum(len(s["cls"]) for s in subs), c["eff"], c["pot"] + c["coll"])
human = {m: [(k[1], pair, of_people([x for x in s if x["seg"] == g])) for k, (pair, s) in units.items() if k[0] == m for g in sorted({x["seg"] for x in s}) if sum(x["seg"] == g for x in s) >= 3] for m in MAPS}
ninth = {}                                                   # map -> nine lists of (player-game, pair, recording)
for m in MAPS:
    v = []
    for k, (pair, s) in units.items():
        if k[0] == m and len(s) >= 3:
            b = "".join("1" if x == "eff" else "0" for q in s for x in q["cls"] if x in ("eff", "oth")); v.append((b.count("1") / len(b), k, pair, b))
    v.sort(key=lambda x: x[0]); q, r = divmod(len(v), 9); cut = [0]
    for k in range(9): cut.append(cut[-1] + q + (k < r))
    ninth[m] = [[x[1:] for x in v[a:b]] for a, b in zip(cut, cut[1:])]
file = json.load(open(BASE + "s3/v3/rhythm.json"))["ninths"]
again = {(*k,): b for m in MAPS for g in ninth[m] for k, _, b in g}; theirs = {(m, y["trial"], y["pid"]): y["moves"] for m in MAPS for g in file[m] for y in g}
short = [k for k in theirs if again[k] != theirs[k]]; assert again.keys() == theirs.keys() and all(theirs[k].startswith(again[k]) for k in short)
print(f"recordings derived again: {len(theirs) - len(short)} of {len(theirs)} identical; {len(short)} lack only the last subtask {short}")     # it ended on the last recorded action, and the raw csv has no state after that

def w1(a, b, wa=None):                                       # 1-D Wasserstein distance from the two distribution functions; wa = weights of a
    wa = wa or [1] * len(a); ta, tb = sum(wa), len(b); pts = sorted([(x, w / ta, 0) for x, w in zip(a, wa)] + [(x, 0, 1 / tb) for x in b]); fa = fb = out = 0.0
    for (x, p, q), (y, _, _) in zip(pts, pts[1:]):
        fa += p; fb += q; out += abs(fa - fb) * (y - x)
    return out
def ratio_all(m, c, sample, rnd, B=500):
    h = [(t, v[c]) for t, _, v in human[m]]; trials = sorted({t for t, _ in h}); top, d = [], []
    for _ in range(B):
        a = set(rnd.sample(trials, len(trials) // 2)); top.append(w1([v for t, v in h if t in a], [v for t, v in h if t not in a]))
        a = set(rnd.sample(trials, len(trials) // 2)); x = [v for t, v in h if t in a]; d.append(w1(x, [rnd.choice(sample) for _ in x]))
    return statistics.median(d) / sorted(top)[int(.95 * (B - 1))]
rows = [r for r in csv.DictReader(open(BASE + "results/s3a_v3_likeness_v1.csv"))]
def game(r):
    g = lambda k: int(r[f"par_std_{k}_O"]) + int(r[f"par_std_{k}_D"])
    return None if int(r["par_std_n_O"]) + int(r["par_std_n_D"]) < 3 else values(g("L"), g("T"), g("M"), g("W_pot") + g("W_coll"))
who = lambda m, r: (lambda y: ((m, y["trial"], y["pid"]), tuple(y["pair"])))(file[m][int(r["partner"][4:]) - 1][int(r["par_copied"])])
mine = {m: [(who(m, r), game(r)) for r in rows if r["layout"] == m and r["partner"].startswith("rhy")] for m in MAPS}
rnd = random.Random(7); C = ("speed", "path", "efficiency"); pairs = sorted({p for m in MAPS for _, p, _ in human[m]})
assert len(pairs) == 19 and all(len(v) == 756 for v in mine.values())
print("A1, against all people, raw values")
for c in C: print(f"   {c:11s}" + "  ".join(f"{m} {ratio_all(m, c, [v[c] for _, v in mine[m] if v], rnd):.2f}" for m in MAPS))
for name, start in (("R", "bias"), ("version 2", "near")):
    pool = {m: [game(r) for r in rows if r["layout"] == m and r["partner"].startswith(start) for _ in range(2 if r["partner"] == "near_1000" else 1)] for m in MAPS}; print(f"   {name}: " + " | ".join(c + " " + " ".join(f"{ratio_all(m, c, [v[c] for v in pool[m] if v], rnd, 200):.2f}" for m in MAPS) for c in C))
print("A2, copies of ten pairs against the other nine pairs, 400 splits")
tens = [set(rnd.sample(pairs, 10)) for _ in range(400)]; inside = []
for c in C:
    out = []
    for m in MAPS:
        x = [(k, pair, v[c]) for (k, pair), v in mine[m] if v]; cnt = collections.Counter(k for k, _, _ in x); d, lim = [], []
        for ten in tens:
            other = [v[c] for _, p, v in human[m] if p not in ten]; a = [(v, 1 / cnt[k]) for k, p, v in x if p in ten]
            d.append(w1([v for v, _ in a], other, [w for _, w in a])); lim.append(w1([v[c] for _, p, v in human[m] if p in ten], other))
        top = sorted(lim)[int(.95 * 399)]; inside.append(sum(v <= top for v in d) / 400); out.append(f"{m} {statistics.median(d) / top:.2f}")
    print(f"   {c:11s}" + "  ".join(out))
print(f"   share of splits inside the limit, all nine cells: {sum(inside) / 9:.0%}")

cell = collections.defaultdict(list); free = collections.defaultdict(lambda: [0, 0]); wrong = errors = 0
for r in csv.DictReader(open(BASE + "results/s3a_v3_h3c_v1.csv")):
    cell[(r["layout"], r["ego"], r["partner"], r["ego_pos"])].append((int(r["reward"]), int(r["ego_PLACEMENT_IN_POT"]) / 3 + int(r["ego_delivery"]), int(r["max_gap"]) >= 50))
    free[r["partner"]][0] += int(r["par_dec_11_onion"]); free[r["partner"]][1] += int(r["par_dec_11_soup"]); wrong += int(r["par_dec_10_soup"]) + int(r["par_dec_01_onion"]) + int(r["par_dec_00_soup"]); errors += int(r["par_failed"]) + int(r["ego_failed"])
assert len(cell) == 96 and all(len(v) == 200 for v in cell.values())
def mean(m, e, p, k): return sum(sum(x[k] for x in cell[(m, e, p, s)]) / len(cell[(m, e, p, s)]) for s in "01") / 2
E, base, slow = ("normal_partner", "probe_fixed_onion", "deliver_soup", "fluid_q0.45"), "rhy_9", ("rhy_3", "rhy_2", "rhy_1")
print("B: share of stuck games with the baseline (does both / onions only / serves only / fluid); score advantage; workload advantage, for rhy_3, rhy_2, rhy_1")
for m in MAPS:
    r = lambda e, p, k: mean(m, e, p, k) / mean(m, e, base, k)
    print(f"   {m:10s}", [round(mean(m, e, base, 2), 3) for e in E], [round(r(E[0], p, 0) - r(E[1], p, 0), 3) for p in slow], [round(r(E[0], p, 1) - r(E[3], p, 1), 3) for p in slow], "r(fluid, slowest)", round(r(E[3], slow[-1], 0), 3))
print("   choice of work: onions when both are possible", {p: round(a / (a + b), 3) for p, (a, b) in sorted(free.items())}, "| forced choices against the rule", wrong, "| script errors", errors)
