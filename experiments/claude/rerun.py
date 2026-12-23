"""Re-runs after the TA meeting of 2026-12-22. python rerun.py <stage> (order: rerun.sh). Finished pieces are skipped; rerun_report.py collects them.
train_R/M, eval_R/M  three training runs of every specialist and PPO generalist (R: 10 fully trained partners per map, M: 10 half-trained)
s2     oracle - PPO generalist when the partner is fixed, switches at random at different speeds, or follows the S2 Reactive rule
cross  partner fixed / switching x low / high headroom, all seven agents
view   Ghost repaired: false partner only in the current view (now), only in the memory (msame, mother), or in both (the old ghost)
warm   black-box test: a first game with the same or another partner, then a second game; the agent is never opened"""
import glob, os, sys, time, traceback, zlib
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
import sim, specialist as SP, transplant as TR, distill as D, switching as SW
from adaptive import load_policy
TEST = bool(os.environ.get("TEST")); PRE = "test_" if TEST else ""; RUNS = [1] if TEST else [1, 2, 3]; L3 = sim.LAYOUTS
if TEST: sim.T = 40
RES = os.path.join(sim.HERE, "results"); OUT = f"{RES}/{PRE}rerun"; MODES = [0., 1 / 200, 1 / 50, 1 / 20, "reactive"]; VC = ["own", "now", "msame", "mother", "both"]
crc = lambda *a: zlib.crc32(repr(a).encode()) & 0x7fffffff
where = lambda l, k, r: os.path.join(SP.OUT, "" if r == 1 else f"run{r}", f"{l}-{k}.pt")
def save(f, **d): os.makedirs(os.path.dirname(f), exist_ok=True); np.savez_compressed(f + ".tmp.npz", **d); os.replace(f + ".tmp.npz", f)
def ego_of(l, who, seed): return D.load(l, 400, seed) if who == "gru" else sim.net(sim.ego_path(l, who, seed))


def train_jobs(pool, runs):
    G, S = [], []
    for r in runs:
        out = os.path.dirname(where("", "", r)); os.makedirs(out, exist_ok=True)
        for l in L3:
            P = SP.pool_of(l, pool); init = sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1])); G.append((l, init, SP.gen_name(pool), P, 16, 30, out))
            if r > 1: S += [(l, init, k, {k: v}, 48, 20, out) for k, v in P.items()]
    return G + S


def evaluate(a):
    l, pool, r, k = a; f = f"{OUT}/eval-{l}-{pool}-{r}-{k}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); P = SP.pool_of(l, pool); gen = torch.Generator().manual_seed(crc("eval", *a)); pol = load_policy(where(l, k, r)); n = 4 if k in P else 80
    row = SP.rollout(l, pol, [sim.net(p) for p in P.values()], n, gen, keep=False)[0].reshape(len(P), n).mean(1)
    save(f, row=row, own=SP.rollout(l, pol, [sim.net(P[k])], 80, gen, keep=False)[0].mean() if k in P else np.nan)


def headroom(pool="R"):
    rows = []
    for l in L3:
        P = list(SP.pool_of(l, pool)); g = SP.gen_name(pool); E = {(r, k): np.load(f"{OUT}/eval-{l}-{pool}-{r}-{k}.npz") for r in RUNS for k in P + [g]}
        for j, k in enumerate(P):
            d = dict(layout=l, partner=k)
            for r in RUNS: d.update({f"spec{r}": float(E[r, k]["own"]), f"gen{r}": E[r, g]["row"][j], f"wrong{r}": np.mean([E[r, q]["row"][j] for q in P if q != k])})
            rows.append(d)
    H = pd.DataFrame(rows)
    for w in ("spec", "gen", "wrong"): H[w] = H[[f"{w}{r}" for r in RUNS]].mean(axis=1)
    H["v"] = H.spec - H.gen; return H


class Switch(SW.Switcher):
    """S2 Reactive partner that may only use some members; or a fixed partner (mode 0); or random changes with chance `mode` per step"""
    def __init__(self, l, N, seat, rng, members, mode): super().__init__(l, "Reactive", N, seat, rng); self.m, self.mode = np.array(members), mode; self.cur = self.m[np.arange(N) % len(self.m)]          # every policy starts with the same partners
    def pick(self, i, pool):
        q = np.intersect1d(pool, self.m); q = q[q != self.cur[i]]; q = q if len(q) else self.m[self.m != self.cur[i]]; self.cur[i] = self.rng.choice(q); self.last[i] = self.t; self.changes += 1
    def step(self, env, ev):
        if self.mode == "reactive": return super().step(env, ev)
        self.t += 1
        if self.mode and self.t > 1:
            for i in np.flatnonzero(self.rng.random(self.N) < self.mode): self.pick(i, self.m)
        return self.cur


@torch.inference_mode()
def play(a):
    tag, l, members, mode, pols, n, part = a; f = f"{OUT}/{tag}-{l}-{part}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); R = list(sim.R_pool(l).items()); names = [k for k, _ in R]; pn = [sim.net(p) for _, p in R]; b, s, _ = [x.ravel() for x in np.meshgrid(np.arange(len(pols)), [0, 1], np.arange(n), indexing="ij")]; N = len(b); m = 2 * n; ii = np.arange(N)
    rng = np.random.default_rng(crc(tag, l, part)); gen = torch.Generator().manual_seed(crc(tag, l, part, 1)); env = sim.BatchEnv(l, N); sw = Switch(l, N, 1 - s, rng, [names.index(k) for k in members], mode)
    def table(p):                                       # built policies: which network answers to which member
        kind, _, r = p.partition(":")
        if kind.startswith("generalist"): return [load_policy(where(l, kind, int(r)))] * len(names)
        if kind in ("oracle", "family"): return [load_policy(where(l, k if kind == "oracle" else k.split("_")[0] + "_final", int(r))) if k in members else None for k in names]
    tab = [table(p) for p in pols]; nets = [None if t else sim.net(sim.ego_path(l, p[:-1], int(p[-1]))) for p, t in zip(pols, tab)]; h = torch.zeros(N, 64); score = np.zeros(N); acts = np.zeros((N, 2), np.int64); ev = None
    for t in range(sim.T):
        cur = sw.step(env, ev); o, u = map(torch.from_numpy, env.obs(s)); lp = torch.empty(N, 6)
        for k in range(len(pols)):
            sl = slice(k * m, (k + 1) * m); c = cur[sl]
            if nets[k] is not None: lp[sl], h[sl] = nets[k](o[sl], u[sl], h[sl]); continue
            x = tab[k][c[0]].conv(o[sl]); q0 = torch.empty(m, 6)          # all built policies of a map share the frozen conv layers
            for j in np.unique(c): q = torch.from_numpy(np.flatnonzero(c == j)); q0[q] = tab[k][j].logp(x[q], u[sl][q])
            lp[sl] = q0
        acts[ii, s] = sim.sample(lp, gen).numpy(); o2, u2 = map(torch.from_numpy, env.obs(1 - s)); lq = torch.empty(N, 6)
        for j in np.unique(cur): q = torch.from_numpy(np.flatnonzero(cur == j)); lq[q] = pn[j](o2[q], u2[q])[0]
        acts[ii, 1 - s] = sim.sample(lq, gen).numpy(); rew, ev = env.step(acts); score += rew
    save(f, policy=np.array(pols)[b], score=score, changes=sw.changes / N)


@torch.inference_mode()
def view(a):
    l, who, seed, n = a; f = f"{RES}/{PRE}rerun_view/{l}-R-{who}-{seed}-0.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); ego = ego_of(l, who, seed); conds = VC if ego.memory else VC[:2]; names = list(sim.R_pool(l)); pn = [sim.net(p) for p in sim.R_pool(l).values()]; Z, Q = len(names), len(conds)
    z, s, c, r = [x.ravel() for x in np.meshgrid(np.arange(Z), [0, 1], np.arange(Q), np.arange(n), indexing="ij")]; N = len(z); ii = np.arange(N); idx = lambda zz: (zz * 2 + s) * Q * n + r          # normal game (condition 0) with partner zz
    rng = np.random.default_rng(crc(*a)); gen = torch.Generator().manual_seed(crc(*a, 1)); env = sim.BatchEnv(l, N); C = np.array(conds)[c]; fake = np.flatnonzero(c > 0); src = np.where(C == "msame", idx(z), idx((z + rng.integers(1, Z, N)) % Z))[fake]
    vf = np.isin(C, ["now", "both"]); two = np.flatnonzero(np.isin(C, ["now", "msame", "mother"])); tt = torch.from_numpy(two); w = vf[:, None, None, None]; h = torch.zeros(N, 64); score = np.zeros(N); acts = np.zeros((N, 2), np.int64)
    for t in range(sim.T):
        o, u = env.obs(s); u = torch.from_numpy(u); g = o.copy(); TR.ghost(g, fake, src); lp, h1 = ego(torch.from_numpy(np.where(w, g, o)), u, h)        # what it sees when it acts
        if ego.memory: h1[tt] = ego(torch.from_numpy(np.where(w[two], o[two], g[two])), u[tt], h[tt])[1]                                           # what it sees when it remembers
        h = h1; acts[ii, s] = sim.sample(lp, gen).numpy(); o2, u2 = map(torch.from_numpy, env.obs(1 - s))
        for j, p in enumerate(pn): sl = slice(j * 2 * Q * n, (j + 1) * 2 * Q * n); acts[ii[sl], 1 - s[sl]] = sim.sample(p(o2[sl], u2[sl])[0], gen).numpy()
        score += env.step(acts)[0]
    save(f, partner=np.array(names)[z], seat=s, cond=C, score=score)


@torch.inference_mode()
def warm(a):
    l, who, seed, n = a; f = f"{RES}/{PRE}rerun_warm/{l}-R-{who}-{seed}-0.npz"; K = 3
    if os.path.exists(f): return
    torch.set_num_threads(1); ego = ego_of(l, who, seed); names = list(sim.R_pool(l)); pn = [sim.net(p) for p in sim.R_pool(l).values()]; Z = len(names); z, s, r = [x.ravel() for x in np.meshgrid(np.arange(Z), [0, 1], np.arange(n), indexing="ij")]; N = len(z)
    rng = np.random.default_rng(crc("warm", *a)); gen = torch.Generator().manual_seed(crc("warm", *a, 1)); zb = (z + rng.integers(1, Z, N)) % Z
    def game(h, who_, seat, k):
        env = sim.BatchEnv(l, N * k); ii = np.arange(N * k); score = np.zeros(N * k); acts = np.zeros((N * k, 2), np.int64)
        for t in range(sim.T):
            gum = -torch.log(-torch.log(torch.rand(2, N, 6, generator=gen).clamp_(1e-9, 1 - 1e-7))).repeat(1, k, 1)      # the versions of one game share their random numbers
            lp, h = ego(*map(torch.from_numpy, env.obs(seat)), h); acts[ii, seat] = (lp + gum[0]).argmax(1).numpy(); o, u = map(torch.from_numpy, env.obs(1 - seat)); lq = torch.empty(N * k, 6)
            for j in range(Z): q = torch.from_numpy(np.flatnonzero(who_ == j)); lq[q] = pn[j](o[q], u[q])[0]
            acts[ii, 1 - seat] = (lq + gum[1]).argmax(1).numpy(); score += env.step(acts)[0]
        return h, score
    h, _ = game(torch.zeros(N, 64), z, s, 1); mem = torch.cat([h[torch.from_numpy((zb * 2 + s) * n + r)], h, torch.zeros_like(h)]); _, score = game(mem, np.tile(zb, K), np.tile(s, K), K)
    save(f, partner=np.array(names)[np.tile(zb, K)], seat=np.tile(s, K), cond=np.repeat(["known", "unknown", "fresh"], N), score=score)


def jobs(st):
    fin = lambda l: [k for k in sim.R_pool(l) if k.endswith("final")]; n = 1 if TEST else 20; built = [f"{k}:{r}" for r in RUNS for k in ("oracle", "generalist")]
    if st[:5] == "train": return SP.job, train_jobs(st[-1], [2, 3] if st[-1] == "R" else [1, 2, 3])
    if st[:4] == "eval": return evaluate, [(l, st[-1], r, k) for r in RUNS for l in L3 for k in [SP.gen_name(st[-1])] + list(SP.pool_of(l, st[-1]))]
    if st == "s2": return play, [(f"s2final{i}", l, fin(l), m, built, n, p) for i, m in enumerate(MODES) for l in L3 for p in (0, 1)] + [(f"s2all{i}", l, list(sim.R_pool(l)), MODES[i], ["oracle:1", "family:1", "generalist:1"], n, p) for i in (0, 4) for l in L3 for p in (0, 1)]
    if st == "cross":
        H = headroom(); H["r"] = H.groupby("layout").v.rank(ascending=False, method="first"); pols = [f"{m}{s}" for m in sim.METHODS for s in sim.SEEDS] + built
        return play, [(f"cross_{t}_{'fixed' if i == 0 else 's2'}", l, list(H[(H.layout == l) & ((H.r <= 5) == (t == "high"))].partner), MODES[i], pols[p::4], n, p) for t in ("high", "low") for i in (0, 4) for l in L3 for p in range(4)]
    who = [(m, s) for m in (sim.METHODS if st == "view" else sim.MEMORY) for s in sim.SEEDS] + [("gru", r) for r in RUNS]
    if TEST: who = [("hsp", 1), ("hsp", 2), ("mep", 1), ("mep", 2), ("e3t", 1), ("gru", 1)] if st == "view" else [("hsp", 1), ("mep", 1), ("gru", 1)]
    return (view if st == "view" else warm), [(l, m, s, 1 if TEST else 4) for m, s in who for l in L3]


def safe(x):
    t = time.time(); e = ""
    try: x[0](x[1])
    except Exception: e = "\nFAILED " + traceback.format_exc()
    return f"{x[0].__name__} {str(x[1][:4])[:110]} {time.time() - t:.0f}s{e}"


if __name__ == "__main__":
    fn, J = jobs(sys.argv[1]); t = time.time()
    with Pool(int(os.environ.get("PROCS", 6))) as p:
        for i, m in enumerate(p.imap_unordered(safe, [(fn, j) for j in J], chunksize=1)): print(f"{i + 1}/{len(J)} total {time.time() - t:.0f}s | {m}", flush=True)
