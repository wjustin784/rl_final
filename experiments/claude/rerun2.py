"""Second round after the TA meeting (2026-12-23): five open questions. python rerun2.py <stage>, order in rerun2.sh. Finished pieces are skipped.
self    item 2  every released agent with a copy of itself: how well can it play when the partner fits?
warm2   item 1  two games in a row again, but more sensitive: partners with known headroom, score in 50-step bins, and two agents that are known to adapt
why     item 5  released agents with partners that never change, change at random (3 speeds) or by the S2 Reactive rule; who does what is logged;
                agents with memory also with their memory erased at every change
train2  items 3, 6  PPO generalist for all 20 partners (rm); GRU that imitates the memoryless generalist, so it has nothing to remember (neg);
                GRU trained end to end by PPO (rl) and the same training with the memory switched off (rl0)
s2rm    item 6  S2 with all 20 partners, 3 runs, against the generalist that was trained with all 20
test2   item 3  the memory transplant on neg, rl and rl0"""
import os, sys, time
import numpy as np, torch
import torch.nn.functional as F
from multiprocessing import Pool
import rerun as R, sim, specialist as SP, transplant as TR, distill as D, partners as PP
from adaptive import load_policy
L3, TEST, crc, save = sim.LAYOUTS, R.TEST, R.crc, R.save; OUT = f"{R.RES}/{R.PRE}rerun2"; ALL20 = lambda l: list(sim.R_pool(l)); RUNS = [1] if TEST else [1, 2, 3]
if TEST: _w = R.where; R.where = lambda l, k, r: _w(l, k.replace("_RM", ""), 1)
where = lambda *a: R.where(*a); EV = ("E_ONION", "E_POT", "E_DISH", "E_SOUP", "E_DELIVER"); WORK = sum(getattr(sim, w) for w in EV) | sim.E_PUT | sim.E_TAKE          # events that move an object; walking, staying and bumping are events too


class Bayes:
    """the built agent of adaptive.py: works out who the partner is from its actions, then plays that partner's specialist. State: belief over the 10 partners"""
    memory, dim = True, 10
    def __init__(self, l, r): P = SP.pool_of(l, "R"); self.pn = [sim.net(p) for p in P.values()]; self.g = load_policy(where(l, "generalist", r)); self.sp = [load_policy(where(l, k, r)) for k in P]
    def __call__(self, o, u, h):
        p, k = torch.softmax(h, 1).max(1); k = torch.where(p > .8, k, 10); f = self.g.conv(o); lp = torch.empty(len(o), 6)
        for j in torch.unique(k).tolist(): q = k == j; lp[q] = (self.g if j == 10 else self.sp[j]).logp(f[q], u[q])
        return lp, h
    def observe(self, o, u, a, h):
        pl = torch.stack([p(o, u)[0] for p in self.pn], 1).gather(2, a[:, None, None].expand(-1, 10, 1))[:, :, 0].exp(); return torch.log(.99 * torch.softmax(h, 1) + .001) + torch.log(.95 * pl + .05 / 6)


class RL(torch.nn.Module):
    """PPO generalist plus a GRU whose output is added to the logits. It starts as exactly the memoryless generalist; RL decides whether the memory gets used"""
    memory = True; conv = SP.Policy.conv; dense = D.Student.dense
    def __init__(self, pol, on=True):
        super().__init__(); self.base, self.on = pol.base, on; self.fc = torch.nn.ParameterList([torch.nn.Parameter(t.detach().clone()) for t in pol.fc]); self.gru = torch.nn.GRU(64, 64); self.ln = torch.nn.LayerNorm(64); self.res = torch.nn.Linear(64, 6)
        torch.nn.init.zeros_(self.res.weight); torch.nn.init.zeros_(self.res.bias); d = pol.base.l[0][0].shape[1]; self.vn = torch.nn.LayerNorm(d); self.v = torch.nn.Sequential(torch.nn.Linear(d + 10, 128), torch.nn.Tanh(), torch.nn.Linear(128, 128), torch.nn.Tanh(), torch.nn.Linear(128, 1))
    def head(self, x, y, u): return F.log_softmax((F.linear(x, self.fc[12], self.fc[13]) + self.res(self.ln(y))).masked_fill(u == 0, -1e10), -1)
    def step(self, f, u, h): x = self.dense(f); y, h = self.gru(x[None], (h if self.on else h * 0)[None].contiguous()); return self.head(x, y[0], u), h[0]
    def forward(self, o, u, h): return self.step(self.conv(o), u, h)
    def value(self, f, z): return self.v(torch.cat([self.vn(f), F.one_hot(z, 10).float()], 1))[:, 0]          # the critic knows the partner, the policy does not
    def sequence(self, f, u, window=100):
        T, B, d = f.shape; x = self.dense(f.reshape(T * B, d)).view(T, B, 64); h = torch.zeros(1, B, 64); y = []
        if not self.on: return self.head(x, self.gru(x.view(1, T * B, 64))[0].view(T, B, 64), u)
        for t in range(0, T, window): q, h = self.gru(x[t:t + window], h.detach()); y.append(q)
        return self.head(x, torch.cat(y), u)


def rl_train(l, r, on, g=16, iters=30, log=""):
    k = crc("rl", l, r); torch.set_num_threads(1); torch.manual_seed(k); gen = torch.Generator().manual_seed(k); pol = RL(load_policy(where(l, "generalist", r)), on); parts = [sim.net(p) for p in SP.pool_of(l, "R").values()]; N = 10 * g; ii = np.arange(N); s = np.tile(np.arange(g) % 2, 10); z = torch.arange(10).repeat_interleave(g)
    act = [p for n, p in pol.named_parameters() if not n.startswith("v")]; oa = torch.optim.Adam(act, lr=5e-4, eps=1e-5); ov = torch.optim.Adam([p for n, p in pol.named_parameters() if n.startswith("v")], lr=1e-3, eps=1e-5); curve, best = [], None
    for it in range(iters + 1):
        env = sim.BatchEnv(l, N); h = torch.zeros(N, 64); X, U, A, L, W = [], [], [], [], []; acts = np.zeros((N, 2), np.int64)
        with torch.no_grad():
            for t in range(sim.T):
                o, u = env.obs(s); u = torch.from_numpy(u).clone(); f = pol.conv(torch.from_numpy(o)); lp, h = pol.step(f, u, h); a = sim.sample(lp, gen); acts[ii, s] = a.numpy(); o2, u2 = map(torch.from_numpy, env.obs(1 - s))
                for j, p in enumerate(parts): sl = slice(j * g, (j + 1) * g); acts[ii[sl], 1 - s[sl]] = sim.sample(p(o2[sl], u2[sl])[0], gen).numpy()
                rew = env.step(acts)[0]; X.append(f.half()); U.append(u); A.append(a); L.append(lp.gather(1, a[:, None])[:, 0]); W.append(torch.from_numpy(rew.copy()).float() / 20)
            X, U, A, L, W = map(torch.stack, (X, U, A, L, W)); T = len(X); curve.append(float(W.sum(0).mean() * 20))
            if curve[-1] >= max(curve): best = {n: p.clone() for n, p in pol.state_dict().items()}
            if it == iters: break
            V = torch.stack([pol.value(x.float(), z) for x in X]); V = torch.cat([V, V[-1:]]); adv = torch.zeros(T, N); e = torch.zeros(N)
            for t in reversed(range(T)): e = W[t] + .99 * V[t + 1] - V[t] + .99 * .95 * e; adv[t] = e
            ret = (adv + V[:-1]).flatten(); adv = (adv - adv.mean()) / (adv.std() + 1e-6); fx, zz = X.flatten(0, 1), z.repeat(T)
        for i in torch.cat([torch.randperm(T * N, generator=gen) for _ in range(3)]).split(2048): ov.zero_grad(); F.mse_loss(pol.value(fx[i].float(), zz[i]), ret[i]).backward(); ov.step()
        if it >= 2:
            for ep in range(6):
                kl = []
                for i in torch.randperm(N, generator=gen).split(20):
                    lp = pol.sequence(X[:, i].float(), U[:, i]); q = lp.gather(2, A[:, i, None])[:, :, 0] - L[:, i]; ad = adv[:, i]; ent = -(lp.exp() * lp.clamp_min(-20)).sum(-1).mean(); loss = -torch.min(q.exp() * ad, q.exp().clamp(.8, 1.2) * ad).mean() - .005 * ent
                    oa.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(act, .5); oa.step(); kl.append(float((q.exp() - 1 - q).mean()))
                if np.mean(kl) > .03: break
        if it % 5 == 0: print(log, it, round(float(np.mean(curve[-5:])), 1), flush=True)
    pol.load_state_dict(best); return pol, curve


def path(l, kind, r): return f"{OUT}/{l}-{kind}-{r}.pt"
def agent(l, who, r):
    if who == "bayes": return Bayes(l, r)
    if who not in ("neg", "rl", "rl0"): return R.ego_of(l, who, r)
    G = load_policy(where(l, "generalist", r)); m = D.Student(G.base, list(G.fc)) if who == "neg" else RL(G, who == "rl"); m.load_state_dict(torch.load(path(l, who, r), weights_only=True)["state"]); return m.requires_grad_(False)


def train2(a):
    kind, l, r = a; f = path(l, kind, r); x = dict(g=2, iters=3) if TEST else {}
    if kind == "rm":
        P = {**SP.pool_of(l, "R"), **SP.pool_of(l, "M")}; return SP.job((l, sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1])), "generalist_RM", P, 2 if TEST else 16, 3 if TEST else 30, OUT if TEST else os.path.dirname(where("", "", r))))
    if os.path.exists(f): return
    if kind == "neg":
        D.load_policy = lambda _: load_policy(where(l, "generalist", r))          # every label comes from the memoryless generalist, whoever the partner is
        try: m, c, _ = D.train(l, 400, 100 + r, *((2, 4, 1) if TEST else (12, 24, 6)), log=f"neg {l} {r}")
        finally: D.load_policy = load_policy
    else: m, c = rl_train(l, r, kind == "rl", log=f"{kind} {l} {r}", **x)
    os.makedirs(OUT, exist_ok=True); torch.save(dict(state=m.state_dict(), curve=[float(q) for q in c]), f)


@torch.inference_mode()
def selfplay(a):
    l, m, s, n = a; f = f"{OUT}/self-{l}-{m}-{s}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); ego = sim.net(sim.ego_path(l, m, s)); gen = torch.Generator().manual_seed(crc("self", *a)); env = sim.BatchEnv(l, n); h = [torch.zeros(n, 64)] * 2; score = np.zeros(n); acts = np.zeros((n, 2), np.int64)
    for t in range(sim.T):
        for p in (0, 1): lp, h[p] = ego(*map(torch.from_numpy, env.obs(np.full(n, p))), h[p]); acts[:, p] = sim.sample(lp, gen).numpy()
        score += env.step(acts)[0]
    save(f, score=score)


@torch.inference_mode()
def warm2(a):
    l, who, seed, n = a; f = f"{OUT}/warm2-{l}-{who}-{seed}.npz"; K = 3
    if os.path.exists(f): return
    torch.set_num_threads(1); ego = agent(l, who, seed); P = SP.pool_of(l, "R"); names = list(P); pn = [sim.net(p) for p in P.values()]; Z = len(names); z, s, r = [x.ravel() for x in np.meshgrid(np.arange(Z), [0, 1], np.arange(n), indexing="ij")]; N = len(z)
    rng = np.random.default_rng(crc("warm2", *a)); gen = torch.Generator().manual_seed(crc("warm2", *a, 1)); zb = (z + rng.integers(1, Z, N)) % Z
    def game(h, who_, seat, k):
        env = sim.BatchEnv(l, N * k); ii = np.arange(N * k); score = np.zeros((N * k, 8)); acts = np.zeros((N * k, 2), np.int64)
        for t in range(sim.T):
            gum = -torch.log(-torch.log(torch.rand(2, N, 6, generator=gen).clamp_(1e-9, 1 - 1e-7))).repeat(1, k, 1); lp, h = ego(*map(torch.from_numpy, env.obs(seat)), h); acts[ii, seat] = (lp + gum[0]).argmax(1).numpy()
            o, u = map(torch.from_numpy, env.obs(1 - seat)); lq = torch.empty(N * k, 6)
            for j in range(Z): q = torch.from_numpy(np.flatnonzero(who_ == j)); lq[q] = pn[j](o[q], u[q])[0]
            b = (lq + gum[1]).argmax(1); acts[ii, 1 - seat] = b.numpy()
            if hasattr(ego, "observe"): h = ego.observe(o, u, b, h)
            score[:, t * 8 // sim.T] += env.step(acts)[0]
        return h, score
    h, _ = game(torch.zeros(N, getattr(ego, "dim", 64)), z, s, 1); _, score = game(torch.cat([h[torch.from_numpy((zb * 2 + s) * n + r)], h, torch.zeros_like(h)]), np.tile(zb, K), np.tile(s, K), K)
    save(f, partner=np.array(names)[np.tile(zb, K)], first_partner=np.array(names)[np.concatenate([zb, z, z])], seat=np.tile(s, K), cond=np.repeat(["known", "unknown", "fresh"], N), game=np.tile(np.arange(N), K), score=score)


@torch.inference_mode()
def why(a):
    i, l, part, parts, n = a; f = f"{OUT}/why{i}-{l}-{part}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); pn = [sim.net(p) for p in sim.R_pool(l).values()]; pols = ([(m, s, 0) for m in sim.METHODS for s in sim.SEEDS] + ([(m, s, 1) for m in sim.MEMORY for s in sim.SEEDS] if i else []))[part::parts]; b, s, _ = [x.ravel() for x in np.meshgrid(np.arange(len(pols)), [0, 1], np.arange(n), indexing="ij")]; N, m, ii = len(b), 2 * n, np.arange(len(b))
    rng = np.random.default_rng(crc("why", *a)); gen = torch.Generator().manual_seed(crc("why", *a, 1)); env = sim.BatchEnv(l, N); sw = R.Switch(l, N, 1 - s, rng, np.arange(20), R.MODES[i]); nets = [sim.net(sim.ego_path(l, p[0], p[1])) for p in pols]; reset = np.array([p[2] for p in pols])[b] == 1
    h = torch.zeros(N, 64); score = np.zeros((N, 4)); acts = np.zeros((N, 2), np.int64); ev = None; cnt = np.zeros((N, 2, 5), np.int16); side = np.zeros((N, 2), int); still, same, both, pause, run, nch = (np.zeros(N, int) for _ in range(6))
    for t in range(sim.T):
        old = sw.cur.copy(); cur = sw.step(env, ev); ch = cur != old; nch += ch; h[torch.from_numpy(np.flatnonzero(reset & ch))] = 0; o, u = map(torch.from_numpy, env.obs(s)); lp = torch.empty(N, 6)
        for k, net in enumerate(nets): sl = slice(k * m, (k + 1) * m); lp[sl], h[sl] = net(o[sl], u[sl], h[sl])
        acts[ii, s] = sim.sample(lp, gen).numpy(); o, u = map(torch.from_numpy, env.obs(1 - s)); lq = torch.empty(N, 6)
        for j in np.unique(cur): q = torch.from_numpy(np.flatnonzero(cur == j)); lq[q] = pn[j](o[q], u[q])[0]
        acts[ii, 1 - s] = sim.sample(lq, gen).numpy(); pos = env.players()[:, :2].copy(); rew, ev = env.step(acts); score[:, t * 4 // sim.T] += rew; now = env.players()[:, :2]
        still += (now[ii, :, s] == pos[ii, :, s]).all(1) & ((ev[ii, s] & WORK) == 0)
        for j, p in enumerate((s, 1 - s)):
            e = ev[ii, p]; side[:, j] = np.where(e & (sim.E_DISH | sim.E_SOUP | sim.E_DELIVER), 2, np.where(e & (sim.E_ONION | sim.E_POT), 1, side[:, j]))
            for k, w in enumerate(EV): cnt[:, j, k] += (e & getattr(sim, w)) != 0
        run = np.where(((ev[ii, 0] | ev[ii, 1]) & WORK) != 0, 0, run + 1); pause = np.maximum(pause, run); ok = (side > 0).all(1); both += ok; same += ok & (side[:, 0] == side[:, 1])
    save(f, method=np.array([p[0] for p in pols])[b], seed=np.array([p[1] for p in pols])[b], reset=reset, seat=s, score=score, changes=nch, events=cnt, still=still, same_side=same, both_have_side=both, longest_pause=pause)


def test2(a):
    kind, l, r, part = a; f = f"{OUT}_transplant/{l}-R-{kind}-{r}-{part}.npz"
    if not os.path.exists(f): save(f, **{k: v for k, v in TR.run(l, agent(l, kind, r), PP.pool(l, "R"), 1 if TEST else 5, crc("test2", *a), conds=TR.CONDS).items() if not isinstance(v, list)})


def jobs(st):
    if st == "self": return selfplay, [(l, m, s, 8 if TEST else 160) for m in sim.METHODS for s in sim.SEEDS for l in L3]
    if st == "warm2": return warm2, [(l, w, s, 1 if TEST else 16) for w, S in [("bayes", RUNS), ("gru", RUNS)] + [(m, sim.SEEDS[:1] if TEST else sim.SEEDS) for m in sim.MEMORY] for s in S for l in L3]
    if st == "why": return why, [(i, l, p, 6, 1 if TEST else 20) for i in (4, 0, 1, 2, 3) for l in L3 for p in range(6)]
    if st == "train2": return train2, [("rm", l, r) for r in RUNS for l in reversed(L3)] + [(k, l, r) for r in RUNS for k in ("rl", "neg", "rl0") for l in reversed(L3)]
    if st == "s2rm": return R.play, [(f"s2rm{i}", l, ALL20(l), R.MODES[i], [f"{k}:{r}" for r in RUNS for k in ("oracle", "generalist_RM")], 1 if TEST else 40, p) for i in range(5) for l in L3 for p in range(1 if TEST else 3)]
    if st == "test2": return test2, [(k, l, r, p) for r in RUNS for k in ("neg", "rl", "rl0") for l in L3 for p in range(1 if TEST else 2)]


if __name__ == "__main__":
    fn, J = jobs(sys.argv[1]); t = time.time()
    with Pool(int(os.environ.get("PROCS", 6))) as p:
        for i, m in enumerate(p.imap_unordered(R.safe, [(fn, j) for j in J], chunksize=1)): print(f"{i + 1}/{len(J)} total {time.time() - t:.0f}s | {m}", flush=True)
