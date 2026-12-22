"""Specialists versus a generalist: what is knowing the partner worth?

specialist  PPO fine-tuning against ONE partner of the pool (its best response)
generalist  the same training with games spread over ALL partners of the pool
Same initial policy (the best memoryless released ego, E3T) and same optimiser; the generalist gets five
times as many games and updates as one specialist. The convolutional features stay frozen, so only the
upper layers and a fresh critic are trained, which makes a best response affordable on a laptop CPU.
No released ego is changed: the results are new policies.

pools: R = the 10 fully trained official partners (one per bias family), M = their 10 half-trained versions (mid.py), H = clones of 6 people
"""
import argparse, copy, os, time, zlib
import numpy as np, torch
import torch.nn.functional as F
from multiprocessing import Pool
import sim

OUT = os.path.join(sim.HERE, "results", "specialist")


class Policy(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.fc = torch.nn.ParameterList([torch.nn.Parameter(t.clone()) for q in base.l for t in q] + [torch.nn.Parameter(t.clone()) for t in base.o])
        d = base.l[0][0].shape[1]
        self.v = torch.nn.Sequential(torch.nn.LayerNorm(d), torch.nn.Linear(d, 128), torch.nn.Tanh(), torch.nn.Linear(128, 128), torch.nn.Tanh(), torch.nn.Linear(128, 1))
        self.memory = False
    def conv(self, x):
        for w, b in self.base.c:
            x = F.relu(F.conv2d(x, w, b, padding=1))
        return x.flatten(1)
    def logp(self, f, u):
        for k in range(3):
            w, b, nw, nb = self.fc[4 * k:4 * k + 4]
            f = F.layer_norm(F.relu(F.linear(f, w, b)), (w.shape[0],), nw, nb)
        return F.log_softmax(F.linear(f, self.fc[12], self.fc[13]).masked_fill(u == 0, -1e10), 1)
    def forward(self, x, u, h=None):
        return self.logp(self.conv(x), u), h


@torch.no_grad()
def rollout(layout, pol, parts, g, gen, keep=True):
    """g games per partner (half per seat)"""
    B = len(parts); N = B * g; ii = np.arange(N); s = np.tile(np.arange(g) % 2, B); env = sim.BatchEnv(layout, N)
    X, U, A, L, R = [], [], [], [], []
    acts = np.zeros((N, 2), np.int64)
    for t in range(sim.T):
        o, u = env.obs(s); u = torch.from_numpy(u); f = pol.conv(torch.from_numpy(o)); lp = pol.logp(f, u); a = sim.sample(lp, gen)
        acts[ii, s] = a.numpy(); o2, u2 = env.obs(1 - s); o2, u2 = torch.from_numpy(o2), torch.from_numpy(u2)
        for k, p in enumerate(parts):
            sl = slice(k * g, (k + 1) * g); acts[ii[sl], 1 - s[sl]] = sim.sample(p(o2[sl], u2[sl])[0], gen).numpy()
        r, _ = env.step(acts)
        if keep:
            X.append(f.half()); U.append(u); A.append(a); L.append(lp.gather(1, a[:, None])[:, 0])
        R.append(torch.from_numpy(r.copy()))
    R = torch.stack(R); return R.sum(0).numpy(), (X, U, A, L, R)


def train(layout, init, parts, g, iters, seed, log=None, lr=1e-3, start=None):
    torch.set_num_threads(1); torch.manual_seed(seed); gen = torch.Generator().manual_seed(seed)
    pol = Policy(sim.net(init)); parts = [sim.net(p) for p in parts]; curve = []; keep = None
    if start:                                             # go on from an earlier specialist (longer.py); the critic starts afresh
        for q, w in zip(pol.fc, torch.load(start, weights_only=True)["fc"]): q.data.copy_(w)
    oa = torch.optim.Adam(pol.fc.parameters(), lr=lr, eps=1e-5); ov = torch.optim.Adam(pol.v.parameters(), lr=1e-3, eps=1e-5)
    for it in range(iters):
        score, (X, U, A, L, R) = rollout(layout, pol, parts, g, gen); curve.append(score.mean())
        if score.mean() >= max(curve): keep = [q.data.clone() for q in pol.fc]          # best version so far, scored on this iteration's games
        R = R / 20.0; T_, N = R.shape
        with torch.no_grad():
            V = torch.stack([pol.v(x.float())[:, 0] for x in X] + [torch.zeros(N)])
            adv = torch.zeros(T_, N); a = torch.zeros(N)
            for t in reversed(range(T_)):
                # time limit: bootstrap with the last value instead of treating step 400 as terminal
                nv = V[t + 1] if t + 1 < T_ else V[t]
                a = R[t] + .99 * nv - V[t] + .99 * .95 * a; adv[t] = a
            ret = (adv + V[:-1]).flatten()
        X = torch.cat(X); U = torch.cat(U); A = torch.cat(A); L = torch.cat(L); adv = adv.flatten()
        for ep in range(6):
            for i in torch.randperm(len(A), generator=gen).split(1024):
                x = X[i].float(); ov.zero_grad(); F.mse_loss(pol.v(x)[:, 0], ret[i]).backward(); ov.step()
                if it < 2: continue                       # critic warm-up
                lp = pol.logp(x, U[i]); l = lp.gather(1, A[i][:, None])[:, 0]; ad = adv[i]; ad = (ad - ad.mean()) / (ad.std() + 1e-6)
                q = (l - L[i]).exp(); ent = -(lp.exp() * lp.clamp_min(-20)).sum(1).mean()
                loss = -torch.min(q * ad, q.clamp(.8, 1.2) * ad).mean() - .005 * ent
                oa.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.fc.parameters(), .5); oa.step()
        if log and it % 5 == 0: print(log, it, round(float(np.mean(curve[-5:])), 1), flush=True)
    if rollout(layout, pol, parts, g, gen, keep=False)[0].mean() < max(curve):
        for q, w in zip(pol.fc, keep): q.data.copy_(w)
    return pol, curve


def pool_of(layout, pool):
    if pool == "R": return {k: v for k, v in sim.R_pool(layout).items() if k.endswith("final")}
    if pool == "M": return {k: v for k, v in sim.R_pool(layout).items() if k.endswith("mid")}
    if pool == "H":
        import humans; return dict(list(humans.pool(layout).items())[::2])          # every second of the 12 drawn people: 6
    raise ValueError(pool)


def collapsed(ev, curve): return np.mean(ev) < max(.9 * max(curve), np.mean(curve[:2]))     # far below its own best, or worse than where it started


def job(a):
    layout, init, name, parts, g, iters, out = a
    f = os.path.join(out, f"{layout}-{name}.pt")
    if os.path.exists(f):
        d = torch.load(f, weights_only=True)
        if not collapsed(d["eval"].float().numpy(), d["curve"]) or d.get("retry"): return f, 0, None
    t = time.time(); seed = zlib.crc32(f"{layout}{name}{os.path.basename(out) if os.path.basename(out).startswith('run') else ''}".encode()) & 0x7fffffff; gen = torch.Generator().manual_seed(seed + 1); retry = os.path.exists(f)
    for lr in ([3e-4] if retry else [1e-3, 3e-4]):          # PPO is sometimes unstable (see collapsed): repeat once with a smaller step
        pol, curve = train(layout, init, list(parts.values()), g, iters, seed, lr=lr)
        ev = [rollout(layout, pol, [sim.net(p)], 40, gen, keep=False)[0] for p in parts.values()]; retry |= lr < 1e-3
        if not collapsed(ev, curve): break
    torch.save(dict(init=init, fc=[p.data for p in pol.fc], curve=[float(c) for c in curve], parts=list(parts), eval=torch.tensor(np.array(ev)), retry=retry), f)
    return f, time.time() - t, (np.mean(curve[:2]), np.mean(ev))


INIT = {"random1": "e3t5", "random3": "e3t1", "unident_s": "e3t2"}   # best memoryless ego on R in the screening


def gen_name(pool): return "generalist" if pool == "R" else f"generalist_{pool}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=sim.LAYOUTS); ap.add_argument("--pool", default="R")
    ap.add_argument("--iters", type=int, nargs=2, default=[20, 30]); ap.add_argument("-g", type=int, default=48); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--out", default=OUT)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); gens, specs = [], []
    for l in A.layouts:
        P = pool_of(l, A.pool); init = sim.ego_path(l, INIT[l][:-1], int(INIT[l][-1]))
        gens.append((l, init, gen_name(A.pool), P, 160 // len(P) // 2 * 2, A.iters[1], A.out)); specs += [(l, init, k, {k: v}, A.g, A.iters[0], A.out) for k, v in P.items()]
    t = time.time()
    with Pool(A.procs) as pool:
        for f, dt, r in pool.imap_unordered(job, gens + specs):
            print(os.path.basename(f), f"{dt:.0f}s", "start %.0f -> final %.0f" % r if r else "", f"total {time.time()-t:.0f}s", flush=True)
