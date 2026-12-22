"""Positive control: an agent that is BUILT to adapt, assembled from frozen parts.

"Recognise, then switch": it starts with the generalist. At every step it compares what the partner just did
with what each known partner type would do (a Bayes filter over types with a small switching rate, so it can also
follow a partner that changes) and plays the specialist of the most probable type once the belief is
confident; otherwise it plays the generalist. Its only memory is the belief, so exactly the same memory
transplant can be applied to it as to the released agents.

pools: R          the 20 official partners, each fixed for the whole game (all of them are known types)
       Stochastic the team's S2 partner: switches between R members during the game, calibrated on human role switching
"""
import argparse, os, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP

OUT = os.path.join(sim.HERE, "results", "adaptive"); POOLNAME = os.environ.get("PARTNER_POOL", "R")
CONDS = ["own", "same", "other", "generalist", "oracle"]


def load_policy(f):
    d = torch.load(f, weights_only=True); p = SP.Policy(sim.net(d["init"]))
    for q, w in zip(p.fc, d["fc"]): q.data.copy_(w)
    return p.requires_grad_(False)


@torch.inference_mode()
def run(layout, names, n, seed, conf=.8, eps=.05, hazard=.01, conds=CONDS):
    """names: partner names. All of them are both the partners that are met and the known types."""
    torch.set_num_threads(1); R = SP.pool_of(layout, POOLNAME); pn = [sim.net(R[k]) for k in names]; Z = len(names); S, Q = 2, len(conds)
    gen_pol = load_policy(os.path.join(SP.OUT, f"{layout}-{SP.gen_name(POOLNAME)}.pt")); spec = [load_policy(os.path.join(SP.OUT, f"{layout}-{k}.pt")) for k in names]
    z, s, c, r = [a.ravel() for a in np.meshgrid(np.arange(Z), [0, 1], np.arange(Q), np.arange(n), indexing="ij")]; N = len(z); ii = np.arange(N)
    idx = lambda zz, ss, cc, rr: ((zz * S + ss) * Q + cc) * n + rr
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed); env = sim.BatchEnv(layout, N)
    donor = np.arange(N); own = conds.index("own")
    m = c == conds.index("same"); donor[m] = idx(z[m], s[m], own, r[m])
    m = c == conds.index("other"); donor[m] = idx((z[m] + rng.integers(1, Z, m.sum())) % Z, s[m], own, r[m])
    donor = torch.from_numpy(donor); L = torch.zeros(N, Z); score = np.zeros((N, 4)); acts = np.zeros((N, 2), np.int64)
    zt = torch.from_numpy(z); isgen = torch.from_numpy(c == conds.index("generalist")); isor = torch.from_numpy(c == conds.index("oracle"))
    right = np.zeros((sim.T, 2)); nm = [(c == own), (c == own)]
    for t in range(sim.T):
        post = torch.softmax(L[donor], 1); pmax, k = post.max(1); use = torch.where(pmax > conf, k, torch.full_like(k, Z))
        use[isgen] = Z; use[isor] = zt[isor]
        o, u = env.obs(s); u = torch.from_numpy(u); f = gen_pol.conv(torch.from_numpy(o)); lp = torch.empty(N, 6)     # all policies share the frozen conv layers
        for j in range(Z + 1):
            q = torch.nonzero(use == j)[:, 0]
            if len(q): lp[q] = (gen_pol if j == Z else spec[j]).logp(f[q], u[q])
        acts[ii, s] = sim.sample(lp, gen).numpy()
        o2, u2 = env.obs(1 - s); o2, u2 = torch.from_numpy(o2), torch.from_numpy(u2); need = torch.from_numpy(np.flatnonzero(c == own))
        pl = torch.stack([p(o2[need], u2[need])[0] for p in pn], 1)                       # (own games, types, 6)
        for j, p in enumerate(pn):
            q = np.flatnonzero(z == j); acts[q, 1 - s[q]] = sim.sample(p(o2[q], u2[q])[0], gen).numpy()
        ap = torch.from_numpy(acts[need.numpy(), 1 - s[need.numpy()]])
        L[need] = torch.log((1 - hazard) * torch.softmax(L[need], 1) + hazard / Z)
        L[need] += torch.log((1 - eps) * pl.gather(2, ap[:, None, None].expand(-1, Z, 1))[:, :, 0].exp() + eps / 6)
        rew, _ = env.step(acts); score[:, t * 4 // sim.T] += rew
        w = need; right[t] = ((L[w].argmax(1) == zt[w]).float().mean(), (torch.softmax(L[w], 1).max(1)[0] > conf).float().mean())
    return dict(partner=np.array(names)[z], seat=s, cond=np.array(conds)[c], rep=r, score=score.sum(1), quarter=score, right=right)


def job(a):
    layout, n, part = a; names = list(SP.pool_of(layout, POOLNAME)); f = os.path.join(OUT, f"{layout}-{POOLNAME}-adaptive-0-{part}.npz")
    if not os.path.exists(f):
        np.savez_compressed(f, **run(layout, names, n, zlib.crc32(f"ad{layout}{part}".encode()) & 0x7fffffff))
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=["random1"]); ap.add_argument("-n", type=int, default=4); ap.add_argument("--parts", type=int, default=6); ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t = time.time()
    with Pool(A.procs) as p:
        for f in p.imap_unordered(job, [(l, A.n, k) for l in A.layouts for k in range(A.parts)]): print(os.path.basename(f), f"{time.time()-t:.0f}s", flush=True)
