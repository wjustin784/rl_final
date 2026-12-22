"""Memory transplant experiment.

For one frozen ego with a GRU, the games of all conditions run side by side in one batch, so at every
step the memory of any game can be handed to any other game.

  own    the ego keeps its own memory (normal play). These games are also the memory donors.
  same   at every step the memory entering the GRU comes from ANOTHER game with the SAME partner
  other  ... from another game with a DIFFERENT partner of the pool
  wipe   the memory is zeroed before every step
  ghost  own memory, but the partner the ego SEES right now (position, orientation, held object) is
         taken from another game with a different partner: positive control for "reacting to the present"

  same_late, other_late  like same and other, but the donor's memory is 20 to 80 steps old (one random lag per game, equal
         in both), so it no longer fits the moment of the game. Checks that "same" does not win merely because two
         games with one partner run in step

same - other = value of partner-specific memory (in-episode adaptation to who the partner is)
own  - same  = value of memory about this very game (own plan, hidden pot contents, ...)
Donors are games of the same ego, seat and time step, so transplanted memories are in-distribution.
"""
import argparse, os, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim
import partners as PP

CONDS = ["own", "same", "other", "wipe", "ghost"]


def ghost(o, gi, gd):
    """replace the partner seen in games gi by the partner seen in games gd (in place)"""
    x, y = o[gi], o[gd]
    x[:, 17:20] *= 1 - x[:, 1:2]
    x[:, 17:20] += y[:, 17:20] * y[:, 1:2]
    x[:, 1] = y[:, 1]; x[:, 6:10] = y[:, 6:10]
    o[gi] = x


@torch.inference_mode()
def run(layout, ego, partners, n, seed, conds=CONDS, T=sim.T, probe_times=()):
    """n games per partner x seat x condition; one array entry per game."""
    torch.set_num_threads(1)
    names = list(partners)
    pnets = [partners[k] for k in names]
    Z, S, Q = len(names), 2, len(conds)
    z, s, c, r = [a.ravel() for a in np.meshgrid(np.arange(Z), np.arange(S), np.arange(Q), np.arange(n), indexing="ij")]
    N = len(z)
    idx = lambda zz, ss, cc, rr: ((zz * S + ss) * Q + cc) * n + rr
    env = sim.BatchEnv(layout, N)
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    own = conds.index("own")
    donor = np.arange(N)
    for q, name in enumerate(conds):
        m = c == q
        if name in ("same", "same_late"):
            donor[m] = idx(z[m], s[m], own, r[m])
        elif name in ("other", "other_late"):
            donor[m] = idx((z[m] + rng.integers(1, Z, size=m.sum())) % Z, s[m], own, r[m])
    gi = np.flatnonzero(c == conds.index("ghost")) if "ghost" in conds else np.zeros(0, int)
    gd = idx((z[gi] + rng.integers(1, Z, size=len(gi))) % Z, s[gi], own, r[gi])
    late = np.flatnonzero([conds[q].endswith("_late") for q in c])
    if len(late):
        lag = torch.from_numpy(rng.integers(20, 81, n)[r[late]]); past = torch.zeros(81, N, 64); dl = torch.from_numpy(donor[late]); tl = torch.from_numpy(late)
    donor = torch.from_numpy(donor)
    wipe = torch.from_numpy(c == conds.index("wipe")) if "wipe" in conds else None
    h = torch.zeros(N, 64)
    score = np.zeros((N, 4))   # by quarter of the episode
    acts = np.zeros((N, 2), np.int64)
    ii = np.arange(N)
    slices = [slice(k * S * Q * n, (k + 1) * S * Q * n) for k in range(Z)]
    for p, sl in zip(pnets, slices):
        p.start(sl.stop - sl.start, gen)
    snaps = []
    ev = None
    for t in range(T):
        o, u = env.obs(s); o2, u2 = env.obs(1 - s)
        if len(gi):
            ghost(o, gi, gd)
        h_in = None
        if ego.memory:
            h_in = h[donor]
            if wipe is not None:
                h_in[wipe] = 0
            if len(late):
                past[t % 81] = h; h_in[tl] = torch.where((lag <= t)[:, None], past[(t - lag) % 81, dl], h[tl])
        lp, h = ego(torch.from_numpy(o), torch.from_numpy(u), h_in)
        acts[ii, s] = sim.sample(lp, gen).numpy()
        for p, sl in zip(pnets, slices):
            e = None if ev is None else ev[ii[sl], 1 - s[sl]]
            acts[ii[sl], 1 - s[sl]] = p.act(torch.from_numpy(o2[sl]), torch.from_numpy(u2[sl]), gen, e)
        rew, ev = env.step(acts)
        score[:, t * 4 // T] += rew
        if t + 1 in probe_times:
            snaps.append(h[torch.from_numpy(c == own)].numpy().copy())
    return dict(partner=np.array(names)[z], seat=s, cond=np.array(conds)[c], rep=r, score=score.sum(1), quarter=score, snaps=snaps)


def job(a):
    layout, method, seed, pool, n, part, out = a
    f = os.path.join(out, f"{layout}-{pool}-{method}-{seed}-{part}.npz")
    if os.path.exists(f):
        return f, 0
    t0 = time.time()
    conds = CONDS if method in sim.MEMORY else ["own", "ghost"]
    if out.endswith("late"): conds = ["own", "same_late", "other_late"]
    k = zlib.crc32(f"{layout}|{method}|{seed}|{pool}|{part}".encode()) & 0x7fffffff
    d = run(layout, sim.net(sim.ego_path(layout, method, seed)), PP.pool(layout, pool, seed), n, k, conds)
    d.pop("snaps")
    np.savez_compressed(f + ".tmp.npz", **d)
    os.replace(f + ".tmp.npz", f)
    return f, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", nargs="+", default=sim.LAYOUTS)
    ap.add_argument("--methods", nargs="+", default=sim.METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=sim.SEEDS)
    ap.add_argument("--pools", nargs="+", default=["R"])
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--parts", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(sim.HERE, "results", "transplant"))
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    jobs = [(l, m, s, q, A.n, p, A.out) for p in range(*A.parts) for q in A.pools for l in A.layouts for s in A.seeds for m in A.methods]
    t = time.time()
    with Pool(A.procs) as pool:
        for i, (f, dt) in enumerate(pool.imap_unordered(job, jobs)):
            print(f"{i+1}/{len(jobs)} {os.path.basename(f)} {dt:.0f}s total {time.time()-t:.0f}s", flush=True)
    print("DONE", flush=True)
