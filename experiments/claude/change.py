"""The partner changes in the middle of the game: how much does the old memory cost, and for how long?

Partner A plays the first 200 steps, partner B the rest. At the moment of the change the memory of the ego is set ONCE:
  keep     its own memory (it has just played 200 steps with A)
  new      the memory of another game that was played with B: right partner
  old      the memory of another game that was played with A: wrong partner
  forget   zero, as at the start of a game
Afterwards the ego runs on its own memory again. All four versions start from the same state and share their random numbers.
new - old = what it costs to remember the previous partner instead of the current one. Both memories are foreign, so nothing else
differs, and the agent is never weakened as it is when memory is erased at every step."""
import argparse, os, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim
OUT = os.path.join(sim.HERE, "results", "change"); CONDS = ["keep", "new", "old", "forget"]


@torch.inference_mode()
def run(layout, ego, nets, n, seed, conds=CONDS, at=200, bins=4):
    torch.set_num_threads(1); Z, K = len(nets), len(conds); z, s, r = [x.ravel() for x in np.meshgrid(np.arange(Z), [0, 1], np.arange(n), indexing="ij")]; N = len(z); idx = lambda a, b, c: (a * 2 + b) * n + c
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed); zb = (z + rng.integers(1, Z, N)) % Z

    def step(env, h, who, seat, k):
        gum = -torch.log(-torch.log(torch.rand(2, N, 6, generator=gen).clamp_(1e-9, 1 - 1e-7))).repeat(1, k, 1); ii = np.arange(N * k); a = np.zeros((N * k, 2), np.int64)      # the versions of one game share their random numbers
        o, u = env.obs(seat); lp, h = ego(torch.from_numpy(o), torch.from_numpy(u), h); a[ii, seat] = (lp + gum[0]).argmax(1).numpy()
        o, u = env.obs(1 - seat); o, u = torch.from_numpy(o), torch.from_numpy(u); lq = torch.empty(N * k, 6)
        for j in range(Z): q = np.flatnonzero(who == j); lq[q] = nets[j](o[q], u[q])[0]
        a[ii, 1 - seat] = (lq + gum[1]).argmax(1).numpy(); return h, env.step(a)[0].copy()

    env = sim.BatchEnv(layout, N); h = torch.zeros(N, 64); first = np.zeros(N)
    for _ in range(at): h, rew = step(env, h, z, s, 1); first += rew
    mem = dict(keep=h, new=h[torch.from_numpy(idx(zb, s, r))], old=h[torch.from_numpy(idx(z, s, (r + 1) % n))], forget=torch.zeros_like(h))
    e2 = sim.BatchEnv(layout, N * K); e2.s[:] = np.tile(env.s, (K, 1)); h = torch.cat([mem[c] for c in conds]); score = np.zeros((N * K, bins))
    for t in range(sim.T - at): h, rew = step(e2, h, np.tile(zb, K), np.tile(s, K), K); score[:, t * bins // (sim.T - at)] += rew
    return dict(a=np.tile(z, K), b=np.tile(zb, K), seat=np.tile(s, K), game=np.tile(np.arange(N), K), cond=np.repeat(conds, N), score=score, first=np.tile(first, K))


def job(a):
    layout, method, seed, n, part = a; f = f"{OUT}/{layout}-R-{method}-{seed}-{part}.npz"; t = time.time()
    if not os.path.exists(f):
        d = run(layout, sim.net(sim.ego_path(layout, method, seed)), [sim.net(p) for p in sim.R_pool(layout).values()], n, zlib.crc32(f"change{a}".encode()) & 0x7fffffff); np.savez_compressed(f + ".tmp.npz", **d); os.replace(f + ".tmp.npz", f)
    return f, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=sim.LAYOUTS); ap.add_argument("--methods", nargs="+", default=["hsp"] + [m for m in sim.MEMORY if m != "hsp"]); ap.add_argument("--seeds", type=int, nargs="+", default=sim.SEEDS); ap.add_argument("-n", type=int, default=5); ap.add_argument("--parts", type=int, nargs=2, default=[0, 1]); ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t = time.time(); J = [(l, m, s, A.n, p) for p in range(*A.parts) for m in A.methods for l in A.layouts for s in A.seeds]
    with Pool(A.procs) as pool:
        for i, (f, dt) in enumerate(pool.imap_unordered(job, J)): print(f"{i+1}/{len(J)} {os.path.basename(f)} {dt:.0f}s total {time.time()-t:.0f}s", flush=True)
