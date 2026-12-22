"""Cross-play payoff matrices: every candidate policy with every partner (both seats).

Used for (1) the headroom of a partner pool and (2) the offline payoff table of the adaptive agent.
Partners in R are used for evaluation only; the 'types' are bias agents whose ids do not occur in R.
"""
import argparse, os, re, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim

OUT = os.path.join(sim.HERE, "results", "payoff")


def types_of(layout, n_ids=30):
    """training types: bias agents (mid + final) with ids that are not in the evaluation pool R"""
    used = {int(re.search(r"hsp(\d+)_", p).group(1)) for p in sim.R_pool(layout).values()}
    free = [i for i in sim.bias_ids(layout) if i not in used]
    ids = np.sort(np.random.default_rng(zlib.crc32(layout.encode())).choice(free, n_ids, replace=False))
    return {f"b{i}_{k}": f"{layout}/hsp/s1/hsp/hsp{i}_{k}_w0_actor.pt" for i in ids for k in ("mid", "final")}


def egos_of(layout):
    return {f"{m}{s}": sim.ego_path(layout, m, s) for m in sim.METHODS for s in sim.SEEDS}


def candidates_of(layout):
    c = egos_of(layout)
    c.update({f"spx{s}": f"{layout}/fcp/s1/sp/sp{s}_final_actor.pt" for s in range(6, 16)})
    c.update(types_of(layout))
    return c


@torch.inference_mode()
def cross(a):
    layout, cands, parts, reps, seed = a
    torch.set_num_threads(1)
    cn, pn = [sim.net(p) for p in cands], [sim.net(p) for p in parts]
    A, B = len(cn), len(pn)
    c, p, s, r = [x.ravel() for x in np.meshgrid(np.arange(A), np.arange(B), [0, 1], np.arange(reps), indexing="ij")]
    N = len(c); ii = np.arange(N)
    pi = [np.flatnonzero(p == k) for k in range(B)]
    k0 = B * 2 * reps
    env = sim.BatchEnv(layout, N); gen = torch.Generator().manual_seed(seed)
    h = torch.zeros(N, 64); score = np.zeros(N); acts = np.zeros((N, 2), np.int64)
    order = np.concatenate(pi); inv = np.argsort(order)
    for t in range(sim.T):
        o, u = env.obs(s); o, u = torch.from_numpy(o), torch.from_numpy(u)
        lp = torch.empty(N, 6)
        for k, net in enumerate(cn):
            sl = slice(k * k0, (k + 1) * k0)
            lp[sl], hh = net(o[sl], u[sl], h[sl])
            if net.memory: h[sl] = hh
        acts[ii, s] = sim.sample(lp, gen).numpy()
        o, u = env.obs(1 - s); o, u = torch.from_numpy(o), torch.from_numpy(u)
        for k, net in enumerate(pn):
            lp[pi[k]] = net(o[pi[k]], u[pi[k]])[0]
        acts[ii, 1 - s] = sim.sample(lp, gen).numpy()
        rew, _ = env.step(acts); score += rew
    return score.reshape(A, B, 2, reps)


def matrix(layout, cands, parts, reps, tag, procs=6, block=9):
    """dict name->path for both sides. Cached in results/payoff/<layout>-<tag>.npz"""
    os.makedirs(OUT, exist_ok=True)
    f = os.path.join(OUT, f"{layout}-{tag}.npz")
    if os.path.exists(f):
        return np.load(f)
    t = time.time(); cl = list(cands)
    jobs = [(layout, [cands[k] for k in cl[i:i + block]], list(parts.values()), reps, zlib.crc32(f"{layout}{tag}{i}".encode()) & 0x7fffffff)
            for i in range(0, len(cl), block)]
    with Pool(procs) as pool:
        m = np.concatenate(pool.map(cross, jobs, chunksize=1))
    np.savez_compressed(f, m=m.astype(np.float32), cands=cl, parts=list(parts))
    print(layout, tag, m.shape, m.size, "games %.0fs" % (time.time() - t), flush=True)
    return np.load(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=sim.LAYOUTS); ap.add_argument("--what", nargs="+", default=["R", "types"])
    A = ap.parse_args()
    for w in A.what:
        for l in A.layouts:
            if w == "R":
                matrix(l, candidates_of(l), sim.R_pool(l), 3, "R-screen")
            if w == "types":
                matrix(l, egos_of(l), types_of(l), 2, "types-egos")
