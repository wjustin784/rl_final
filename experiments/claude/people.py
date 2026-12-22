"""Is it worth knowing WHICH PERSON you play with? The specialist-versus-merged comparison with clones of 6 individual people per map.

specialists   PPO against one clone each (specialist.py, same settings as for the official partners)
merged        one network without memory that imitates all six specialists (distill.py, window 0)
matrix        every specialist with every clone, and the merged network with every clone (fresh games)
"""
import os, sys, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP, distill as D
from adaptive import load_policy
OUT = os.path.join(sim.HERE, "results", "people")


def merge(l):
    f = f"{OUT}/{l}-merged.pt"
    if not os.path.exists(f): s, c, k = D.train(l, 0, 1, 12, 24, 6, log=f"{l} people", pool="H"); torch.save(dict(state=s.state_dict(), curve=c, loss=k), f)
    return l


def cell(a):
    l, who, n = a; torch.set_num_threads(1); P = [sim.net(p) for p in SP.pool_of(l, "H").values()]; gen = torch.Generator().manual_seed(zlib.crc32(f"people{a}".encode()) & 0x7fffffff)
    if who == "merged":
        G = load_policy(f"{SP.OUT}/{l}-generalist.pt"); pol = D.Student(G.base, list(G.fc), True); pol.load_state_dict(torch.load(f"{OUT}/{l}-merged.pt", weights_only=True)["state"]); pol.requires_grad_(False)
        pol.logp = lambda f, u: pol.step(f, u, torch.zeros(len(f), 64))[0]
    elif who == "start": pol = SP.Policy(sim.net(sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1]))))
    else: pol = load_policy(f"{SP.OUT}/{l}-{who}.pt")
    return SP.rollout(l, pol, P, n, gen, keep=False)[0].reshape(len(P), n)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time(); J = []
    for l in sim.LAYOUTS: J += [(l, sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1])), k, {k: v}, 48, 20, SP.OUT) for k, v in SP.pool_of(l, "H").items()]
    with Pool(6) as p:
        for f, dt, r in p.imap_unordered(SP.job, J): print(os.path.basename(f), f"{dt:.0f}s", "start %.0f -> final %.0f" % r if r else "", f"total {time.time()-t:.0f}s", flush=True)
        for l in p.imap_unordered(merge, sim.LAYOUTS): print("merged", l, f"{time.time()-t:.0f}s", flush=True)
        for l in sim.LAYOUTS:
            c = list(SP.pool_of(l, "H")); rows = c + ["merged", "start"]; m = np.stack(p.map(cell, [(l, w, 40) for w in rows], chunksize=1)); np.savez_compressed(f"{OUT}/{l}.npz", m=m, rows=rows, cols=c); k = len(c); q = m.mean(2); d = np.diag(q[:k])
            print(f"{l}: specialists {d.mean():.1f}  merged {q[k].mean():.1f}  start {q[k+1].mean():.1f}  wrong person {(q[:k].sum()-d.sum())/(k*k-k):.1f}  {time.time()-t:.0f}s", flush=True)
    print("PEOPLE DONE")
