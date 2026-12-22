"""Every specialist (and the generalist) with every partner of the pool: do best responses transfer?"""
import os, sys, time, zlib, numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP
from adaptive import load_policy

def job(a):
    layout, pool, name, n = a; torch.set_num_threads(1); P = SP.pool_of(layout, pool); gen = torch.Generator().manual_seed(zlib.crc32(f"mx{a}".encode()) & 0x7fffffff)
    pol = load_policy(os.path.join(SP.OUT, f"{layout}-{name}.pt")) if name != "init" else SP.Policy(sim.net(torch.load(os.path.join(SP.OUT, f"{layout}-{list(P)[0]}.pt"), weights_only=True)["init"]))
    return SP.rollout(layout, pol, [sim.net(p) for p in P.values()], n, gen, keep=False)[0].reshape(len(P), n)

if __name__ == "__main__":
    layout, pool, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); P = list(SP.pool_of(layout, pool)); g = "generalist" if pool == "R" else f"generalist_{pool}"; rows = P + [g, "init"]; t = time.time()
    with Pool(6) as p: m = np.stack(p.map(job, [(layout, pool, k, n) for k in rows], chunksize=1))
    np.savez_compressed(os.path.join(SP.OUT, f"matrix-{layout}-{pool}.npz"), m=m, rows=rows, cols=P); k = len(P); mm = m.mean(2); d = np.diag(mm[:k])
    print(f"{layout} {pool}: specialists {d.mean():.1f}  generalist {mm[k].mean():.1f}  start policy {mm[k+1].mean():.1f}  specialist with a wrong partner {(mm[:k].sum()-d.sum())/(k*k-k):.1f}  {time.time()-t:.0f}s")
