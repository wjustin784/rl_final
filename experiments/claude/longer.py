"""Is the ceiling too low? The specialists were still improving when their training ended.

Every specialist of one map is trained for as long again (20 more iterations, PREREG.md 16:35), then all of them are merged into a
new network without memory with the same recipe, and both are compared on fresh games. If the share that the merged network reaches
stays the same, the conclusion does not depend on how long the specialists were trained.
python longer.py specialists [processes] | merge | matrix"""
import os, sys, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP, distill as D
from adaptive import load_policy
OUT, L, OLD = os.path.join(sim.HERE, "results", "longer"), os.environ.get("MAP", "random1"), SP.OUT


def spec(k):
    f, t = f"{OUT}/{L}-{k}.pt", time.time()
    if os.path.exists(f): return k, None, None, 0
    init = sim.ego_path(L, SP.INIT[L][:-1], int(SP.INIT[L][-1])); part = SP.pool_of(L, "R")[k]; seed = zlib.crc32(f"longer{L}{k}".encode()) & 0x7fffffff
    pol, curve = SP.train(L, init, [part], 48, 20, seed, lr=3e-4, start=f"{OLD}/{L}-{k}.pt"); torch.save(dict(init=init, fc=[p.data for p in pol.fc], curve=[float(c) for c in curve], parts=[k]), f)
    return k, float(np.mean(curve[:2])), float(np.mean(curve[-5:])), time.time() - t


def cell(a):
    who, n, i = a; torch.set_num_threads(1); P = [sim.net(p) for p in SP.pool_of(L, "R").values()]; gen = torch.Generator().manual_seed(zlib.crc32(f"longer{L}{who}{n}{i}".encode()) & 0x7fffffff)
    if who.startswith("merged"):                                     # merged_old: the merged network of the shorter specialists, on the same fresh games
        if who == "merged_old": pol = D.load(L, 0, 1)
        else: G = load_policy(f"{OLD}/{L}-generalist.pt"); pol = D.Student(G.base, list(G.fc), True); pol.load_state_dict(torch.load(f"{OUT}/{L}-merged.pt", weights_only=True)["state"]); pol.requires_grad_(False)
        pol.logp = lambda f, u: pol.step(f, u, torch.zeros(len(f), 64))[0]
        return SP.rollout(L, pol, P, n, gen, keep=False)[0].reshape(len(P), n)
    k = who.split(":")[1]; j = list(SP.pool_of(L, "R")).index(k); return SP.rollout(L, load_policy(f"{OUT if who.startswith('long') else OLD}/{L}-{k}.pt"), [P[j]], n, gen, keep=False)[0]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time(); what = sys.argv[1]; K = list(SP.pool_of(L, "R"))
    if what == "specialists":
        with Pool(int(sys.argv[2])) as p:
            for k, a, b, dt in p.imap_unordered(spec, K): print(k, "start", a, "last five", b, f"{dt:.0f}s total {time.time()-t:.0f}s", flush=True)
    if what == "merge":
        g = f"{OUT}/{L}-generalist.pt"; os.path.exists(g) or os.symlink(f"{OLD}/{L}-generalist.pt", g); SP.OUT = OUT; s, c, k = D.train(L, 0, 1, 12, 24, 6, log=f"{L} longer", pool="R"); torch.save(dict(state=s.state_dict(), curve=c, loss=k), f"{OUT}/{L}-merged.pt")
    if what == "matrix":
        with Pool(3) as p: r = dict(zip(["merged", "merged_old"] + [f"{a}:{k}" for a in ("long", "short") for k in K], p.map(cell, [(w, 160, 0) for w in ("merged", "merged_old")] + [(f"{a}:{k}", 160, 0) for a in ("long", "short") for k in K], chunksize=1)))
        a, b = [np.stack([r[f"{q}:{k}"] for k in K]) for q in ("long", "short")]; np.savez_compressed(f"{OUT}/{L}.npz", long=a, short=b, merged_long=r["merged"], merged_short=r["merged_old"], cols=K)
        print(f"{L}: specialists {b.mean():.1f} -> {a.mean():.1f}, merged {r['merged_old'].mean():.1f} -> {r['merged'].mean():.1f}, share {100*r['merged_old'].mean()/b.mean():.1f}% -> {100*r['merged'].mean()/a.mean():.1f}%  {time.time()-t:.0f}s")
    print(what.upper(), "DONE", flush=True)
