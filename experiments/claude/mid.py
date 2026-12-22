"""New partners for finding 4: what is knowing each HALF-TRAINED official partner worth, and does HSP's lead follow it there too?

The recipe of the fully trained partners: one specialist per partner (specialist.py), one network without memory that imitates all
specialists (distill.py, window 0; here it goes on from the merged network of the fully trained versions, 6 rounds), fresh games for the comparison. The prediction was written down before the first run (PREREG.md, 16:21).

python mid.py specialists [processes]     can be started several times at once: every job is claimed by one process
python mid.py merge                       three processes, one per map
python mid.py matrix                      every specialist and the merged network with every partner -> results/mid/<map>.npz
"""
import os, sys, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP, distill as D
from adaptive import load_policy
OUT = os.path.join(sim.HERE, "results", "mid")


def spec(a):
    l, k, g, it, out = a; f = os.path.join(out, f"{l}-{k}.pt")
    if os.path.exists(f): return f, 0, None
    try: os.close(os.open(f + ".claim", os.O_CREAT | os.O_EXCL))
    except FileExistsError: return f, 0, None
    r = SP.job((l, sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1])), k, {k: SP.pool_of(l, "M")[k]}, g, it, out)); os.remove(f + ".claim"); return r


def merge(a):
    l, rounds, g, out = a; f = f"{out}/{l}-merged.pt"
    if not os.path.exists(f): s, c, k = D.train(l, 0, 1, rounds, g, 6, log=f"{l} mid", pool="M", start=torch.load(D.path(l, 0, 1), weights_only=True)["state"]); torch.save(dict(state=s.state_dict(), curve=c, loss=k), f)
    return l


def cell(a):
    l, who, n, i, out = a; torch.set_num_threads(1); P = [sim.net(p) for p in SP.pool_of(l, "M").values()]; gen = torch.Generator().manual_seed(zlib.crc32(f"mid{l}{who}{n}{i}".encode()) & 0x7fffffff)
    if who == "merged":
        G = load_policy(f"{SP.OUT}/{l}-generalist.pt"); pol = D.Student(G.base, list(G.fc), True); pol.load_state_dict(torch.load(f"{out}/{l}-merged.pt", weights_only=True)["state"]); pol.requires_grad_(False)
        pol.logp = lambda f, u: pol.step(f, u, torch.zeros(len(f), 64))[0]
    else: pol = load_policy(f"{SP.OUT}/{l}-{who}.pt")
    return SP.rollout(l, pol, P, n, gen, keep=False)[0].reshape(len(P), n)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); t = time.time(); what = sys.argv[1]
    if what == "specialists":
        J = [(l, k, 48, 20, SP.OUT) for k in SP.pool_of("random1", "M") for l in reversed(sim.LAYOUTS)]
        with Pool(int(sys.argv[2])) as p:
            for f, dt, r in p.imap_unordered(spec, J):
                if r: print(os.path.basename(f), f"{dt:.0f}s", "start %.0f -> final %.0f" % r, f"total {time.time()-t:.0f}s", flush=True)
    if what == "merge":
        with Pool(3) as p:
            for l in p.imap_unordered(merge, [(l, 6, 24, OUT) for l in reversed(sim.LAYOUTS)]): print("merged", l, f"{time.time()-t:.0f}s", flush=True)
    if what == "matrix":
        with Pool(6) as p:
            for l in sim.LAYOUTS:
                c = list(SP.pool_of(l, "M")); r = p.map(cell, [(l, w, 40, 0, OUT) for w in c] + [(l, "merged", 40, i, OUT) for i in range(4)], chunksize=1); m = np.stack(r[:len(c)]); g = np.concatenate(r[len(c):], 1); np.savez_compressed(f"{OUT}/{l}.npz", m=m, merged=g, cols=c)
                q = m.mean(2); d = np.diag(q); print(f"{l}: specialists {d.mean():.1f}  merged {g.mean():.1f}  wrong specialist {(q.sum()-d.sum())/(len(c)**2-len(c)):.1f}  {time.time()-t:.0f}s", flush=True)
    print(what.upper(), "DONE", flush=True)
