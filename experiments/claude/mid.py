"""New partners for finding 4: what is knowing each HALF-TRAINED official partner worth, and does HSP's lead follow it there too?

The recipe of the fully trained partners: one specialist per partner (specialist.py), one network without memory that imitates all
specialists (distill.py, window 0; here it goes on from the merged network of the fully trained versions, 6 rounds), fresh games for the comparison. The prediction was written down before the first run (PREREG.md, 16:21).

python mid.py specialists [processes]     can be started several times at once: every job is claimed by one process
python mid.py merge                       three processes, one per map
python mid.py matrix [maps]               every specialist with its partner, the merged network with all partners -> results/mid/<map>.npz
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
    """who: "merged" plays with all ten partners (n games each), a specialist only with its own partner (2n games)"""
    l, who, n, i, out = a; torch.set_num_threads(1); R = SP.pool_of(l, "M"); gen = torch.Generator().manual_seed(zlib.crc32(f"mid{l}{who}{n}{i}".encode()) & 0x7fffffff)
    if who != "merged": return SP.rollout(l, load_policy(f"{SP.OUT}/{l}-{who}.pt"), [sim.net(R[who])], 2 * n, gen, keep=False)[0]
    G = load_policy(f"{SP.OUT}/{l}-generalist.pt"); pol = D.Student(G.base, list(G.fc), True); pol.load_state_dict(torch.load(f"{out}/{l}-merged.pt", weights_only=True)["state"]); pol.requires_grad_(False)
    pol.logp = lambda f, u: pol.step(f, u, torch.zeros(len(f), 64))[0]; return SP.rollout(l, pol, [sim.net(p) for p in R.values()], n, gen, keep=False)[0].reshape(len(R), n)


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
        with Pool(int(os.environ.get("PROCS", 6))) as p:
            for l in sys.argv[2:] or sim.LAYOUTS:
                if os.path.exists(f"{OUT}/{l}.npz"): continue
                c = list(SP.pool_of(l, "M")); r = p.map(cell, [(l, "merged", 40, i, OUT) for i in range(2)] + [(l, w, 40, 0, OUT) for w in c], chunksize=1); g = np.concatenate(r[:2], 1); q = np.stack(r[2:])
                m = np.full((len(c), len(c), q.shape[1]), np.nan); m[np.arange(len(c)), np.arange(len(c))] = q          # specialists with the wrong partner were not played
                np.savez_compressed(f"{OUT}/{l}.npz", m=m, merged=g, cols=c); print(f"{l}: specialists {q.mean():.1f}  merged {g.mean():.1f}  {time.time()-t:.0f}s", flush=True)
    print(what.upper(), "DONE", flush=True)
