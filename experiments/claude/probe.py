"""Does the memory KNOW the partner, and does the policy USE that knowledge?

know  a linear read-out predicts which of the 20 partners is playing, from the GRU memory after t steps
      (compared with the same read-out from the current frame's features; chance = 5%)
use   on the very same observations, how much do the action probabilities change when the memory is swapped
      with a game of the same / a different partner? (total variation distance)
"""
import os, sys, time, zlib
import numpy as np, torch
import torch.nn.functional as F
from multiprocessing import Pool
import sim

OUT = os.path.join(sim.HERE, "results", "probe"); TIMES = [10, 25, 50, 100, 200, 300, 400]


def decode(X, y, g, folds=5, l2=1e-2):
    """cross-validated accuracy of multinomial logistic regression; folds are split by game"""
    X = torch.tensor((X - X.mean(0)) / (X.std(0) + 1e-6), dtype=torch.float32); y = torch.tensor(y); K = int(y.max()) + 1; ok = 0
    for f in range(folds):
        te = torch.tensor(g % folds == f); W = torch.zeros(X.shape[1], K, requires_grad=True); b = torch.zeros(K, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=60)
        def cl():
            opt.zero_grad(); l = F.cross_entropy(X[~te] @ W + b, y[~te]) + l2 * (W ** 2).sum(); l.backward(); return l
        opt.step(cl); ok += ((X[te] @ W + b).argmax(1) == y[te]).sum().item()
    return ok / len(y)


def job(a):
    layout, method, seed, n = a; f = os.path.join(OUT, f"{layout}-R-{method}-{seed}.npz")
    if os.path.exists(f): return f
    torch.set_num_threads(1); k = zlib.crc32(f"probe{a}".encode()) & 0x7fffffff; gen = torch.Generator().manual_seed(k); rng = np.random.default_rng(k)
    ego = sim.net(sim.ego_path(layout, method, seed)); R = [sim.net(p) for p in sim.R_pool(layout).values()]; Z = len(R)
    z, s, r = [x.ravel() for x in np.meshgrid(np.arange(Z), [0, 1], np.arange(n), indexing="ij")]; N = len(z); ii = np.arange(N); idx = lambda a, b, c: (a * 2 + b) * n + c
    same = torch.from_numpy(idx(z, s, (r + 1) % n)); other = torch.from_numpy(idx((z + rng.integers(1, Z, N)) % Z, s, r))
    env = sim.BatchEnv(layout, N); h = torch.zeros(N, 64); acts = np.zeros((N, 2), np.int64); tv = torch.zeros(3, N); H, X = [], []
    with torch.inference_mode():
        for t in range(sim.T):
            o, u = env.obs(s); u = torch.from_numpy(u); x = ego.features(torch.from_numpy(o))
            def pol(hin):
                hn = ego.gru(x, hin); return hn, F.log_softmax(ego.head(F.layer_norm(hn, (64,), *ego.gn), u), 1)
            hn, lp = pol(h); p = lp.exp()
            for j, d in enumerate((h[same], h[other], torch.zeros_like(h))): tv[j] += (pol(d)[1].exp() - p).abs().sum(1) / 2
            h = hn; acts[ii, s] = sim.sample(lp, gen).numpy(); o2, u2 = env.obs(1 - s); m = 2 * n
            for j, net in enumerate(R):
                sl = slice(j * m, (j + 1) * m); acts[ii[sl], 1 - s[sl]] = sim.sample(net(torch.from_numpy(o2[sl]), torch.from_numpy(u2[sl]))[0], gen).numpy()
            env.step(acts)
            if t + 1 in TIMES: H.append(h.numpy().copy()); X.append(x.numpy().copy())
    acc = [[decode(q[i], z, r) for i in range(len(TIMES))] for q in (H, X)]
    np.savez_compressed(f, acc=acc, times=TIMES, tv=(tv / sim.T).numpy(), partner=z, seat=s); return f


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); L = sys.argv[1:] or sim.LAYOUTS; t = time.time()
    with Pool(int(os.environ.get("PROCS", 6))) as p:
        for i, f in enumerate(p.imap_unordered(job, [(l, m, s, 10) for l in L for s in sim.SEEDS[:2] for m in sim.MEMORY])): print(i + 1, os.path.basename(f), f"{time.time()-t:.0f}s", flush=True)
