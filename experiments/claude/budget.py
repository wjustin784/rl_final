"""Does the headroom survive longer training? (2026-12-23 afternoon). python budget.py <stage>, order in budget.sh. Finished pieces are skipped.
The PPO generalist was still improving when its training stopped (rerun2: twice as long, without memory, 254.6 points against 250.4 for the specialists). So both sides are trained for longer, 3 runs each.
train    generalist 2x: 30 more iterations; specialists 2x: 20 more iterations (recipe of longer.py: PPO goes on from the old weights with lr 3e-4)
train4   generalist 4x: 60 more iterations. Now it has played as many games with every partner as a 2x specialist (1,920)
eval     80 new games per partner for every network (eval4: for the generalist 4x)
wrong    every specialist 2x with the partners of the others (not in budget.sh, started by hand after eval4)
s2       the S2 oracle at five speeds of partner changes with the 2x and 4x networks"""
import os, sys, time
import numpy as np, torch
from multiprocessing import Pool
import rerun as R, sim, specialist as SP
from adaptive import load_policy
L3, TEST, crc, save = sim.LAYOUTS, R.TEST, R.crc, R.save; OUT = f"{R.RES}/{R.PRE}budget"; RUNS = [1] if TEST else [1, 2, 3]; OLD = R.where; FIN = lambda l: list(SP.pool_of(l, "R"))


def path(l, k, r, x):
    """weights of network k ('generalist' or a partner), run r, trained x times as long"""
    if x == 1: return OLD(l, k, r)
    old = f"{sim.HERE}/results/longer/{l}-{k}.pt"; return old if x == 2 and r == 1 and k != "generalist" and os.path.exists(old) and not TEST else f"{OUT}/{l}-{k}-{x}x-{r}.pt"


def train(a):
    l, k, r, x = a; f = path(l, k, r, x)
    if os.path.exists(f): return
    P = SP.pool_of(l, "R"); gen = k == "generalist"; init = sim.ego_path(l, SP.INIT[l][:-1], int(SP.INIT[l][-1])); start = path(l, k, r, 1 if TEST else x // 2)
    pol, curve = SP.train(l, init, list(P.values()) if gen else [P[k]], 2 if TEST else 16 if gen else 48, 2 if TEST else (30 if gen else 20) * x // 2, crc("budget", *a), lr=3e-4, start=start)
    os.makedirs(OUT, exist_ok=True); torch.save(dict(init=init, fc=[p.data for p in pol.fc], curve=[float(c) for c in curve], parts=list(P) if gen else [k]), f)


def evaluate(a):
    l, k, r, x = a; f = f"{OUT}/eval-{l}-{k}-{x}x-{r}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); P = SP.pool_of(l, "R"); K = list(P) if k == "generalist" else [k]; n = 2 if TEST else 80
    save(f, score=SP.rollout(l, load_policy(path(l, k, r, x)), [sim.net(P[q]) for q in K], n, torch.Generator().manual_seed(crc("budget eval", *a)), keep=False)[0].reshape(len(K), n), partner=np.array(K))


def wrong(a):
    """every specialist 2x with the nine partners it was not trained with, 4 games each (as in rerun.py)"""
    l, k, r = a; f = f"{OUT}/wrong-{l}-{k}-2x-{r}.npz"
    if os.path.exists(f): return
    torch.set_num_threads(1); P = SP.pool_of(l, "R"); K = [q for q in P if q != k]
    save(f, score=SP.rollout(l, load_policy(path(l, k, r, 2)), [sim.net(P[q]) for q in K], 4, torch.Generator().manual_seed(crc("budget wrong", *a)), keep=False)[0].reshape(len(K), 4), partner=np.array(K))


def play(a):
    """rerun.play with the longer-trained networks: 'oracle:21' = specialists 2x, run 1; 'generalist:42' = generalist 4x, run 2"""
    R.where = lambda l, k, c: path(l, k, c % 10, c // 10); R.OUT = OUT; return R.play(a)


def jobs(st):
    if st == "train": return train, [(l, "generalist", r, 2) for r in RUNS for l in reversed(L3)] + [(l, k, r, 2) for r in RUNS for l in L3 for k in (FIN(l)[:1] if TEST else FIN(l))]
    if st == "train4": return train, [(l, "generalist", r, 4) for r in RUNS for l in reversed(L3)]
    if st == "eval4": return evaluate, [(l, "generalist", r, 4) for r in RUNS for l in L3]
    if st == "eval": return evaluate, [(l, "generalist", r, x) for r in RUNS for l in L3 for x in (1, 2)] + [(l, k, r, x) for r in RUNS for l in L3 for k in (FIN(l)[:1] if TEST else FIN(l)) for x in (1, 2)]
    if st == "wrong": return wrong, [(l, k, r) for r in RUNS for l in L3 for k in (FIN(l)[:1] if TEST else FIN(l))]
    if st == "s2": return play, [(f"s2budget{i}", l, FIN(l)[:1] if TEST else FIN(l), R.MODES[i], [f"{k}:{x}{r}" for r in RUNS for k, x in (("oracle", 2), ("generalist", 2), ("generalist", 4))], 1 if TEST else 20, p) for i in ((0,) if TEST else range(5)) for l in L3 for p in range(1 if TEST else 2)]


if __name__ == "__main__":
    fn, J = jobs(sys.argv[1]); t = time.time()
    with Pool(int(os.environ.get("PROCS", 6))) as p:
        for i, m in enumerate(p.imap_unordered(R.safe, [(fn, j) for j in J], chunksize=1)): print(f"{i + 1}/{len(J)} total {time.time() - t:.0f}s | {m}", flush=True)
