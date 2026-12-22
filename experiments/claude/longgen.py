"""Robustness of the headroom: is the generalist simply under-trained? Train it for as long again (10x one specialist in total),
with a smaller step, and keep the better version. Saves <layout>-generalistlong.pt and its score with every partner."""
import os, sys, time, numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP
from adaptive import load_policy

def job(l):
    f = f"{SP.OUT}/{l}-generalistlong.pt"; t = time.time()
    if os.path.exists(f): return l, 0, None
    d = torch.load(f"{SP.OUT}/{l}-generalist.pt", weights_only=True); P = SP.pool_of(l, "R"); start = [w.clone() for w in d["fc"]]
    class From(SP.Policy):                                   # the same policy class, starting from the generalist
        def __init__(self, base):
            super().__init__(base)
            for q, w in zip(self.fc, start): q.data.copy_(w)
    old = SP.Policy; SP.Policy = From; pol, curve = SP.train(l, d["init"], list(P.values()), 160 // len(P) // 2 * 2, 30, 77, lr=3e-4); SP.Policy = old
    gen = torch.Generator().manual_seed(78); ev = [SP.rollout(l, pol, [sim.net(p)], 80, gen, keep=False)[0] for p in P.values()]; ev0 = [SP.rollout(l, load_policy(f"{SP.OUT}/{l}-generalist.pt"), [sim.net(p)], 80, gen, keep=False)[0] for p in P.values()]
    torch.save(dict(init=d["init"], fc=[p.data for p in pol.fc], curve=[float(c) for c in curve], parts=list(P), eval=torch.tensor(np.array(ev)), eval_before=torch.tensor(np.array(ev0))), f); return l, time.time() - t, (np.mean(ev0), np.mean(ev))

if __name__ == "__main__":
    with Pool(3) as p:
        for r in p.imap_unordered(job, sys.argv[1:] or sim.LAYOUTS): print(r, flush=True)
