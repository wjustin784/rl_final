"""Who does what with each partner? Events per game of the partner and of the ego, for the specialist and for the merged network."""
import os, sys, numpy as np, pandas as pd, torch
from multiprocessing import Pool
import sim, specialist as SP, distill
from adaptive import load_policy
EV = dict(onion=sim.E_ONION, pot=sim.E_POT, dish=sim.E_DISH, soup=sim.E_SOUP, deliver=sim.E_DELIVER)

def merged(l):
    m = distill.load(l, 0, 1); return lambda o, u: m(o, u, torch.zeros(len(o), 64))


@torch.no_grad()
def job(a):
    l, k, g = a; torch.set_num_threads(1); P = sim.net(SP.pool_of(l, "R")[k]); rows = []
    for who in ("specialist", "merged"):
        pol = load_policy(f"{SP.OUT}/{l}-{k}.pt") if who == "specialist" else merged(l); gen = torch.Generator().manual_seed(5); s = np.arange(g) % 2; ii = np.arange(g); env = sim.BatchEnv(l, g); acts = np.zeros((g, 2), np.int64); c = np.zeros((2, len(EV))); score = 0; stay = 0
        for t in range(sim.T):
            o, u = env.obs(s); o2, u2 = env.obs(1 - s); acts[ii, s] = sim.sample(pol(torch.from_numpy(o), torch.from_numpy(u))[0], gen).numpy(); acts[ii, 1 - s] = sim.sample(P(torch.from_numpy(o2), torch.from_numpy(u2))[0], gen).numpy()
            r, ev = env.step(acts); score += r.mean(); stay += (acts[ii, 1 - s] == 4).mean()
            for q, bit in enumerate(EV.values()): c[0, q] += ((ev[ii, 1 - s] & bit) > 0).mean(); c[1, q] += ((ev[ii, s] & bit) > 0).mean()
        rows.append(dict(layout=l, partner=k, ego=who, score=score, partner_stay=stay / sim.T, **{f"partner_{n}": c[0, q] for q, n in enumerate(EV)}, **{f"ego_{n}": c[1, q] for q, n in enumerate(EV)}))
    return rows

if __name__ == "__main__":
    J = [(l, k, 20) for l in sim.LAYOUTS for k in SP.pool_of(l, "R")]
    with Pool(1) as p: R = pd.DataFrame(sum(p.map(job, J), []))
    os.makedirs(sim.HERE + "/results/tables", exist_ok=True); R.to_csv(sim.HERE + "/results/tables/behaviour_R.csv", index=False)
    H = pd.read_csv(sim.HERE + "/results/tables/partners_R.csv")[["layout", "partner", "headroom"]]; x = R.merge(H, on=["layout", "partner"]).sort_values(["headroom", "partner", "ego"], ascending=[False, True, False]); pd.set_option("display.width", 250); print(x.round(1).to_string(index=False))
