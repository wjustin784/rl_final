"""The team's S2 partners (role switching calibrated and validated on human games) in the batch simulator.

Port of RoleSwitchPolicy (harness.py): the partner is always one of the 20 R members, but which one can change
at every step, at random (Stochastic) or also in response to what the ego does (Reactive).
Policies compared: released egos, the generalist, the merged network without memory, the adaptive agent, and an oracle that is told the current
member. The adaptive agent knows only the 10 fully trained members as types; the other 10 (half-trained
versions) are strangers to it. The oracle uses the specialist of the same bias family for those.
A released ego with "~" behind its name plays with its memory erased at every step: together with transplant.py
(fixed partners, own / wipe) this gives a 2 x 2 test of whether memory causes the loss when partners switch."""
import argparse, json, os, sys, time, zlib
import numpy as np, torch
from multiprocessing import Pool
import sim, specialist as SP
from adaptive import load_policy

OUT = os.path.join(sim.HERE, "results", "switching"); CAL = os.path.join(sim.EXP, "results", "s2_20261214")


def settings(layout, group):
    s = json.load(open(CAL + "/frozen.json"))["settings"]; q = json.load(open(CAL + "/primary.json")); s[q["layout"]][q["group"]] = q["params"]
    return s[layout][group]


class Switcher:
    def __init__(self, layout, group, N, seat, rng):
        from s2_collect import member_preferences
        names = list(sim.R_pool(layout)); self.c = {k: np.array([names.index(m) for m in v]) for k, v in member_preferences(layout).items()}
        self.s, self.rng, self.N, self.seat, self.Z = settings(layout, group), rng, N, seat, len(names); self.reactive = group == "Reactive"
        self.cur = rng.integers(0, self.Z, N); self.side = np.zeros(N, int); self.last = np.zeros(N, int); self.t = 0; self.changes = 0
    def pick(self, i, pool):
        pool = pool[pool != self.cur[i]]; self.cur[i] = self.rng.choice(pool); self.last[i] = self.t; self.changes += 1
    def step(self, env, ev):
        self.t += 1; ii = np.arange(self.N); s = self.s
        if ev is not None:
            e = ev[ii, self.seat]; self.side = np.where(e & (sim.E_DISH | sim.E_SOUP | sim.E_DELIVER), 2, np.where(e & (sim.E_ONION | sim.E_POT), 1, self.side))
        hz = np.array([s["unknown_hazard"], s.get("onion", s["unknown_hazard"]), s.get("dish", s["unknown_hazard"])])[self.side]; target = np.zeros(self.N, int); use = np.zeros(self.N, bool)
        if self.reactive and "gain" in s:
            held = env.players()[ii, 3, 1 - self.seat]; soup = (env.s[:, 108:208].view(np.int8) == 3).any(1)
            target = np.where(np.isin(held, (2, 3)), 1, np.where((held == 1) & soup, 2, 0))
            isin = np.where(target == 1, np.isin(self.cur, self.c["onion"]), np.isin(self.cur, self.c["dish"]))
            use = (target > 0) & (self.side != target) & (self.t - self.last >= 8) & ~isin; hz = np.where(use, hz + (1 - hz) * s["gain"], hz)
        if self.t > 1:
            for i in np.flatnonzero(self.rng.random(self.N) < hz):
                pool = np.arange(self.Z) if not use[i] else self.c["onion" if target[i] == 1 else "dish"]
                if self.side[i] and "opposite_probability" in s and self.rng.random() < s["opposite_probability"]:
                    pool = self.c["dish" if self.side[i] == 1 else "onion"]
                self.pick(i, pool)
        return self.cur


@torch.inference_mode()
def run(layout, group, policies, n, seed, conf=.8, eps=.05, hazard=.01):
    torch.set_num_threads(1); R = list(sim.R_pool(layout).items()); pn = [sim.net(p) for _, p in R]; Z = len(R); B = len(policies)
    b, s, r = [x.ravel() for x in np.meshgrid(np.arange(B), [0, 1], np.arange(n), indexing="ij")]; N = len(b); ii = np.arange(N)
    rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(seed); env = sim.BatchEnv(layout, N); sw = Switcher(layout, group, N, 1 - s, rng)
    built = [k in ("adaptive", "oracle", "generalist") for k in policies]
    types = [i for i, (k, _) in enumerate(R) if k.endswith("final")]; K = len(types); fam = [k.split("_")[0] for k, _ in R]
    near = np.array([[fam[j] for j in types].index(f) for f in fam])                  # member -> type of the same family
    if any(built): G = load_policy(f"{SP.OUT}/{layout}-generalist.pt"); spec = [load_policy(f"{SP.OUT}/{layout}-{R[j][0]}.pt") for j in types]
    nets = [None if q else (__import__('distill').load(layout, 0, 1) if k == 'merged' else sim.net(sim.ego_path(layout, k.rstrip('~')[:-1], int(k.rstrip('~')[-1])))) for k, q in zip(policies, built)]
    h = torch.zeros(N, 64); L = torch.zeros(N, K); score = np.zeros(N); acts = np.zeros((N, 2), np.int64); ev = None; hit = []
    ad = np.flatnonzero(np.array(policies)[b] == "adaptive"); m = 2 * n
    for t in range(sim.T):
        cur = sw.step(env, ev); o, u = env.obs(s); o, u = torch.from_numpy(o), torch.from_numpy(u); lp = torch.empty(N, 6)
        for k, net in enumerate(nets):
            sl = slice(k * m, (k + 1) * m)
            if net is not None:
                lp[sl], hh = net(o[sl], u[sl], h[sl])
                if net.memory and not policies[k].endswith('~'): h[sl] = hh
                continue
            f = G.conv(o[sl])
            if policies[k] == "generalist": use = torch.full((m,), K)
            elif policies[k] == "oracle": use = torch.from_numpy(near[cur[sl]])
            else:
                pm, j = torch.softmax(L[sl], 1).max(1); use = torch.where(pm > conf, j, torch.full_like(j, K)); hit.append((j.numpy() == near[cur[sl]]).mean())
            q0 = torch.empty(m, 6)
            for j in use.unique().tolist():
                q = torch.nonzero(use == j)[:, 0]; q0[q] = (G if j == K else spec[j]).logp(f[q], u[sl][q])
            lp[sl] = q0
        acts[ii, s] = sim.sample(lp, gen).numpy(); o2, u2 = env.obs(1 - s); o2, u2 = torch.from_numpy(o2), torch.from_numpy(u2); lq = torch.empty(N, 6)
        for j in range(Z):
            q = np.flatnonzero(cur == j)
            if len(q): lq[q] = pn[j](o2[q], u2[q])[0]
        acts[ii, 1 - s] = sim.sample(lq, gen).numpy()
        if len(ad):
            pl = torch.stack([pn[j](o2[ad], u2[ad])[0] for j in types], 1); ap = torch.from_numpy(acts[ad, 1 - s[ad]])
            L[ad] = torch.log((1 - hazard) * torch.softmax(L[ad], 1) + hazard / K) + torch.log((1 - eps) * pl.gather(2, ap[:, None, None].expand(-1, K, 1))[:, :, 0].exp() + eps / 6)
        rew, ev = env.step(acts); score += rew
    return dict(policy=np.array(policies)[b], seat=s, rep=r, score=score, hit=np.mean(hit) if hit else np.nan, changes=sw.changes / N)


def job(a):
    layout, group, pol, n, part = a; f = os.path.join(OUT, f"{layout}-{group}-{'built' if 'adaptive' in pol else 'released'}-{part}.npz")
    if not os.path.exists(f): np.savez_compressed(f, **run(layout, group, pol, n, zlib.crc32(f"sw{layout}{group}{pol}{part}".encode()) & 0x7fffffff))
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=["random1"]); ap.add_argument("--groups", nargs="+", default=["Stochastic", "Reactive"]); ap.add_argument("--what", nargs="+", default=["built", "released"]); ap.add_argument("-n", type=int, default=25); ap.add_argument("--nr", type=int, default=30, help="games per seat for released egos"); ap.add_argument("--procs", type=int, default=6); ap.add_argument("--parts", type=int, default=4)
    A = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t = time.time(); J = []
    for l in A.layouts:
        for g in A.groups:
            for p in range(A.parts):
                if "built" in A.what: J.append((l, g, ["adaptive", "generalist", "oracle", "merged"], A.n, p))
            if "released" in A.what: J += [(l, g, [f"{m}{s}" for m in sim.METHODS] + [f"{m}{s}~" for m in sim.MEMORY], A.nr, s) for s in sim.SEEDS]
    with Pool(A.procs) as p:
        for f in p.imap_unordered(job, J): print(os.path.basename(f), f"{time.time()-t:.0f}s", flush=True)
