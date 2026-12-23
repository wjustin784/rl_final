"""Checks the repaired ghost test (view() of rerun.py) step by step: what the agent saw when it acted and what went into its memory. 4 of the 20 partners, first checkpoint, 400 steps.
All "max" values must be 0. Start one process per group: python verify_ghost.py hsp,mep & python verify_ghost.py fcp,traj & python verify_ghost.py cole,e3t,sp"""
import sys, numpy as np, torch
from multiprocessing import Pool
import sim, rerun as R
PART = [1, 6, 7, 8, 9, 17, 18, 19]          # channels that hold the partner's position, facing and held object

class Rec:
    def __init__(self, ego): self.ego, self.memory, self.log = ego, ego.memory, []
    def __call__(self, x, u, h): out = self.ego(x, u, h); self.log.append((x.clone(), None if h is None else h.clone(), out[1])); return out

@torch.inference_mode()
def one(a):
    l, m = a; rec, true, keep = Rec(sim.net(sim.ego_path(l, m, 1))), [], {}
    R.RES = "/nonexistent"; R.ego_of = lambda *_: rec; R.save = lambda f, **d: keep.update(d)
    pool = sim.R_pool; few = dict(list(pool(l).items())[::5]); sim.R_pool = lambda _: few          # 4 of the 20 partners are enough to follow the memory
    obs = sim.BatchEnv.obs; k = [0]
    def spy(self, s):
        r = obs(self, s)
        if k[0] % 2 == 0: true.append(torch.from_numpy(r[0].copy()))          # first call of every step is the agent's own view
        k[0] += 1; return r
    sim.BatchEnv.obs = spy; R.view((l, m, 1, 1)); sim.BatchEnv.obs = obs; sim.R_pool = pool
    C = keep["cond"]; T = len(true); per = len(rec.log) // T; out = {"map": l, "method": m, "steps": T}
    other = [c for c in range(true[0].shape[1]) if c not in PART]; idx = {c: torch.from_numpy(np.flatnonzero(C == c)) for c in np.unique(C)}
    if per == 1:                                             # no memory: one view per step, nothing else to change
        x = torch.stack([rec.log[t][0] for t in range(T)]); o = torch.stack(true); n = idx["now"]
        out.update(memory=False, view_changed=float((x[:, n] != o[:, n]).flatten(2).any(2).float().mean()), non_partner_changed=bool((x[:, n][:, :, other] != o[:, n][:, :, other]).any())); return out
    two = torch.from_numpy(np.flatnonzero(np.isin(C, ["now", "msame", "mother"]))); pos = {c: torch.isin(two, idx[c]).nonzero().ravel() for c in ("now", "msame", "mother")}
    clean = torch.zeros(len(C), 64); r = {k: 0. for k in ("max: memory in now - memory with only true views", "max: same for normal play", "max: what now writes - true view", "max: what msame / mother see when they act - true view", "max: any change outside the partner", "mean: memory in the old ghost - true memory", "mean: memory in mother - true memory")}; chg = {"now": 0, "mother": 0, "msame": 0}
    for t in range(T):
        x1, h_in, _ = rec.log[2 * t]; x2 = rec.log[2 * t + 1][0]; o = true[t]
        r["max: memory in now - memory with only true views"] = max(r["max: memory in now - memory with only true views"], float((h_in[idx["now"]] - clean[idx["now"]]).abs().max())); r["max: same for normal play"] = max(r["max: same for normal play"], float((h_in[idx["own"]] - clean[idx["own"]]).abs().max()))
        r["mean: memory in the old ghost - true memory"] += float((h_in[idx["both"]] - clean[idx["both"]]).abs().mean()) / T; r["mean: memory in mother - true memory"] += float((h_in[idx["mother"]] - clean[idx["mother"]]).abs().mean()) / T
        r["max: what now writes - true view"] = max(r["max: what now writes - true view"], float((x2[pos["now"]] - o[idx["now"]]).abs().max()))
        for c in ("msame", "mother"): r["max: what msame / mother see when they act - true view"] = max(r["max: what msame / mother see when they act - true view"], float((x1[idx[c]] - o[idx[c]]).abs().max())); r["max: any change outside the partner"] = max(r["max: any change outside the partner"], float((x2[pos[c]][:, other] - o[idx[c]][:, other]).abs().max())); chg[c] += float((x2[pos[c]] != o[idx[c]]).flatten(1).any(1).float().mean()) / T
        r["max: any change outside the partner"] = max(r["max: any change outside the partner"], float((x1[idx["now"]][:, other] - o[idx["now"]][:, other]).abs().max())); chg["now"] += float((x1[idx["now"]] != o[idx["now"]]).flatten(1).any(1).float().mean()) / T
        clean = rec.ego(o, torch.ones(len(C), 6), clean)[1]          # the memory that a network fed only the true view would have
    out.update(memory=True, **{k: round(v, 7) for k, v in r.items()}, **{f"steps with a false partner ({k})": round(v, 3) for k, v in chg.items()}); return out

if __name__ == "__main__":
    J = [(l, m) for m in sys.argv[1].split(",") for l in sim.LAYOUTS]
    with Pool(1) as p:
        for d in p.imap(one, J): print(d, flush=True)
