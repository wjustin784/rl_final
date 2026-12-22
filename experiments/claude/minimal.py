"""A minimal model of the whole study, small enough to know every right answer.

Game      four partner types; partner z always works at station z. The ego scores 1 when it goes to station z + 1. 20 steps per game.
          The four best responses never agree, so the diversity of the partners is maximal, and it never changes.
One knob  p, the share of steps on which the ego SEES the partner before it acts. On the other steps the frame shows nothing.
Known     best policy without memory: p + (1 - p) / 4. Knowing the partner: 1. Value of knowing: 0.75 (1 - p).
Agents    a GRU trained with policy gradient (A2C) at one value of p; and the same network without memory.
Test      the memory transplant of transplant.py: at every step the memory of a game with the same / with another partner.
Question  do our two numbers move with the knob, and only then?   Writes tables/minimal.csv and tables/minimal_transfer.csv"""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from multiprocessing import Pool
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tables"); K, T, H = 4, 20, 32; KNOB = [1., .75, .5, .25]


class Agent(nn.Module):
    def __init__(self, memory): super().__init__(); self.memory = memory; self.g = nn.GRUCell(K + 1, H); self.pi = nn.Linear(H, K); self.v = nn.Linear(H, 1)
    def forward(self, o, h): h = self.g(o, h if self.memory else torch.zeros_like(h)); return self.pi(h), self.v(h)[:, 0], h


def frames(z, p, rng):
    """(T, N, K + 1): one-hot station of the partner, or 'nothing seen'"""
    see = torch.rand(T, len(z), generator=rng) < p; o = torch.zeros(T, len(z), K + 1); t, n = torch.meshgrid(torch.arange(T), torch.arange(len(z)), indexing="ij"); o[t, n, torch.where(see, z.expand(T, -1), torch.full_like(z, K).expand(T, -1))] = 1; return o


def train(p, memory, seed, updates=250, N=128):
    torch.manual_seed(seed); rng = torch.Generator().manual_seed(seed); a = Agent(memory); opt = torch.optim.Adam(a.parameters(), 5e-3)
    for _ in range(updates):
        z = torch.randint(K, (N,), generator=rng); o = frames(z, p, rng); h = torch.zeros(N, H); loss = 0
        for t in range(T):                                              # the action does not change the partner, so the return of a step is its own reward
            l, v, h = a(o[t], h); d = torch.distributions.Categorical(logits=l); x = d.sample(); r = (x == (z + 1) % K).float(); adv = r - v; loss = loss - (d.log_prob(x) * adv.detach()).mean() + .5 * (adv ** 2).mean() - .01 * d.entropy().mean()
        opt.zero_grad(); (loss / T).backward(); nn.utils.clip_grad_norm_(a.parameters(), 1.); opt.step()
    return a


@torch.no_grad()
def test(a, p, seed, n=1500):
    """own, same, other: mean reward per step (0 to 1)"""
    rng = torch.Generator().manual_seed(10_000 + seed); z = torch.arange(K).repeat_interleave(n); z = torch.cat([z, z, z]); N = K * n; i = torch.arange(N); other = (i + n * torch.randint(1, K, (N,), generator=rng)) % N; donor = torch.cat([i, i, other]); o = frames(z, p, rng); h = torch.zeros(3 * N, H); s = torch.zeros(3)
    for t in range(T): l, _, h = a(o[t], h[donor]); x = torch.distributions.Categorical(logits=l).sample(); s += (x == (z + 1) % K).float().view(3, N).mean(1) / T
    return s.tolist()


def job(q):
    p, memory, seed = q; torch.set_num_threads(1); a = train(p, memory, seed); return [dict(trained=p, tested=e, memory=memory, seed=seed, **dict(zip(("own", "same", "other"), test(a, e, seed)))) for e in KNOB]


if __name__ == "__main__":
    t = time.time(); J = [(p, m, s) for s in range(1, 6) for p in KNOB for m in (True, False)]
    with Pool(int(os.environ.get("PROCS", 2))) as pool: d = pd.DataFrame(sum(pool.imap_unordered(job, J), []))
    d["cost"] = d.same - d.other; d["value"] = .75 * (1 - d.tested); d["no_memory_best"] = d.tested + (1 - d.tested) / 4; d.to_csv(f"{RES}/minimal_runs.csv", index=False)
    g = d[d.trained == d.tested].groupby(["memory", "tested"])[["own", "cost", "value", "no_memory_best"]].agg(["mean", "std"]).round(3); print(g.to_string()); print(d[d.memory].pivot_table(index="trained", columns="tested", values="own").round(3).to_string()); print(f"{time.time()-t:.0f}s")
