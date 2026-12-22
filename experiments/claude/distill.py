"""Can the same kind of network learn to adapt, and what does it take?

student   exactly the architecture of the released agents with memory: conv -> 3 dense layers -> GRU(64) -> head.
          Nobody tells it who the partner is, neither in training nor in the game.
teacher   the specialist of the partner that is really playing; used in training only.
training  the student plays, and in every state it visits the teacher says what it would have done
          (DAgger with a privileged teacher; a known recipe, used here as a control).
The variants differ in ONE number, how many steps the gradient travels back through the memory:
  w0      no memory at all: the memory is reset before every step, so the student is one policy of the current frame into
          which all specialists are merged. It cannot recognise anybody. This is the strongest generalist we have
  w10     10 steps, ZSC-Eval's default for training agents with memory (data_chunk_length = 10)
  w400    the whole game
"""
import argparse, os, time, zlib
import numpy as np, torch
import torch.nn.functional as F
from multiprocessing import Pool
import sim, specialist as SP, transplant as TR, partners as PP
from adaptive import load_policy

OUT = os.path.join(sim.HERE, "results", "distill")


class Student(torch.nn.Module):
    memory = True
    def __init__(self, base, fc, nomem=False):
        super().__init__(); self.nomem = nomem; self.base = base; self.fc = torch.nn.ParameterList([torch.nn.Parameter(t.detach().clone()) for t in fc[:12]])
        self.gru = torch.nn.GRU(64, 64); self.ln = torch.nn.LayerNorm(64); self.out = torch.nn.Linear(64, 6)
    conv = SP.Policy.conv
    def dense(self, f):
        for k in range(3):
            w, b, nw, nb = self.fc[4 * k:4 * k + 4]; f = F.layer_norm(F.relu(F.linear(f, w, b)), (w.shape[0],), nw, nb)
        return f
    def head(self, y, u): return F.log_softmax(self.out(self.ln(y)).masked_fill(u == 0, -1e10), -1)
    def step(self, f, u, h):
        y, h = self.gru(self.dense(f)[None], (h * 0 if self.nomem else h)[None].contiguous()); return self.head(y[0], u), h[0]
    def forward(self, o, u, h): return self.step(self.conv(o), u, h)
    def sequence(self, f, u, window):
        """f: (T, B, d). The memory is carried through the whole game; its gradient is cut every `window` steps."""
        T, B, d = f.shape; x = self.dense(f.reshape(T * B, d)).view(T, B, 64); h = torch.zeros(1, B, 64); y = []
        if self.nomem: return self.head(self.gru(x.view(1, T * B, 64))[0].view(T, B, 64), u)
        for t in range(0, T, window): q, h = self.gru(x[t:t + window], h.detach()); y.append(q)
        return self.head(torch.cat(y), u)


@torch.no_grad()
def collect(layout, stu, G, spec, parts, g, gen, first):
    B = len(parts); N = B * g; ii = np.arange(N); s = np.tile(np.arange(g) % 2, B); env = sim.BatchEnv(layout, N); h = torch.zeros(N, 64); acts = np.zeros((N, 2), np.int64)
    X, U, P = [], [], []; score = np.zeros(N); teach = torch.from_numpy(np.tile(np.arange(g) // 2 % 2 == 0, B))
    for t in range(sim.T):
        o, u = env.obs(s); u = torch.from_numpy(u); f = G.conv(torch.from_numpy(o)); tp = torch.cat([spec[k].logp(f[k * g:(k + 1) * g], u[k * g:(k + 1) * g]) for k in range(B)])
        if first: lp = torch.where(teach[:, None], tp, G.logp(f, u))
        else: lp, h = stu.step(f, u, h)
        acts[ii, s] = sim.sample(lp, gen).numpy(); o2, u2 = env.obs(1 - s); o2, u2 = torch.from_numpy(o2), torch.from_numpy(u2)
        for k, p in enumerate(parts): sl = slice(k * g, (k + 1) * g); acts[ii[sl], 1 - s[sl]] = sim.sample(p(o2[sl], u2[sl])[0], gen).numpy()
        r, _ = env.step(acts); score += r; X.append(f.half()); U.append(u.clone()); P.append(tp.exp())
    return score.mean(), (torch.stack(X), torch.stack(U), torch.stack(P))


def train(layout, window, seed, rounds, g, epochs, keep=3, log=None, pool="R", start=None):
    torch.set_num_threads(1); k = zlib.crc32(f"distill{layout}{seed}".encode()) & 0x7fffffff; torch.manual_seed(k); gen = torch.Generator().manual_seed(k)     # same random numbers for both windows
    names = list(SP.pool_of(layout, pool)); parts = [sim.net(p) for p in SP.pool_of(layout, pool).values()]; G = load_policy(f"{SP.OUT}/{layout}-generalist.pt"); spec = [load_policy(f"{SP.OUT}/{layout}-{n}.pt") for n in names]
    stu = Student(G.base, list(G.fc), window == 0); start and stu.load_state_dict(start); opt = torch.optim.Adam(stu.parameters(), lr=1e-3, eps=1e-5); buf, curve, losses = [], [], []; t = time.time()
    for it in range(rounds):
        for q in opt.param_groups: q["lr"] = 1e-3 if it < rounds * .7 else 3e-4
        sc, data = collect(layout, stu, G, spec, parts, g, gen, it == 0 and not start); buf = (buf + [data])[-keep:]; curve.append(float(sc)); L = []
        for ep in range(epochs):
            jobs = [(b, i) for b in range(len(buf)) for i in torch.randperm(buf[b][0].shape[1], generator=gen).split(40)]
            for j in torch.randperm(len(jobs), generator=gen).tolist():
                b, i = jobs[j]; X, U, P = buf[b]; u = U[:, i]; lp = stu.sequence(X[:, i].float(), u, window); p = P[:, i]
                loss = (p * (p.clamp_min(1e-8).log() - lp.clamp_min(-30))).sum(-1).mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.); opt.step(); L.append(loss.item())
        losses.append(float(np.mean(L[-len(jobs):])))
        if log: print(log, it, f"score while collecting {sc:.0f}  KL to teacher {losses[-1]:.3f}  {time.time()-t:.0f}s", flush=True)
    return stu, curve, losses


def path(layout, window, seed): return os.path.join(OUT, f"{layout}-w{window}-{seed}.pt")


def load(layout, window, seed):
    d = torch.load(path(layout, window, seed), weights_only=True); G = load_policy(f"{SP.OUT}/{layout}-generalist.pt"); s = Student(G.base, list(G.fc), window == 0); s.load_state_dict(d["state"]); return s.requires_grad_(False)


def job(a):
    kind, layout, window, seed, x = a; t = time.time()
    if kind == "train":
        f = path(layout, window, seed)
        if not os.path.exists(f):
            s, c, l = train(layout, window, seed, *x, log=f"{layout} w{window} {seed}"); torch.save(dict(state=s.state_dict(), curve=c, loss=l), f)
        return f, time.time() - t
    pool, n, part = x; name = "generalist" if window < 0 else f"w{window}"; f = os.path.join(OUT, f"{layout}-{pool}-{name}-{seed}-{part}.npz")
    if not os.path.exists(f):
        ego = load_policy(f"{SP.OUT}/{layout}-generalist.pt") if window < 0 else load(layout, window, seed)
        np.savez_compressed(f, **{k: v for k, v in TR.run(layout, ego, PP.pool(layout, pool), n, zlib.crc32(f"dt{a}".encode()) & 0x7fffffff, conds=["own"] if window <= 0 else TR.CONDS).items() if not isinstance(v, list)})
    return f, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--layouts", nargs="+", default=sim.LAYOUTS); ap.add_argument("--seeds", type=int, nargs="+", default=[1]); ap.add_argument("--windows", type=int, nargs="+", default=[0, 400]); ap.add_argument("--pools", nargs="+", default=["R", "H"])
    ap.add_argument("--rounds", type=int, default=12); ap.add_argument("-g", type=int, default=24); ap.add_argument("--epochs", type=int, default=6); ap.add_argument("-n", type=int, default=5); ap.add_argument("--parts", type=int, default=2); ap.add_argument("--procs", type=int, default=6)
    A = ap.parse_args(); os.makedirs(OUT, exist_ok=True); t = time.time()
    J1 = [("train", l, w, s, (A.rounds, A.g, A.epochs)) for s in A.seeds for l in reversed(A.layouts) for w in A.windows]
    J2 = [("test", l, w, s, (p, A.n if w else 4 * A.n, k)) for p in A.pools for s in A.seeds for l in A.layouts for w in A.windows for k in range(A.parts)] + [("test", l, -1, 0, (p, 4 * A.n, k)) for p in A.pools for l in A.layouts for k in range(A.parts)]
    with Pool(A.procs) as pool:
        for J in (J1, J2):
            for f, dt in pool.imap_unordered(job, J): print(os.path.basename(f), f"{dt:.0f}s total {time.time()-t:.0f}s", flush=True)
    print("DISTILL DONE")
