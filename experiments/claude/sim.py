"""Fast batched Overcooked + frozen ZSC-Eval policies (CPU).

BatchEnv   n parallel games in C (fastcook.c), identical to ZSC-Eval's "old" environment (verify_sim.py).
Net        one frozen actor (CNN, optional GRU) applied to a batch; the GRU state is explicit, so an
           experiment can wipe it or replace it with the state of another game.
"""
import ctypes
import functools
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, EXP)
POOL = os.path.join(EXP, "external", "policy_pool")
LAY = os.path.join(EXP, "external", "ZSC-Eval", "zsceval", "envs", "overcooked", "overcooked_ai_py", "data", "layouts")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

LAYOUTS = ["random1", "random3", "unident_s"]
METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "traj", "cole"]
MEMORY = ["fcp", "mep", "hsp", "traj", "cole"]   # methods whose released actor has a GRU
SEEDS = [1, 2, 3, 4, 5]
T = 400
E_ONION, E_POT, E_DISH, E_SOUP, E_DELIVER, E_PUT, E_TAKE, E_STAY, E_MOVE, E_BUMP, E_NOINT = [1 << i for i in range(11)]

_so = os.path.join(HERE, "fastcook.so")
if not os.path.exists(_so) or os.path.getmtime(_so) < os.path.getmtime(os.path.join(HERE, "fastcook.c")):
    os.system(f'gcc -O3 -march=native -shared -fPIC -o "{_so}" "{os.path.join(HERE, "fastcook.c")}"')
C = ctypes.CDLL(_so)
P = ctypes.c_void_p


@functools.lru_cache(None)
def layout_info(name):
    txt = open(os.path.join(LAY, name + ".layout")).read()
    rows = [r.strip() for r in re.search(r'"""(.*?)"""', txt, re.S).group(1).split("\n")]
    H, W = len(rows), len(rows[0])
    start = [0] * 4
    t = [[" "] * H for _ in range(W)]
    for y, r in enumerate(rows):
        for x, c in enumerate(r):
            if c in "12":
                start[2 * (int(c) - 1)], start[2 * (int(c) - 1) + 1] = x, y
            else:
                t[x][y] = c
    return W, H, "".join("".join(c) for c in t).encode(), np.array(start, np.int8)


class BatchEnv:
    def __init__(self, layout, n):
        self.layout, self.n = layout, n
        self.W, self.H, self.T, self.start = layout_info(layout)
        self.size = C.fc_size()
        self.s = np.zeros((n, self.size), np.uint8)
        self.rew = np.zeros(n, np.float32)
        self.ev = np.zeros((n, 2), np.int32)
        self.reset()

    def reset(self):
        C.fc_reset(self.n, P(self.s.ctypes.data), P(self.start.ctypes.data))

    def step(self, a):
        a = np.ascontiguousarray(a, np.int64)
        C.fc_step(self.n, P(self.s.ctypes.data), self.W, self.H, self.T, P(a.ctypes.data),
                  P(self.rew.ctypes.data), P(self.ev.ctypes.data))
        return self.rew, self.ev

    def obs(self, who, idx=None):
        """(k, 20, W, H) float32 and (k, 6) availability for player who[i] of env idx[i]."""
        s = self.s if idx is None else self.s[idx]
        k = len(s)
        who = np.ascontiguousarray(np.broadcast_to(who, k), np.int64)
        o = np.empty((k, 20, self.W, self.H), np.float32)
        u = np.empty((k, 6), np.uint8)
        C.fc_obs(k, P(s.ctypes.data), self.W, self.H, self.T, P(who.ctypes.data), P(o.ctypes.data))
        C.fc_avail(k, P(s.ctypes.data), self.W, self.H, self.T, P(who.ctypes.data), P(u.ctypes.data))
        return o, u

    # state fields: x[2] y[2] o[2] held[2] as int8 at the start of each record
    def players(self):
        return self.s[:, :8].view(np.int8).reshape(self.n, 4, 2)  # (n, {x,y,o,held}, player)


class Net(nn.Module):
    """ZSC-Eval actor rebuilt from its state dict (weights_only load, no pickle)."""

    def __init__(self, actor_path):
        super().__init__()
        d = torch.load(os.path.join(POOL, actor_path), map_location="cpu", weights_only=True)
        self.path = actor_path
        g = lambda k: d[k]
        self.c = [(g(f"base.cnn.cnn.{i}.weight"), g(f"base.cnn.cnn.{i}.bias")) for i in (0, 2, 4)] \
            if "base.cnn.cnn.0.weight" in d else [(g(f"base.cnn.{i}.weight"), g(f"base.cnn.{i}.bias")) for i in (0, 2, 4)]
        pre = "base.cnn.cnn" if "base.cnn.cnn.0.weight" in d else "base.cnn"
        self.l = [(g(f"{pre}.{i}.weight"), g(f"{pre}.{i}.bias"), g(f"{pre}.{i+2}.weight"), g(f"{pre}.{i+2}.bias")) for i in (7, 10, 13)]
        self.memory = any(k.startswith("rnn.") for k in d)
        if self.memory:
            self.gru = nn.GRUCell(64, 64)
            self.gru.load_state_dict({k: g(f"rnn.rnn.{k}_l0") for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")})
            self.gn = (g("rnn.norm.weight"), g("rnn.norm.bias"))
        self.o = (g("act.action_out.linear.weight"), g("act.action_out.linear.bias"))
        self.keys = sorted(d)
        self.requires_grad_(False)

    def features(self, x):
        for w, b in self.c:
            x = F.relu(F.conv2d(x, w, b, padding=1))
        x = x.flatten(1)
        for w, b, nw, nb in self.l:
            x = F.layer_norm(F.relu(F.linear(x, w, b)), (w.shape[0],), nw, nb)
        return x

    def head(self, z, avail):
        logit = F.linear(z, *self.o)
        return logit.masked_fill(avail == 0, -1e10)

    def forward(self, x, avail, h=None):
        """returns log-probabilities, new memory"""
        z = self.features(x)
        if self.memory:
            h = self.gru(z, h)
            z = F.layer_norm(h, (64,), *self.gn)
        return F.log_softmax(self.head(z, avail), 1), h


def sample(logp, gen):
    """Gumbel-max sampling, generator per experiment for reproducibility"""
    u = torch.rand(logp.shape, generator=gen).clamp_(1e-9, 1 - 1e-7)
    return (logp - torch.log(-torch.log(u))).argmax(1)


@functools.lru_cache(None)
def net(path):
    if path.startswith("clone:"):          # clone of one person, see humans.py
        import humans
        return humans.Clone(*path.split(":")[1:])
    return Net(path)


def ego_path(layout, method, seed):
    if method == "sp":
        return f"{layout}/fcp/s1/sp/sp{seed}_final_actor.pt"
    if method == "e3t":
        return f"{layout}/e3t/s1/e3t/{seed}.pt"
    exp = {"fcp": "fcp-S2-s36", "mep": "mep-S2-s36", "hsp": "hsp-S2-s36", "cole": "cole-S2-s75", "traj": "traj-S2-s36"}[method]
    return f"{layout}/{method}/s2/{exp}/{seed}.pt"


def R_pool(layout):
    """ZSC-Eval's 20 official evaluation partners."""
    yml = open(os.path.join(POOL, layout, "hsp/s1/hsp/benchmarks-s20.yml")).read()
    out = dict(re.findall(r"^(bias\d+_(?:mid|final)):\n(?:.*\n)*?\s+actor: (\S+)", yml, re.M))
    assert len(out) == 20
    return out


def bias_ids(layout):
    d = os.path.join(POOL, layout, "hsp/s1/hsp")
    return sorted({int(m.group(1)) for f in os.listdir(d) if (m := re.match(r"hsp(\d+)_final_w0_actor.pt", f))})
