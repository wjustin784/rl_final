"""Partner policies with a common batched interface: start(n, gen), act(obs, avail, gen, last_event)."""
import json, os
import numpy as np, torch
import torch.nn.functional as F
import sim


class Fixed:
    """A frozen memoryless ZSC-Eval partner."""
    def __init__(self, path):
        self.net = sim.net(path)
    def start(self, n, gen):
        pass
    def act(self, o, u, gen, ev=None):
        lp, _ = self.net(o, u)
        return sim.sample(lp, gen).numpy()


def pool(layout, name):
    if name == "R":
        return {k: Fixed(v) for k, v in sim.R_pool(layout).items()}
    raise ValueError(name)
