"""Partner pools: R (official), H (clones of people), T (FCP's own training population)."""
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


def pool(layout, name, seed=None):
    if name == "R":
        return {k: Fixed(v) for k, v in sim.R_pool(layout).items()}
    if name == "H":                      # clones of 12 individual people, see humans.py
        import humans
        return {k: Fixed(v) for k, v in humans.pool(layout).items()}
    if name == "T":
        # The exact training population of FCP checkpoint `seed`: 12 of 15 self-play agents, each at three stages of
        # training (gen_S2_yml.py: pt = (15 // 5 * (seed - 1) + p - 1) % 15 + 1 for p = 1..12)
        ids = [(3 * (seed - 1) + p) % 15 + 1 for p in range(12)]
        return {f"sp{i}_{k}": Fixed(f"{layout}/fcp/s1/sp/sp{i}_{k}_actor.pt") for i in ids for k in ("init", "mid", "final")}
    raise ValueError(name)
