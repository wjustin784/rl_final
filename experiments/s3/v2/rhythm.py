"""EXPLORATORY, not a version of S3-A: partners that move and stop in the rhythm of real people (how much closer to people could S3-A get?)

  python -W ignore -m s3.v2.rhythm rhythm                                       write the rhythms once (results/analysis/s3a_v2/human_rhythm.json)
  python -W ignore -m s3.v2.rhythm run results/s3a_closer_pilot_v1.csv          pilot games next to checkpoints 1-2 (the tuning ones), resumable
  python -W ignore -m s3.v2.rhythm h3c results/s3a_closer_h3c_v1.csv            the covering test of judgement B with these partners, resumable

WHAT the script does is unchanged (s3/v2/partners.py, near_). Only WHEN it stands still changes:
  rhy_1 .. rhy_9   copies people: every game replays the move / stop sequence of one real player-game of the same map, taken from the k-th ninth of the
                   people by raw speed. Steps waited for a soup or for the teammate are left out of the sequence, as in the speed metric.
  pau_0491 ..      the nine speeds of version 2, but the stops are as long as the long stops of slow people (3 steps or more, drawn from them)
                   instead of a coin toss on every step. Same average speed, other form.
All 19 pairs are used, so closeness in timing is a setting and no evidence.
"""
import json, random, sys, zlib
from pathlib import Path
import numpy as np
import harness as H
from s3.v2.partners import NearPartner
from zsceval.envs.overcooked.script_agent import script_agent as sa

FILE = Path("results/analysis/s3a_v2/human_rhythm.json")
METHODS, SEEDS, GAMES = ("sp", "e3t", "fcp", "mep", "hsp", "cole"), (1, 2), 2


def people():
    """{map: nine lists of move (1) / stop (0) strings, slow to fast} and the stops of 3+ steps of the slow third."""
    from s3 import metrics as M
    from s3.h3a import LAYOUTS, MIN_SUB, subtask_table, unit_table
    from s3.replay import load_games
    u = unit_table(subtask_table()); slow = set()
    for l in LAYOUTS:
        h = u[u.layout == l].sort_values("group_LT", kind="stable"); slow |= {(l, r.trial, r.pid) for r in h.head(len(h) // 3).itertuples()}
    seqs, stops = {l: [] for l in LAYOUTS}, []
    for meta, log in load_games():
        for i in (0, 1):
            lab = M.label_steps(log, i); own = [q for q in M.subtasks(log, i, lab) if q["std"] and q["kept"]]
            if len(own) < MIN_SUB: continue
            c = np.concatenate([lab["cls"][q["t0"]:q["t1"] + 1] for q in own]); c = c[(c != M.W_POT) & (c != M.W_COLL)]; s = "".join("1" if x == M.EFF else "0" for x in c)
            seqs[meta["layout"]].append(s)
            if (meta["layout"], meta["trial"], meta["pid"][i]) in slow: stops += [len(x) for x in s.split("1") if len(x) >= 3]
    out = {}
    for l, v in seqs.items():
        v = sorted(v, key=lambda s: s.count("1") / len(s)); out[l] = [[v[i] for i in part] for part in np.array_split(np.arange(len(v)), 9)]
    return dict(ninths=out, long_stops=sorted(stops))


class Beat:
    """Looks like random.Random to SlowPartner: random() is 0 on a step to act and 1 on a step to stand still."""

    def __init__(self, rng): self.r = rng
    def new_game(self, layout): pass


class Copy(Beat):
    def __init__(self, rng, k): super().__init__(rng); self.k, self.s, self.t = k, "1", 0
    def new_game(self, layout): self.s = self.r.choice(json.loads(FILE.read_text())["ninths"][layout][self.k - 1]); self.t = self.r.randrange(len(self.s))
    def random(self): self.t = (self.t + 1) % len(self.s); return 0.0 if self.s[self.t] == "1" else 1.0


class LongStops(Beat):
    """Stops drawn from the long stops of slow people, at least one action between two of them; a share p of the steps acts in the long run."""

    def __init__(self, rng, p): super().__init__(rng); self.stops, self.left, self.go = json.loads(FILE.read_text())["long_stops"], 0, False; self.start = (1 - p) / (p * np.mean(self.stops))
    def new_game(self, layout): self.left, self.go = 0, False
    def random(self):
        if self.left == 0 and not self.go and self.r.random() < self.start: self.left = self.r.choice(self.stops)
        self.go = False
        if self.left: self.left -= 1; self.go = self.left == 0; return 1.0
        return 0.0


class BeatPartner(NearPartner):
    """NearPartner whose coin toss is replaced by a Beat; play_net sets a new rng before the first game, so rng is a property."""

    def __init__(self, beat, seed=None): self._make = beat; super().__init__(0.5, seed)
    rng = property(lambda self: self._beat, lambda self, r: setattr(self, "_beat", self._make(r)))
    def reset(self, mdp, state, i): self._beat.new_game(mdp.layout_name); super().reset(mdp, state, i)


def make(name, seed=None):
    kind, x = name.split("_"); return BeatPartner((lambda r: Copy(r, int(x))) if kind == "rhy" else (lambda r: LongStops(r, int(x) / 1000)), seed)


def names():
    from s3.v2.pool import load
    return [f"rhy_{k}" for k in range(1, 10)] + [f"pau_{round(p * 1000):04d}" for p in dict.fromkeys(load()["p"]) if p < 1]


for _n in names():
    H.SCRIPTED[_n] = lambda n=_n: make(n)
    sa.SCRIPT_AGENTS[_n] = lambda n=_n: H.SafeAgent(make(n))


def jobs(stage):
    from s3.games import LAYOUTS
    return [dict(stage=stage, layout=l, ego=f"{m}{s}", partner=p, ego_pos=pos, n=GAMES) for l in LAYOUTS for p in names() for m in METHODS for s in SEEDS for pos in (0, 1)]


COVER = {"pau": ("pau_0947", "pau_0730", "pau_0611", "pau_0491"), "rhy": ("rhy_9", "rhy_3", "rhy_2", "rhy_1")}      # baseline first, then slower and slower


def cover_jobs(stage):
    from s3.games import EGOS, LAYOUTS
    return [dict(stage=stage, layout=l, ego=e, partner=p, ego_pos=pos, n=200) for kind in COVER for l in LAYOUTS for e in EGOS for p in COVER[kind] for pos in (0, 1)]


def cover_work(j):
    from s3.v2 import partners, run
    partners.make = make                                                                    # run.work looks the partner up there
    return [dict(r, stage=j["stage"]) for r in run.one_job(dict(j, stage="v2_h3c"))]


if __name__ == "__main__":
    if sys.argv[1] == "h3c":
        from s3.v2 import run
        run.one_job, run.work, run.jobs = run.work, cover_work, cover_jobs; run.main("closer_h3c", sys.argv[2])
    elif sys.argv[1] == "rhythm":
        d = people(); share = {l: [round(float(np.mean([s.count("1") / len(s) for s in g])), 2) for g in v] for l, v in d["ninths"].items()}; print("share of steps with an action, by ninth:", share); print("player-games per ninth:", {l: [len(g) for g in v] for l, v in d["ninths"].items()})
        x = np.array(d["long_stops"]); print(f"stops of 3+ steps of slow people: {len(x)}, mean {x.mean():.1f}, median {np.median(x):.0f}, longest {x.max()}; share of their steps in stops of 5+: {x[x >= 5].sum() / x.sum():.0%}")
        assert not FILE.exists(), "already written"; FILE.write_text(json.dumps(d) + "\n"); print("wrote", FILE)
    else:
        from s3.v2 import run
        run.jobs = jobs; run.main("closer_pilot", sys.argv[2])
