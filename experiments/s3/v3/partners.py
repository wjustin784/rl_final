"""The nine partners of S3-A version 3 (S3_METRICS.md 8.1): version 2's script, acting and standing still when a real person did.

  python -W ignore -m s3.v3.partners      write rhythm.json once; afterwards check that it still follows from the human games

rhy_1 (slowest) .. rhy_9 (fastest): the people of one map sorted by raw speed and cut into ninths. Every game copies one recorded player-game of that ninth.
WHAT the partner does is version 2's script, unchanged (s3/v2/partners.py, near_). Same games, step by step, as the pilot's rhy_ partners (test_v3.py).
"""
import json, random
from pathlib import Path
import numpy as np
import harness as H
from s3.v2.partners import NearPartner
from zsceval.envs.overcooked.script_agent import script_agent as sa

FILE = Path(__file__).parent / "rhythm.json"
NAMES = [f"rhy_{k}" for k in range(1, 10)]
PARTS = {"slow": NAMES[:3], "middle": NAMES[3:6], "fast": NAMES[6:]}
PEOPLE = json.loads(FILE.read_text())["ninths"] if FILE.exists() else {}     # {map: nine lists of dict(moves, trial, pid, pair)}


def share(layout, name):
    """Average share of steps on which the people of this ninth act (every player-game counts the same)."""
    return float(np.mean([x["moves"].count("1") / len(x["moves"]) for x in PEOPLE[layout][int(name[4:]) - 1]]))


class Rhythm:
    """Takes the place of random.Random in SlowPartner, which acts when random() < p: 0 on a step to act, 1 on a step to stand still.

    One recorded person per game, from a random point of the recording on, and from its end back to its beginning.
    """

    def __init__(self, rng, k):
        self.r, self.k, self.copied, self.start = rng, k, None, None

    def new_game(self, layout):
        own = PEOPLE[layout][self.k - 1]
        self.copied = self.r.randrange(len(own)); self.moves = own[self.copied]["moves"]
        self.t = self.start = self.r.randrange(len(self.moves))

    def random(self):
        self.t = (self.t + 1) % len(self.moves)
        return 0.0 if self.moves[self.t] == "1" else 1.0


class RhythmPartner(NearPartner):
    """rng is a property, because the game loops hand a fresh random.Random to the partner before the first game."""

    def __init__(self, k, seed=None):
        self.k = k
        super().__init__(0.5, seed)        # any number between 0 and 1 will do: Rhythm only answers 0 or 1

    rng = property(lambda self: self.rhythm, lambda self, r: setattr(self, "rhythm", Rhythm(r, self.k)))

    def reset(self, mdp, state, i):
        self.rhythm.new_game(mdp.layout_name)
        super().reset(mdp, state, i)


def make(name, seed=None):
    return RhythmPartner(int(name[4:]), seed)


for _n in NAMES:
    H.SCRIPTED[_n] = lambda n=_n: make(n)
    sa.SCRIPT_AGENTS[_n] = lambda n=_n: H.SafeAgent(make(n))


def build():
    """Per map: every player-game with 3+ standard subtasks as a string of 1 (the step did something) and 0 (it did not), sorted by the share of 1.

    Only steps inside standard subtasks; steps waited for a soup or for the teammate are left out, exactly as in the speed m.
    """
    from s3 import metrics as M
    from s3.h3a import LAYOUTS, MIN_SUB
    from s3.replay import load_games
    out = {l: [] for l in LAYOUTS}
    for meta, log in load_games():
        for i in (0, 1):
            lab = M.label_steps(log, i); own = [q for q in M.subtasks(log, i, lab) if q["std"] and q["kept"]]
            if len(own) < MIN_SUB:
                continue
            c = np.concatenate([lab["cls"][q["t0"]:q["t1"] + 1] for q in own]); c = c[(c != M.W_POT) & (c != M.W_COLL)]
            out[meta["layout"]].append(dict(moves="".join("1" if x == M.EFF else "0" for x in c), trial=int(meta["trial"]), pid=int(meta["pid"][i]), pair=sorted(int(p) for p in meta["pid"])))
    for l, v in out.items():
        v.sort(key=lambda x: x["moves"].count("1") / len(x["moves"])); out[l] = [[v[j] for j in part] for part in np.array_split(np.arange(len(v)), 9)]
    return dict(rule="player-games of each map sorted by raw speed and cut into ninths; 1 = the step did something, 0 = it did not; waiting left out", ninths=out)


if __name__ == "__main__":
    d = build()
    for l, v in d["ninths"].items():
        print(f"{l}: player-games per ninth {[len(g) for g in v]}, share of steps acting {[round(float(np.mean([x['moves'].count('1') / len(x['moves']) for x in g])), 3) for g in v]}, shortest recording {min(len(x['moves']) for g in v for x in g)} steps")
    if FILE.exists():
        print("rhythm.json already exists;", "identical" if json.loads(FILE.read_text()) == d else "DIFFERENT, not overwritten")
    else:
        FILE.write_text(json.dumps(d) + "\n"); print("wrote", FILE)
