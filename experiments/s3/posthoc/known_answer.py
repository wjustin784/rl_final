"""Post-hoc, report only: do the speed and path metrics read back an answer that is known beforehand?

Test partners with a built-in speed and a built-in number of wasted steps, measured with the same code as 4.4.
  slow    every step is taken with probability p, else STAY (the same wrapper as the S3 partners)
  detour  now and then the partner walks one step away, comes back and turns to face the same tile as before.
          The wrapper counts these steps itself, so the true path ratio is known without using the metric.
Two bases: `script` = the ZSC-Eval script that every S3 partner uses; `direct` = the same script made to go to the
nearest target and never move at random. ZSC-Eval files are not touched. Part C switches on one of the two at a time.

  python -W ignore s3/posthoc/known_answer.py [games per cell, default 50]
"""
import sys; sys.path.insert(0, ".")
import multiprocessing as mp
import random
import zlib
import numpy as np, pandas as pd
from s3 import metrics as M
from s3.h3a import LAYOUTS
from s3.partners import ONION_JOB, SOUP_JOB, SlowPartner
from s3.rollout import Action, Safe, build, play
from s3.steplog import DIRS
P, Q = 0.5607, 0.05          # p of slow_both_s2; chance per step of starting a detour
BASES = {"script": (False, False), "direct": (True, True), "nearest only": (True, False), "no random move only": (False, True)}
PARTNERS = {"normal": (1, 0), "slow only": (P, 0), "detour only": (1, Q), "slow and detour": (P, Q)}


class Known(SlowPartner):
    def __init__(self, p, q, base, seed):
        super().__init__(p, p, seed)
        nearest, self.steady = BASES[base]
        self.q, self.rng2, self._script = q, random.Random(seed + 1), self.inner.step
        if nearest:
            self.inner.periods_config = {ONION_JOB: dict(prob=.5, args=dict(random_put=False, random_pot=False, random_onion=False)),
                                         SOUP_JOB: dict(prob=.5, args=dict(random_dish=False, random_soup=False))}
        self.inner.step = self._inner_step

    def reset(self, mdp, state, player_idx):
        self.plan, self.added, self.home = [], [], None
        super().reset(mdp, state, player_idx)

    def step(self, mdp, state, player_idx):
        self.added.append(False)
        return super().step(mdp, state, player_idx)

    def _inner_step(self, mdp, state, i):
        me, mate = state.players[i], state.players[1 - i].position
        if self.steady:
            self.inner.stuck_time = 0       # the script moves at random after 3 steps on one cell; switch that off
        if self.plan and self.plan[0][1] != me.position:
            self.plan = []                  # the teammate got in the way: give up the rest of the detour
        if not self.plan and self.rng2.random() < self.q:
            floor = set(mdp.get_valid_player_positions()) - {mate}
            free = [d for d in DIRS if Action.move_in_direction(me.position, d) in floor]
            if free:
                d = self.rng2.choice(free)
                self.plan = [(d, me.position), ((-d[0], -d[1]), Action.move_in_direction(me.position, d))]
                if Action.move_in_direction(me.position, me.orientation) not in set(mdp.get_valid_player_positions()):
                    self.plan.append((me.orientation, me.position))     # turn back to the counter it was facing
        if self.plan:
            self.added[-1] = True
            return self.plan.pop(0)[0]
        return self._script(mdp, state, i)


class Still:
    """A teammate that never moves."""
    def reset(self, *a): pass
    def step(self, *a): return Action.STAY


def cell(j):
    base, name, lay, mate, pos, n = j
    seed = zlib.crc32(repr(("known",) + j[:5]).encode()) % 2 ** 31
    inner = Known(*PARTNERS[name], base, seed)
    pair = [build("normal_partner") if mate == "script" else Safe(Still()), Safe(inner)]
    rows = []
    for ep, (log, _) in enumerate(play(lay, pair if pos == 0 else pair[::-1], seed, n)):
        lab, added = M.label_steps(log, 1 - pos), np.array(inner.added)
        s = [r for r in M.subtasks(log, 1 - pos, lab) if r["std"]]
        rows.append(dict(base=base, partner=name, layout=lay, mate=mate, pos=pos, ep=ep, score=log.reward,
                         **{k: sum(r[k] for r in s) for k in ("L", "M", "T", "W_pot", "W_coll", "W_stay", "W_wall", "W_int")},
                         added=sum(int((added & (lab["cls"] == M.EFF))[r["t0"]:r["t1"] + 1].sum()) for r in s)))
    return rows


def levels(d):
    """Path, speed and true path factor of one partner on one map (sums over all games)."""
    s = d.sum(numeric_only=True)
    other, free = s.W_stay + s.W_wall + s.W_int, s["T"] - s.W_pot - s.W_coll
    return pd.Series(dict(path=s.L / s.M, speed=1 - other / free, true=1 - s.added / s.M, score=d.score.mean()))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    jobs = [(b, p, l, "script", pos, n) for b in ("script", "direct") for p in PARTNERS for l in LAYOUTS for pos in (0, 1)]
    jobs += [(b, p, "unident_s", "still", pos, n) for b in ("script", "direct") for p in PARTNERS for pos in (0, 1)]
    jobs += [(b, "normal", l, "script", pos, n) for b in ("nearest only", "no random move only") for l in LAYOUTS for pos in (0, 1)]
    with mp.get_context("fork").Pool(12) as pool:
        d = pd.DataFrame([r for rows in pool.imap_unordered(cell, jobs) for r in rows])
    v = d.groupby(["mate", "base", "partner", "layout"])[[c for c in d.columns if c not in ("mate", "base", "partner", "layout", "pos", "ep")]].apply(levels)
    print(f"{len(d)} games, {n} per cell")
    print("\n[A. alone: the teammate stands still in the other room, unident_s]\n   raw levels; a partner that always takes the shortest way should read path 1.00")
    print(v.loc["still"].droplevel("layout")[["path", "speed", "score"]].round(3).to_string())
    print("\n[B. the 4.4 situation: next to normal_partner, as a ratio to the normal partner, average over the three maps]")
    out = []
    for b in ("script", "direct"):
        w = np.log(v.loc["script"].loc[b][["path", "speed", "true"]])
        for p, (sp, q) in PARTNERS.items():
            r = np.exp((w.loc[p] - w.loc["normal"]).mean())
            t = np.exp(w.loc[p, "true"].mean())
            out.append(dict(base=b, partner=p, speed_set=sp, speed_read=r.speed, path_set=t, path_read=r.path))
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print("\n[raw path levels next to normal_partner]"); print(v.loc["script"].path.unstack("layout").round(2).to_string())
    print("\n[C. which habit of the script costs the steps? path level of the normal partner]")
    c = v.loc["script"].xs("normal", level="partner").path.unstack("layout"); c["average"] = np.exp(np.log(c).mean(1)); print(c.loc[list(BASES)].round(3).to_string())
    print("\n[scores next to normal_partner]"); print(v.loc["script"].score.unstack("layout").round(0).to_string())
