"""Do speed, path and overall efficiency measure what they claim? Post-hoc, report only: the three metrics were fixed on 2026-12-15, this was run on 2026-12-18.

  python -W ignore -m s3.v3.metric_check run results/s3a_metric_check_v1.csv      games with partners whose answer we set ourselves, resumable
  python -W ignore -m s3.v3.metric_check agents results/s3a_metric_check_v1.csv   1. change one thing: which metric moves, and by how much?
  python -W ignore -m s3.v3.metric_check people                                   2. the same person twice, on another map, and the score of the pair on another map
  python -W ignore -m s3.v3.metric_check ruler                                    3. how small a difference does the likeness check (8.2, A1) notice?

The partner is the script of S3-A with three knobs. Egos: six methods, checkpoints 1-2 (the tuning ones), only as company; their scores are not read.
"""
import random, sys, zlib
import numpy as np, pandas as pd
import harness as H
from s3.games import KEY, LAYOUTS
from s3.h3a import COUNTS, MIN_SUB, add_terms
from s3.partners import ONION_JOB, SOUP_JOB
from s3.v2.partners import NearPartner
from s3.steplog import DIRS
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.script_agent import script_agent as sa

METHODS, SEEDS, GAMES = ("sp", "e3t", "fcp", "mep", "hsp", "cole"), (1, 2), 2
#          p: chance to act on a step | q: chance per step to start a detour | share of onions when both jobs are possible
KNOBS = {"unchanged": (1, 0, .5), **{f"slow {p}": (p, 0, .5) for p in (.8, .6, .4, .25)}, **{f"detour {q}": (1, q, .5) for q in (.03, .06, .12, .2)},
         "slow .6 + detour .06": (.6, .06, .5), "slow .4 + detour .12": (.4, .12, .5), "mostly onions": (1, 0, .95), "mostly soups": (1, 0, .05)}
NAMES = {f"known_{i}": k for i, k in enumerate(KNOBS)}


class Known(NearPartner):
    """A detour is one step away, one step back, and a turn to the tile it was facing. The wrapper writes down these steps itself, so the true share is known without the metric."""

    def __init__(self, p, q, onions, seed=None):
        super().__init__(p, seed); self.q = q
        assert self.inner.period_name == [ONION_JOB, SOUP_JOB]; self.inner.probs = np.array([onions, 1 - onions])

    def reset(self, mdp, state, i):
        self.plan, self.extra, self.r2 = [], [], random.Random(self.rng.getrandbits(64)); super().reset(mdp, state, i)

    def step(self, mdp, state, i):
        self.extra.append(False); return super().step(mdp, state, i)

    def _unfidget(self, mdp, state, i):
        me, mate = state.players[i], state.players[1 - i].position; floor = set(mdp.get_valid_player_positions())
        if self.plan and self.plan[0][1] != me.position: self.plan = []                      # the teammate got in the way: give up the rest of the detour
        if not self.plan and self.r2.random() < self.q:
            free = [d for d in DIRS if Action.move_in_direction(me.position, d) in floor - {mate}]
            if free:
                d = self.r2.choice(free); self.plan = [(d, me.position), ((-d[0], -d[1]), Action.move_in_direction(me.position, d))]
                if Action.move_in_direction(me.position, me.orientation) not in floor: self.plan.append((me.orientation, me.position))
        if self.plan:
            self.extra[-1], self.last = True, None; return self.plan.pop(0)[0]
        return super()._unfidget(mdp, state, i)


for _n, _k in NAMES.items():
    H.SCRIPTED[_n] = lambda k=_k: Known(*KNOBS[k]); sa.SCRIPT_AGENTS[_n] = lambda k=_k: H.SafeAgent(Known(*KNOBS[k]))


def jobs(stage):
    return [dict(stage=stage, layout=l, ego=f"{m}{s}", partner=p, ego_pos=pos, n=GAMES) for l in LAYOUTS for p in NAMES for m in METHODS for s in SEEDS for pos in (0, 1)]


def work(j):
    from pools import ego_spec
    from s3 import metrics as M
    from s3.rl_rollout import play_net
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31; rows = []
    try:
        for e, (log, inner) in enumerate(play_net(j["layout"], ego_spec(j["layout"], j["ego"][:-1], int(j["ego"][-1])), dict(script=j["partner"]), j["ego_pos"], j["n"], seed, slow_seed=seed)):
            i = 1 - j["ego_pos"]; lab = M.label_steps(log, i); sub = [r for r in M.subtasks(log, i, lab) if r["std"]]; extra = np.array(inner.extra) & (lab["cls"] == M.EFF)
            rows.append({**{k: j[k] for k in KEY}, "episode": e, "knob": NAMES[j["partner"]], "failed": log.failed[i], "n_sub": len(sub), "onions": sum(r["side"] == "O" for r in sub), **{k: int(sum(r[k] for r in sub)) for k in COUNTS}, "extra": sum(int(extra[r["t0"]:r["t1"] + 1].sum()) for r in sub)})
        return rows
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True); return []


def read(d, by):
    """The three metrics and the share of steps without waiting, from summed counts; `kept` = 1 - the wrapper's own share of detour steps."""
    s = d.groupby(by, sort=False)[COUNTS + ["extra", "n_sub", "onions"]].sum(); t = add_terms(s)
    return pd.DataFrame(dict(speed=t.m, path=t.LM, overall=t.LT, free=t.e, kept=1 - s.extra / s.M, onions=s.onions / s.n_sub))


def agents(csv):
    d = pd.read_csv(csv); n = d.groupby(["partner", "layout"]).size(); assert len(n) == len(KNOBS) * 3 and (n == 48).all(), "the run is not complete"
    print(f"{len(d)} games, script errors {int(d.failed.sum())}; 48 games per partner and map"); v = read(d, ["knob", "layout"]); geo = lambda x: np.exp(np.log(x).groupby("knob", sort=False).mean())
    base = v.loc["unchanged"]; rel = v / base.reindex(v.index.get_level_values("layout")).to_numpy()
    print("\nthe unchanged partner, raw values: "); print(base.round(2).to_string())
    rng = np.random.default_rng(0); boot = []
    cell = {k: g[COUNTS].to_numpy(float) for k, g in d.groupby(["knob", "layout"])}
    for b in range(1000):
        x = {k: (lambda a: (1 - (a[5:8].sum()) / (a[2] - a[3] - a[4]), a[0] / a[1], a[0] / a[2]))(g[rng.integers(0, len(g), len(g))].sum(0)) for k, g in cell.items()}
        boot.append([[np.exp(np.mean([np.log(x[k, l][i] / x["unchanged", l][i]) for l in LAYOUTS])) for i in range(3)] for k in KNOBS])
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0); r = geo(rel); rows = []
    for i, (k, (p, q, o)) in enumerate(KNOBS.items()):
        want = dict(speed=p, path=r.kept[k] if q else 1.0)
        rows.append({"what we changed": k, "speed set": p, "read": f"{r.speed[k]:.2f} [{lo[i, 0]:.2f}, {hi[i, 0]:.2f}]", "path set": round(want["path"], 2), "read ": f"{r.path[k]:.2f} [{lo[i, 1]:.2f}, {hi[i, 1]:.2f}]", "product": round(p * want["path"], 2), "overall read": f"{r.overall[k]:.2f} [{lo[i, 2]:.2f}, {hi[i, 2]:.2f}]", "without waiting": round(r.free[k], 2), "onion share": round(v.loc[k].onions.mean(), 2)})
    print("\nrelative to the unchanged partner, average of the three maps [95% interval]"); print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame({"changed": list(KNOBS), "speed_set": [k[0] for k in KNOBS.values()], "path_set": [r.kept[k] if KNOBS[k][1] else 1. for k in KNOBS], **{f"{c}_read": r.loc[list(KNOBS), c].to_numpy() for c in ("speed", "path", "overall")}}).round(4).to_csv("results/analysis/s3a_v3/metric_check.csv", index=False)
    e = [(abs(rel.speed[k, l] - p), abs(rel.path[k, l] - (rel.kept[k, l] if q else 1)), k, l) for k, (p, q, o) in KNOBS.items() for l in LAYOUTS]
    print(f"\nsingle maps, largest miss: speed {max(e)[0]:.3f} {max(e)[2:]}, path {max(e, key=lambda x: x[1])[1]:.3f} {max(e, key=lambda x: x[1])[2:]}; average miss: speed {np.mean([x[0] for x in e]):.3f}, path {np.mean([x[1] for x in e]):.3f}")
    print("\nwaiting must not count as slow: the same partner next to different egos, per map the smallest and largest share of steps without waiting, and speed")
    w = read(d, ["knob", "layout", "ego"])
    for k in ("unchanged", "slow 0.6", "slow 0.4"): print(f"   {k:10s} " + "; ".join(f"{l} without waiting {g.free.min():.2f}-{g.free.max():.2f}, speed {g.speed.min():.2f}-{g.speed.max():.2f}" for l, g in w.loc[k].groupby("layout")))


def people():
    from s3.h3a import fast_icc, icc_pair, subtask_table
    from s3.replay import load_games
    sub = subtask_table(); key = ["layout", "trial", "pair", "pid"]; n = sub.groupby(key).size(); v = add_terms(sub.groupby(key)[COUNTS].sum())[n >= MIN_SUB].reset_index(); rng = np.random.default_rng(zlib.crc32(b"S3-metric-check"))
    v["made-up"] = v.pid.map({p: rng.normal() for p in sorted(v.pid.unique())}) + 10; C = {"m": "speed", "LM": "path", "LT": "overall", "made-up": "made-up"}
    print(f"{len(v)} player-games of {v.pid.nunique()} people")
    two = v[v.pair.map(v.groupby("pair").trial.nunique()) >= 2].reset_index(drop=True); pairs = sorted(two.pair.unique()); at = {p: np.nonzero((two.pair == p).values)[0] for p in pairs}; ids = [pd.factorize(two.layout)[0], two.pid.values, two.trial.values]
    print(f"\nthe same person on other maps (ICC, {len(pairs)} pairs with two maps or more) [95% interval]")
    for c in ("m", "LM", "LT"):
        b = []
        for _ in range(2000): i = [at[pairs[k]] for k in rng.integers(0, len(pairs), len(pairs))]; j = np.concatenate(i); b.append(fast_icc(two[c].values[j], *(a[j] for a in ids), np.concatenate([np.full(len(x), k) for k, x in enumerate(i)]))[0])
        print(f"   {C[c]:8s} {icc_pair(two.assign(copy_id=0), c)[0]:.2f} [{np.nanpercentile(b, 2.5):.2f}, {np.nanpercentile(b, 97.5):.2f}]")
    soups = {(m["layout"], m["trial"]): 400 * log.reward / 20 / log.T for m, log in load_games()}; g = v.groupby(["layout", "trial", "pair"])[list(C)].mean().reset_index(); g["score"] = [soups[k] for k in zip(g.layout, g.trial)]
    for c in (*C, "score"): g[c] = g.groupby("layout")[c].transform(lambda x: (x.rank() - x.rank().mean()) / x.rank().std())
    every = sorted(g.pair.unique()); P = {l: g[g.layout == l].set_index("pair").reindex(every) for l in LAYOUTS}
    def corr(a, b, w): ok = np.isfinite(a) & np.isfinite(b) & (w > 0); a, b, w = a[ok], b[ok], w[ok]; a, b = a - np.average(a, weights=w), b - np.average(b, weights=w); return (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())
    W = np.vstack([np.ones(len(every)), rng.multinomial(len(every), np.full(len(every), 1 / len(every)), 4000)]).astype(float)
    for title, combos in (("with the score of the SAME game", [(l, l) for l in LAYOUTS]), ("with the score of the same pair on ANOTHER map (six combinations of maps)", [(a, b) for a in LAYOUTS for b in LAYOUTS if a != b])):
        print(f"\naverage of the two players {title}: rank correlation inside a map [95% interval]")
        for c in (*C, "score"):
            if c == "score" and combos[0][0] == combos[0][1]: continue
            r = np.array([np.nanmean([corr(P[a][c].to_numpy(), P[b].score.to_numpy(), w) for a, b in combos]) for w in W]); print(f"   {C.get(c, 'the score itself'):17s}{r[0]:+.2f} [{np.percentile(r[1:], 2.5):+.2f}, {np.percentile(r[1:], 97.5):+.2f}]")


def ruler_check():
    from s3.v2.validate import ruler
    from s3.v3.validate import METRICS, SEED_A1, people as segments
    h, _, _ = segments(); me = h.assign(unit=np.arange(len(h)))
    print("people as their own partners, made worse on purpose: distance / limit per map (over 1 = the check notices)")
    for c, steps in (("speed", (1, .95, .9, .85, .8, .75, .7)), ("path", (1, .98, .96, .94, .92, .9)), ("efficiency", (1, .95, .9, .85, .8, .75, .7))):
        for f in steps: r = ruler(h, me.assign(**{c: me[c] * f}), [c], SEED_A1).ratio; print(f"   {c:11s}x {f:<5}" + " ".join(f"{x:.2f}" for x in r) + f"   maps inside {int((r <= 1).sum())}/3")
    avg = me.assign(**{c: me.groupby("layout")[c].transform("mean") for c in METRICS}); r = ruler(h, avg, METRICS, SEED_A1); print("everybody exactly average (right mean, no slow and no fast ones): " + "; ".join(f"{c} " + " ".join(f"{x:.2f}" for x in g.ratio) for c, g in r.groupby("metric", sort=False)))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        from s3.v2 import run as V2
        V2.jobs, V2.work = jobs, work; V2.main("metric_check", sys.argv[2])
    else:
        dict(agents=lambda: agents(sys.argv[2]), people=people, ruler=ruler_check)[sys.argv[1]]()
