"""Pilot for G1 "Code vs. Weights": do HW3's hand-written code teacher and the network
distilled from it generalize to opponents they were not built or trained against?

Two policies (both read the same 84-D Astro Party observation):
  teacher   the rule-based `Expert` program from the HW3 training script (code)
  student   the PPO checkpoint distilled from it by DAgger + kickstarted PPO (weights)

Opponents:
  train            rusher, sniper (the two TA bots both policies were tuned against)
  heldout_param    RuleBot with style parameters never used in HW3
  heldout_behavior small hand-written bots with different behaviour (camper, berserker)

Every (policy, opponent) pair plays the same seeds, with the same win rule as
eval_astro_party.py (win = only our ship alive; a 1500-step draw is not a win).

Run with the HW3 conda env, e.g.
  PYTHONNOUSERSITE=1 conda run -n rl_assignment_3 python pilot_heldout.py --seeds 100
HW3 files are only imported, never modified.
"""
import argparse
import csv
import importlib.util
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HW3 = os.path.expanduser("~/RL/hw3/rl_assignment_3")
ASTRO_DIR = os.path.join(HW3, "astro_party")
STAGING = os.path.join(HW3, "codex_astro", "submission_v2_staging")
DEFAULT_MODEL = os.path.join(STAGING, "model_astro_party.zip")
DEFAULT_TEACHER = os.path.join(STAGING, "train_astro_party.py")

sys.path.insert(0, ASTRO_DIR)

# Filled per worker process by _init_worker.
_POLICIES = {}
_OPPONENTS = {}


# ----------------------------------------------------------------------------- opponents
def build_opponents():
    """name -> (split, obs -> Box(3) action). Imports happen here so workers own them."""
    from models.rusher_bot import rusher_bot_action
    from models.sniper_bot import (RuleBot, State, TURN_STEP, _flee, _wrap, intercept_time,
                                   line_of_sight)
    from envs.game import BULLET_SPEED

    def aim_err(s, lead=True):
        dx, dy = s.dx, s.dy
        if lead:
            t = intercept_time(dx, dy, s.ovx, s.ovy, BULLET_SPEED)
            if t is not None:
                dx, dy = dx + s.ovx * t, dy + s.ovy * t
        return _wrap(math.atan2(dx, -dy) - s.ang)

    def clip(x):
        return max(-1.0, min(1.0, x))

    def camper(obs):
        """Holds position (brakes along its heading), turns to lead the target, fires on clear shots."""
        s = State(obs)
        if not s.opp_alive:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if s.me_astro:
            turn, thrust, shoot = _flee(s)
            return np.array([turn, thrust, -1.0], dtype=np.float32)
        err = aim_err(s)
        fwd = s.vx * s.hx + s.vy * s.hy
        thrust = -0.6 if fwd > 20.0 else (0.3 if fwd < -20.0 else 0.0)
        clear = line_of_sight(s.px, s.py, s.px + s.dx, s.py + s.dy, s.asteroids)
        shoot = abs(err) < 0.12 and clear
        return np.array([clip(err / TURN_STEP), thrust, 1.0 if shoot else -1.0], dtype=np.float32)

    def berserker(obs):
        """Charges straight at the opponent at full thrust, fires whenever roughly aligned (no lead, no dodge)."""
        s = State(obs)
        if not s.opp_alive:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if s.me_astro:
            turn, thrust, shoot = _flee(s)
            return np.array([turn, thrust, -1.0], dtype=np.float32)
        err = aim_err(s, lead=False)
        shoot = abs(err) < 0.35
        return np.array([clip(err / TURN_STEP), 1.0, 1.0 if shoot else -1.0], dtype=np.float32)

    from models.sniper_bot import sniper_bot_action
    return {
        "rusher": ("train", rusher_bot_action),
        "sniper": ("train", sniper_bot_action),
        # parameter held-out: same RuleBot code, styles never used in HW3 training
        "kiter": ("heldout_param", RuleBot(near=520.0, far=720.0, fire_tol=0.7, dodge=True)),
        "brawler": ("heldout_param", RuleBot(near=60.0, far=160.0, fire_tol=1.6, dodge=True)),
        "midrange_nododge": ("heldout_param", RuleBot(near=280.0, far=440.0, fire_tol=1.0, dodge=False)),
        "quickdraw": ("heldout_param", RuleBot(near=200.0, far=400.0, fire_tol=2.0, dodge=True, max_shot_time=0.6)),
        # behaviour held-out: different control logic (pilot only; the final pool is written blind)
        "camper": ("heldout_behavior", camper),
        "berserker": ("heldout_behavior", berserker),
    }


# ----------------------------------------------------------------------------- policies
def build_policies(model_path, teacher_path):
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("hw3_teacher", teacher_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    teacher = mod.Expert(**mod.EXPERT_KW)
    model = PPO.load(model_path, device="cpu")
    return {
        "teacher": teacher,
        "student": lambda o: model.predict(o, deterministic=True)[0],
    }


def _init_worker(model_path, teacher_path, policies):
    global _POLICIES, _OPPONENTS
    pol = build_policies(model_path, teacher_path)
    _POLICIES = {k: v for k, v in pol.items() if k in policies}
    _OPPONENTS = build_opponents()


def play(job):
    """One duel; same loop and win rule as eval_astro_party.play()."""
    from eval_astro_party import decode_action
    from envs.eval_astro_party_env import AstroPartyEvalEnv

    policy, opponent, seed = job
    me, opp = _POLICIES[policy], _OPPONENTS[opponent][1]
    env = AstroPartyEvalEnv(render_mode=None)
    obs, _ = env.reset(seed=seed)
    done, steps = False, 0
    while not done:
        obs, _, terms, truncs, _ = env.step({
            "ship1": decode_action(me(obs["ship1"])),
            "ship2": decode_action(opp(obs["ship2"])),
        })
        steps += 1
        done = terms["ship1"] or truncs["ship1"]
    a1, a2 = env.ships["ship1"].alive, env.ships["ship2"].alive
    env.close()
    outcome = "win" if (a1 and not a2) else ("loss" if (a2 and not a1) else "draw")
    return policy, opponent, seed, outcome, steps


# ----------------------------------------------------------------------------- stats
def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def summarize(rows, splits, policies, opponents):
    lines = []
    head = f"{'policy':<9}{'opponent':<18}{'split':<18}{'win%':>6}  {'95% CI':<13}{'W/D/L':>12}{'steps':>7}"
    lines += [head, "-" * len(head)]
    per_split = {}
    for p in policies:
        for o in opponents:
            r = [x for x in rows if x[0] == p and x[1] == o]
            if not r:
                continue
            n = len(r)
            w = sum(x[3] == "win" for x in r)
            d = sum(x[3] == "draw" for x in r)
            lo, hi = wilson(w, n)
            steps = np.mean([x[4] for x in r])
            lines.append(f"{p:<9}{o:<18}{splits[o]:<18}{100 * w / n:>5.0f}%  [{100 * lo:3.0f}, {100 * hi:3.0f}]%{w:>5}/{d}/{n - w - d:<4}{steps:>7.0f}")
            per_split.setdefault((p, splits[o]), []).append(w / n)
        lines.append("")
    lines.append("Mean win rate by split (unweighted mean over opponents) and generalization gap:")
    for p in policies:
        tr = np.mean(per_split.get((p, "train"), [np.nan]))
        parts = [f"train {100 * tr:.0f}%"]
        for sp in ("heldout_param", "heldout_behavior"):
            v = np.mean(per_split.get((p, sp), [np.nan]))
            parts.append(f"{sp} {100 * v:.0f}% (gap {100 * (tr - v):+.0f} pts)")
        lines.append(f"  {p:<9}" + " | ".join(parts))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--policies", default="teacher,student")
    ap.add_argument("--opponents", default="all", help="comma list or 'all'")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()

    os.chdir(ASTRO_DIR)  # HW3 modules expect to run from astro_party/
    policies = a.policies.split(",")
    all_opp = build_opponents()
    opponents = list(all_opp) if a.opponents == "all" else a.opponents.split(",")
    splits = {k: v[0] for k, v in all_opp.items()}
    seeds = list(range(a.seed_base, a.seed_base + a.seeds))
    jobs = [(p, o, s) for p in policies for o in opponents for s in seeds]

    os.makedirs(a.out, exist_ok=True)
    tag = f"seeds{a.seed_base}-{a.seed_base + a.seeds - 1}"
    t0 = time.time()
    rows = []
    with Pool(a.workers, initializer=_init_worker, initargs=(a.model, a.teacher, policies)) as pool:
        for i, r in enumerate(pool.imap_unordered(play, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 50 == 0 or i == len(jobs):
                print(f"[{time.time() - t0:6.0f}s] {i}/{len(jobs)} games", flush=True)
    rows.sort(key=lambda x: (x[0], x[1], x[2]))

    with open(os.path.join(a.out, f"games_{tag}.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["policy", "opponent", "split", "seed", "outcome", "steps"])
        for p, o, s, out, st in rows:
            wr.writerow([p, o, splits[o], s, out, st])
    text = summarize(rows, splits, policies, opponents)
    text = (f"model:   {a.model}\nteacher: {a.teacher}\nseeds:   {seeds[0]}-{seeds[-1]}  "
            f"({len(jobs)} games, {time.time() - t0:.0f}s)\n\n") + text
    with open(os.path.join(a.out, f"summary_{tag}.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
