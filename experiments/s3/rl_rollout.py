"""Games that involve a neural-network player, in the full ZSC-Eval env, with the S3 step log.

Same loop as harness.run_pair; only the logging differs. Needs the policy pool.
"""
import random

import numpy as np
import torch

import harness as H
import s3.partners  # noqa: F401  registers the S3 partners by name
from s3.rollout import Safe
from s3.steplog import Recorder


def play_net(layout, ego, partner, ego_pos, n_episodes, seed, slow_seed=None):
    """Yield (StepLog, partner script or None). ego / partner: run_pair specs, dict(config, actor) or dict(script)."""
    names = ["", ""]
    for spec, pos in ((ego, ego_pos), (partner, 1 - ego_pos)):
        if "script" in spec:
            names[pos] = "script:" + spec["script"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = H.make_env(layout, *names, seed=seed)
    for k, a in enumerate(env.script_agent):
        if a is not None:
            env.script_agent[k] = Safe(a.inner)
            if slow_seed is not None and hasattr(a.inner, "rng"):
                a.inner.rng = random.Random(slow_seed)
    nets = {pos: H.load_partner_net(spec) for spec, pos in ((ego, ego_pos), (partner, 1 - ego_pos)) if "script" not in spec}
    par = env.script_agent[1 - ego_pos]
    for _ in range(n_episodes):
        for a in env.script_agent:
            if a is not None:
                a.failed = 0
        obs, _, avail = env.reset()
        for pos, pol in nets.items():
            pol.reset(1, 2)
            pol.register_control_agent(0, pos)
        rec, reward, judged = Recorder(layout, env.base_env.mdp), 0, []
        rec.state(env.base_env.state)
        for _ in range(H.EPISODE_LENGTH):
            acts = [0, 0]
            for pos, pol in nets.items():
                a = pol.step(np.asarray(obs[pos])[None], [(0, pos)], deterministic=False,
                             available_actions=np.asarray(avail[pos])[None])
                acts[pos] = int(np.asarray(a).reshape(-1)[0])
            obs, _, _, done, info, avail = env.step([[acts[0]], [acts[1]]])
            joint = env.history_sa[-2][1]  # the joint action that was executed, scripted agents included
            rec.step(joint, info["shaped_info_by_agent"],
                     [True if a is None else getattr(a.inner, "acted", True) for a in env.script_agent])
            judged.append([None if a is None else getattr(a.inner, "side", None) for a in env.script_agent])
            rec.state(env.base_env.state)
            reward += sum(info["sparse_r_by_agent"])
        assert done[0]
        log = rec.finish()
        log.reward, log.judged = reward, judged
        log.failed = [0 if a is None else a.failed for a in env.script_agent]
        assert reward == info["episode"]["ep_sparse_r"]
        yield log, (par.inner if par is not None else None)
