"""Manipulation check for the scripted partners.

Pairs each bot with the same ego (FCP seed 1) and counts the bot's events in the
first half (t<=200) and second half (t>200) of each episode. Expected:
  S2: onion-in-pot share rises with p; S3: idle/useless moves rise with eps;
  S4: onion share flips between halves.
"""
import sys

import numpy as np
import pandas as pd

import harness
from pools import ego_spec

KEYS = ["PLACEMENT_IN_POT", "USEFUL_DISH_PICKUP", "delivery", "IDLE_MOVEMENT"]


def run(layout, bot, n=6):
    ego = ego_spec(layout, "fcp", 1)
    env = harness.make_env(layout, "", "script:" + bot, seed=0)
    pol = harness.load_policy(ego["config"], ego["actor"])
    rows = []
    for ep in range(n):
        obs, _, avail = env.reset()
        pol.reset(1, 2)
        pol.register_control_agent(0, 0)
        half = {h: {k: 0 for k in KEYS} for h in ("1st", "2nd")}
        rew = 0
        for t in range(harness.EPISODE_LENGTH):
            a = pol.step(np.asarray(obs[0])[None], [(0, 0)], deterministic=False,
                         available_actions=np.asarray(avail[0])[None])
            obs, _, _, done, info, avail = env.step([[int(np.asarray(a).reshape(-1)[0])], [0]])
            h = "1st" if t < 200 else "2nd"
            for k in KEYS:
                half[h][k] += info["shaped_info_by_agent"][1][k]
            if done[0]:
                rew = info["episode"]["ep_sparse_r"]
                break
        for h in half:
            rows.append(dict(layout=layout, bot=bot, ep=ep, half=h, reward=rew, **half[h]))
    return rows


if __name__ == "__main__":
    rows = []
    for L in ["random1", "random3", "unident_s"]:
        for bot in harness.SCRIPTED:
            rows += run(L, bot)
    df = pd.DataFrame(rows)
    g = df.groupby(["layout", "bot", "half"])[KEYS + ["reward"]].mean()
    g["onion_share"] = g.PLACEMENT_IN_POT / (g.PLACEMENT_IN_POT + g.USEFUL_DISH_PICKUP + 1e-9)
    pd.set_option("display.width", 200)
    print(g.round(2).to_string())
    g.reset_index().to_csv("results/analysis/bot_validation.csv", index=False)
