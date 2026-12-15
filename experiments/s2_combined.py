"""Estimate the human distance of the locked equal-mixture S2 pool."""
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from partner_likeness import agent_metrics
from s2_validate import CORE, LAYOUTS, atomic_csv, heldout_episodes, human_halves, primary_episodes
from s2_refine import record

RESULTS = Path(__file__).resolve().parent / "results"
SOURCE = RESULTS / "s2_20261214"
OUT = RESULTS / "step4_20261214"


def analyze(episodes, name):
    h = pd.read_csv(SOURCE / "human_metrics.csv")
    ceilings = pd.read_csv(SOURCE / "noise_ceiling.csv").set_index(["layout", "metric"])
    data = agent_metrics(episodes.loc[episodes.group.isin(["Stochastic", "Reactive"])])
    data = data[data.who == "partner"]
    rows = []
    for layout in LAYOUTS:
        d = data[data.layout == layout]
        if d.groupby("group").size().nunique() != 1:
            raise ValueError("Unequal number of episodes per pool")
        for metric in CORE:
            groups = [d.loc[d.group == g, metric].dropna().to_numpy() for g in ("Stochastic", "Reactive")]
            vals = np.concatenate(groups)
            weights = np.concatenate([np.full(len(x), 0.5 / len(x)) for x in groups])
            order = np.argsort(vals)
            rng = np.random.default_rng(zlib.crc32(f"s2-400-v1|sample|{layout}|{metric}".encode()))
            distances = []
            for half, _ in human_halves(h, metric, layout, 300, "distance"):
                mix = rng.choice(vals[order], size=len(half), p=weights[order])
                distances.append(wasserstein_distance(half, mix))
            p95 = ceilings.loc[(layout, metric), "ceiling_p95"]
            dist = float(np.median(distances))
            rows.append(dict(layout=layout, metric=metric, stochastic_n=len(groups[0]),
                             reactive_n=len(groups[1]), distance=dist, p95=p95, ratio=dist/p95))
    table = pd.DataFrame(rows)
    atomic_csv(table, OUT / f"combined_{name}.csv")
    print(record(OUT / f"combined_{name}.json",
                 dict(core_pass=int((table.ratio<=1).sum()), partner_episodes=len(data),
                      mixture="equal probability per constituent; equal sampling within its eligible values")))
    print(table.pivot(index="layout",columns="metric",values="ratio")[list(CORE)].round(3))


if __name__ == "__main__":
    analyze(primary_episodes(SOURCE, heldout_episodes(SOURCE)), "validation")
    replication = OUT / "replication"
    if (replication / "result.json").exists():
        analyze(pd.read_csv(replication / "episodes.csv", keep_default_na=False), "replication")
