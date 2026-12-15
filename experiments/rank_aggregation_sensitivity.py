"""Compare equally weighted per-layout Kendall tau-b to ranking mean scores across layouts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from s2_rank_analysis import LAYOUTS, POOLS, correlations, interval, score_draws, score_grid
from s2_validate import atomic_csv


def compare(directory):
    episodes = pd.read_csv(directory / "episodes.csv", keep_default_na=False)
    draws = score_draws(score_grid(episodes))
    pools = POOLS + ["S2"]
    proxy = draws[..., pools.index("S5")]
    by_pool = {}
    for name in ("R", "Stochastic", "Reactive", "S2"):
        tau, _ = correlations(draws[..., pools.index(name)], proxy)
        by_pool[name] = (tau[:, :len(LAYOUTS)].mean(axis=1), tau[:, -1])
    rows = []
    reference_mean, reference_score = by_pool["R"]
    for name, (mean_tau, score_tau) in by_pool.items():
        row = {"pool": name}
        for label, estimate in (
                ("mean_layout_tau", mean_tau),
                ("score_first_tau", score_tau),
                ("mean_layout_delta_vs_R", mean_tau - reference_mean),
                ("score_first_delta_vs_R", score_tau - reference_score),
                ("mean_layout_minus_score_first", mean_tau - score_tau),
                ("delta_vs_R_mean_layout_minus_score_first",
                 (mean_tau - reference_mean) - (score_tau - reference_score))):
            interval(row, label, estimate)
        rows.append(row)
    result = pd.DataFrame(rows)
    published = pd.read_csv(directory / "alignment.csv").query("layout == 'all_equal'").set_index("pool")
    for observed, metric in (("score_first_tau", "tau_s5"), ("score_first_delta_vs_R", "delta_tau_s5_vs_R")):
        for suffix in ("", "_low", "_high"):
            np.testing.assert_allclose(result[observed + suffix], published.loc[result.pool, metric + suffix],
                                       atol=1e-12, rtol=0)
    atomic_csv(result, directory / "aggregation_sensitivity.csv")
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    compare(parser.parse_args().directory)
