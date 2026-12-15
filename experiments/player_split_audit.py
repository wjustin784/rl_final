"""Independent split checks, replay of changed cells, and descriptive paired comparisons."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

import player_split as s
import s2_rank_analysis as analysis
from s2_validate import atomic_csv


def audit():
    folder = s.OUT / "ranking"
    split = pd.read_csv(s.OUT / "split.csv")
    groups = {
        k: set(t.player_0_id) | set(t.player_1_id) for k, t in split.groupby("role")
    }
    assert sum(map(len, groups.values())) == 38 and len(groups) == 4
    assert all(a.isdisjoint(b) for a, b in combinations(groups.values(), 2))
    for role in ["calibration", "validation"]:
        h = pd.read_csv(s.OUT / role / "human_metrics.csv")
        assert set(h.unit) == set(
            "h" + split.loc[split.role == role, "trial_id"].astype(str)
        )
    for l, d in s.read(s.OUT / "s5/validation.json")["layouts"].items():
        for group in ["train", "test"]:
            ids = split[(split.role == "s5_" + group) & (split.layout == l)].trial_id
            assert set(ids) == set(d[group + "_trial_ids"])
    protocols = s.read(folder / "protocol.json")
    actual = pd.read_csv(folder / "episodes.csv")
    prev = pd.read_csv(s.PRIOR / "ranking/episodes.csv")
    assert len(actual) == 16800 and set(actual.ego_seed) == {1, 2, 3, 4, 5}
    assert set(actual.groupby(["layout", "pool", "method"]).size()) == {200}
    assert actual.reward.ge(0).all() and actual.reward.mod(20).eq(0).all()
    import player_split_rank
    import step4_rank as rank

    player_split_rank.init(True)
    assert rank.settings() == s.read(s.OUT / "frozen.json")["settings"]
    for l, g in protocols["new"]:
        row = actual.loc[(actual.layout == l) & (actual.pool == g)].iloc[0]
        job = tuple(row[key] for key in rank.FIELDS[:6])
        replay = rank.run(job)
        assert tuple(replay[:-1]) == tuple(row[k] for k in rank.FIELDS[:-1])
    # Recompute tau-b separately via SciPy, including ties.
    results = pd.read_csv(folder / "aggregation_sensitivity.csv").set_index("pool")
    grid = analysis.score_grid(actual)
    means = grid.mean(axis=(2, 3))
    means = np.round(
        np.concatenate([means, means[..., 1:3].mean(axis=-1, keepdims=True)], axis=2),
        12,
    )
    for n, pool in enumerate(analysis.POOLS + ["S2"]):
        if pool == "S5":
            continue
        value = np.mean([kendalltau(t[:, n], t[:, 3]).statistic for t in means])
        assert np.isclose(value, results.loc[pool, "mean_layout_tau"])
    # Cross the two fixed S2 configurations and S5 fits for attribution. Only the
    # recalibrated x refit cell is the participant-disjoint primary comparison.
    draws = {
        "prior": analysis.score_draws(analysis.score_grid(prev)),
        "split": analysis.score_draws(grid),
    }
    rows = []
    for a, t in draws.items():
        for b, h in draws.items():
            row = dict(s2=a, s5=b)

            def corr(idx):
                tau, rho = analysis.correlations(t[:, :3, :, idx], h[:, :3, :, 3])
                return tau.mean(axis=1), rho.mean(axis=1)

            tr, rr = corr(0)
            ts, rs = corr(4)
            for key, x in [
                ("tau_R", tr),
                ("tau_S2", ts),
                ("delta", ts - tr),
                ("rho_R", rr),
                ("rho_S2", rs),
            ]:
                analysis.interval(row, key, x)
            rows.append(row)
    atomic_csv(pd.DataFrame(rows), folder / "comparison.csv")
    print(
        pd.DataFrame(rows)[
            ["s2", "s5", "tau_R", "tau_S2", "delta", "delta_low", "delta_high"]
        ].round(4)
    )
    print(
        s.record(
            s.OUT / "audit.json",
            dict(
                player_overlap=0,
                verified_trials=len(split),
                replayed=len(protocols["new"]),
                ranking=s.digest(folder / "episodes.csv"),
                independent_tau_check=True,
                split=s.digest(s.OUT / "split.csv"),
                rows=len(actual),
            ),
        )
    )


if __name__ == "__main__":
    audit()
