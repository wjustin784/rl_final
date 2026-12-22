"""Dyad-block human reliability and coverage comparisons on common 400-step windows."""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..human import DEFAULT_SOURCE, read_trials
from .observations import human_frames, profile


def rates(d):
    d = d.copy()
    for stage in ("prep", "serve", "plate"):
        d[f"{stage}_mean_excess"] = d[f"{stage}_excess"] / d[f"{stage}_completed"].replace(0, np.nan)
        d[f"{stage}_stay_rate"] = d[f"{stage}_stays_available"] / d[f"{stage}_available"].replace(0, np.nan)
        d[f"{stage}_completion"] = d[f"{stage}_completed"] / d[f"{stage}_attempts"].replace(0, np.nan)
    for k, den in (("suspected", "steps"), ("invalid", "interacts"), ("activity", "steps"),
                   ("movement", "steps"), ("collisions", "steps"), ("error_repeated", "error_groups")):
        d[k + "_rate"] = d[k] / d[den].replace(0, np.nan)
    return d


def ctx_stages(stages):
    result = stages[(stages.end == "completed") & ~stages.left_censored & stages.optimal.notna()].copy()
    result["net_excess"] = (result.excess_steps - result.unavailable_stay - result.collisions).clip(lower=0)
    # Completion has known source, route cost and target. Use coarse route
    # strata so a handful of rare long routes cannot define the whole baseline.
    result["route_band"] = pd.cut(result.optimal, [0, 4, 8, float("inf")], labels=False)
    keys = ["layout", "seat", "stage", "source", "route_band"]
    result["adjusted_excess"] = result.net_excess - result.groupby(keys).net_excess.transform("median")
    return result


def bootstrap_cross_map(d, value, seed=578):
    series = d.pivot_table(index=["dyad", "layout"], columns="identity", values=value)
    series = series.dropna(subset=["first", "second"])
    series["signed"] = series["first"] - series["second"]
    pairs = []
    for dyad, group in series.groupby(level="dyad"):
        v = group.signed.to_numpy()
        for a, b in combinations(v, 2):
            if a != 0 and b != 0:
                pairs.append((dyad, float(np.sign(a) == np.sign(b))))
    if not pairs:
        return dict(dyads=0, cross_map_comparisons=0, agreement=np.nan, lo=np.nan, hi=np.nan)
    # Each fixed dyad contributes equally. Resample whole dyads, preserving
    # every map and player within the dyad.
    pooled = pd.DataFrame(pairs, columns=["dyad", "matches"]).groupby("dyad").matches.mean().to_numpy()
    rng = np.random.default_rng(seed)
    b = pooled[rng.integers(len(pooled), size=(3000, len(pooled)))].mean(axis=1)
    return dict(dyads=len(pooled), cross_map_comparisons=len(pairs), agreement=pooled.mean(),
                lo=np.quantile(b, .025), hi=np.quantile(b, .975))


def identity(d):
    ids = d.dyad.str.split("-").str[0].astype(int)
    return d.assign(identity=np.where(d.player == ids, "first", "second"))


def human_summary(path, directory):
    d = rates(pd.read_csv(path / "profiles.csv"))
    raw = pd.read_csv(path / "stages.csv")
    contextual = ctx_stages(raw)
    contextual.to_csv(directory / "human_context_adjusted_stages.csv", index=False)
    tab = contextual.groupby(["layout", "dyad", "player", "stage"]).agg(
        completed=("steps", "size"), excess=("excess_steps", "mean"), adjusted_excess=("adjusted_excess", "mean"),
        route_cost=("optimal", "mean"),
    ).reset_index()
    tab.to_csv(directory / "human_context_player.csv", index=False)
    records = []
    for stage, b in tab.groupby("stage"):
        b = identity(b[b.completed >= 3])
        records.append(dict(metric=stage + "_adjusted_excess", **bootstrap_cross_map(b, "adjusted_excess")))
    for feature in ("suspected_rate", "prep_stay_rate", "serve_stay_rate", "plate_stay_rate"):
        b = d.copy()
        if feature.endswith("_stay_rate"):
            stage = feature.split("_")[0]
            b = b[b[f"{stage}_available"] >= 20]
            b[feature] -= b.groupby(["layout", "seat"])[feature].transform("median")
        else:
            b[feature] -= b.groupby(["layout", "seat"])[feature].transform("median")
        b = identity(b)
        records.append(dict(metric=feature, **bootstrap_cross_map(b, feature)))
    pd.DataFrame(records).to_csv(directory / "dyad_stability.csv", index=False)

    enough = d[(d.prep_available >= 20) & (d.serve_available >= 20)].copy()
    for col in ("prep_stay_rate", "serve_stay_rate"):
        enough[col] -= enough.groupby(["layout", "seat"])[col].transform("median")
    enough["gap"] = enough.prep_stay_rate - enough.serve_stay_rate
    player = enough.groupby(["dyad", "player"])[["prep_stay_rate", "serve_stay_rate", "gap"]].mean().reset_index()
    dyads = [rows[["prep_stay_rate", "serve_stay_rate"]] for _, rows in player.groupby("dyad")]
    if dyads:
        rng = np.random.default_rng(123451)
        draws = []
        for indices in rng.integers(len(dyads), size=(2000, len(dyads))):
            z = pd.concat([dyads[i] for i in indices], ignore_index=True)
            draws.append(z.prep_stay_rate.corr(z.serve_stay_rate, method="spearman"))
        result = dict(players=len(player), dyads=len(dyads), spearman=player.prep_stay_rate.corr(
            player.serve_stay_rate, method="spearman"), lo=np.nanquantile(draws, .025), hi=np.nanquantile(draws, .975))
        pd.DataFrame([result]).to_csv(directory / "a2_cross_stage.csv", index=False)
    raw.groupby(["layout", "stage", "left_censored", "end"]).size().rename("n").to_csv(
        directory / "human_stage_outcomes.csv")


def human_windows():
    d = read_trials(DEFAULT_SOURCE)
    human = d[(d.layout_name == "coordination_ring") & d.player_0_is_human & d.player_1_is_human]
    records = []
    for trial, rows in human.groupby("trial_id"):
        grid, frames = human_frames(rows)
        for k in range(len(frames) // 400):
            fs = frames[k*400:(k+1)*400]
            if fs[-1].step - fs[0].step != 399:
                continue
            for seat in (0, 1):
                player = rows[f"player_{seat}_id"].iloc[0]
                stats, _, _ = profile(fs, grid, 20, seat)
                records.append(dict(group="Human", identity=str(player), seat=seat, seed=trial, ego="human",
                                    partner=str(player), window=k, **stats))
    return pd.DataFrame(records)


def coverage_summary(run, directory):
    e = pd.read_csv(run / "episodes.csv")
    metadata = e[["group", "partner", "family", "ego", "seat", "seed"]].assign(identity=e.partner)
    meta = metadata.copy()
    meta["seat"] = 1 - meta["seat"]
    agent = pd.concat([meta, e.filter(regex="^partner_").rename(columns=lambda x: x[8:])], axis=1)
    h = human_windows()
    cols = [c for c in agent if c not in ("window", "family")]
    joined = rates(pd.concat([h.reindex(columns=cols), agent.reindex(columns=cols)], ignore_index=True).fillna(0))
    joined.to_csv(directory / "comparable_windows.csv", index=False)
    metrics = ["prep_mean_excess", "serve_mean_excess", "plate_mean_excess", "prep_stay_rate", "serve_stay_rate",
               "plate_stay_rate", "prep_completion", "serve_completion", "suspected_rate", "invalid_rate",
               "error_repeated_rate", "movement_rate", "collisions_rate"]
    count_cols = [c for c in joined if c not in metadata and c not in metrics and c != "activity_rate"]
    by_anchor = joined.groupby(["group", "identity", "ego"], dropna=False)[count_cols].sum().reset_index()
    by_anchor = rates(by_anchor)
    by_anchor["prep_specific_stay_gap"] = by_anchor.prep_stay_rate - by_anchor.serve_stay_rate
    metrics += ["prep_specific_stay_gap"]
    by_anchor.to_csv(directory / "coverage_partner_anchor.csv", index=False)
    pool = rates(joined.groupby(["group", "identity"])[count_cols].sum().reset_index())
    pool["prep_specific_stay_gap"] = pool.prep_stay_rate - pool.serve_stay_rate
    # A capability comparison needs opportunities in both stages. Keep a
    # separate eligibility flag and show the specialist actors as such.
    pool["dual_task_exposed"] = (pool.prep_completed >= 6) & (pool.serve_completed >= 6)
    pool.to_csv(directory / "coverage_by_policy.csv", index=False)

    summary = []
    for group, x in pool.groupby("group"):
        for metric in metrics:
            y = x[metric].dropna()
            summary.append(dict(group=group, metric=metric, n=len(y), q10=y.quantile(.1), q25=y.quantile(.25),
                                median=y.median(), q75=y.quantile(.75), q90=y.quantile(.9), minimum=y.min(), maximum=y.max()))
    pd.DataFrame(summary).to_csv(directory / "coverage_quantiles.csv", index=False)
    plot_coverage(pool, directory)


def plot_coverage(pool, directory):
    groups = ["Human", "R", "Prior S3", "New baseline", "New S3"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    features = {"prep_mean_excess": "Prep excess over route (steps)", "serve_mean_excess": "Service excess over route (steps)",
                "suspected_rate": "Suspected interactions / step"}
    for ax, (m, text) in zip(axes, features.items()):
        for i, key in enumerate(groups):
            sample = pool[pool.group == key][m].dropna()
            ax.scatter(np.linspace(i-.18, i+.18, len(sample)), sample, s=15, alpha=.7)
        ax.set_xticks(range(len(groups)), groups, rotation=22)
        ax.set_title(text)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(directory / "coverage.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("human", type=Path)
    p.add_argument("--coverage", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    human_summary(a.human, a.out)
    if a.coverage:
        coverage_summary(a.coverage, a.out)


if __name__ == "__main__":
    main()
