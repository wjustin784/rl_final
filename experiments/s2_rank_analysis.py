"""Paired rank alignment and retention for the seven frozen ego methods and S5."""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from s2_refine import digest, record
from s2_validate import atomic_csv

LAYOUTS = ["random1", "random3", "unident_s"]
METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "traj", "cole"]
POOLS = ["R", "Stochastic", "Reactive", "S5"]
BOOT = 5000
BOOT_SEED = 20261214


def score_grid(episodes):
    dims = ["layout", "method", "ego_seed", "rep", "ego_pos", "pool"]
    space = pd.MultiIndex.from_product([LAYOUTS, METHODS, range(1,6), range(20), (0,1), POOLS], names=dims)
    raw = episodes.set_index(dims)
    if not raw.index.is_unique or len(raw) != len(space) or not raw.index.difference(space).empty:
        raise ValueError(f"Expected {len(space)} distinct prespecified ranking episodes.")
    if raw.episode_seed.groupby(level=dims[:-1]).nunique().max() != 1:
        raise ValueError("Within-trial pool pairing disagrees on episode seed.")
    r = episodes.loc[episodes.pool == "R"]
    if (r.groupby(["layout","rep"]).member.nunique().max() != 1
            or not r.groupby("layout").member.nunique().eq(20).all()):
        raise ValueError("R member schedule is inconsistent across checkpoints.")
    values = raw.reward.reindex(space).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("A paired score is missing or nonfinite.")
    return values.reshape(3,7,5,20,2,4).mean(axis=4)


def score_draws(values):
    # Average both seats before sampling. Matched checkpoint draws apply to all layouts and
    # pools of the same method. Reference-member/rep draws are shared by all methods in a layout.
    actual = values.mean(axis=(2,3))
    rng = np.random.default_rng(BOOT_SEED)
    model = rng.multinomial(5, [1/5]*5, size=(BOOT,7)) / 5
    partners = rng.multinomial(20, [1/20]*20, size=(BOOT,3)) / 20
    samples = np.einsum("blp,bms,lmspt->blmt", partners, model, values, optimize=True)
    draws = np.concatenate((actual[None], samples), axis=0)
    draws = np.concatenate((draws, draws.mean(axis=1,keepdims=True)),axis=1)
    # An equal mixture of the two S2 arms is ranked from mean cooperation scores.
    mixed = (draws[...,1] + draws[...,2]) / 2
    return np.round(np.concatenate((draws, mixed[...,None]),axis=-1), decimals=12)


def correlations(score, other):
    left, right = np.triu_indices(len(METHODS), 1)
    a = np.sign(score[..., left] - score[..., right])
    b = np.sign(other[..., left] - other[..., right])
    ax = rankdata(score, axis=-1)
    bx = rankdata(other, axis=-1)
    ax -= ax.mean(axis=-1,keepdims=True)
    bx -= bx.mean(axis=-1,keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = (a*b).sum(axis=-1) / np.sqrt((a*a).sum(axis=-1)*(b*b).sum(axis=-1))
        rho = (ax*bx).sum(axis=-1) / np.sqrt((ax*ax).sum(axis=-1)*(bx*bx).sum(axis=-1))
    return tau, rho


def interval(row, name, estimates):
    observed, samples = estimates[0], estimates[1:]
    samples = samples[np.isfinite(samples)]
    low, high = np.quantile(samples, [0.025,0.975]) if len(samples) else (np.nan,np.nan)
    row.update({name: observed, name+"_low": low, name+"_high": high})


def analyze(episodes):
    draws = score_draws(score_grid(episodes))
    align = []
    by_method = []
    labels = POOLS + ["S2"]
    for idx, layout in enumerate(LAYOUTS + ["all_equal"]):
        data = draws[:,idx]
        baseline, human = data[...,0], data[...,3]
        base_tau, base_rho = correlations(baseline,human)
        base_rank = rankdata(-baseline,axis=1)
        for j, label in enumerate(labels):
            x = data[...,j]
            ranks = rankdata(-x,axis=1)
            tau, rho = correlations(x,human)
            tau_r, _ = correlations(x,baseline)
            row = dict(layout=layout,pool=label)
            for key, estimates in [("tau_s5",tau), ("rho_s5",rho), ("tau_R",tau_r),
                                   ("delta_tau_s5_vs_R",tau-base_tau), ("delta_rho_s5_vs_R",rho-base_rho)]:
                interval(row,key,estimates)
            align.append(row)
            for m, method in enumerate(METHODS):
                row = dict(layout=layout,pool=label,method=method,rank=ranks[0,m],
                           rank_change_vs_R=ranks[0,m]-base_rank[0,m])
                with np.errstate(divide="ignore",invalid="ignore"):
                    retention_pct = 100*x[:,m] / baseline[:,m]
                for key, estimates in [("score",x[:,m]),("drop_vs_R",baseline[:,m]-x[:,m]),
                                       ("retention_pct",retention_pct)]:
                    interval(row,key,estimates)
                by_method.append(row)
    return pd.DataFrame(align), pd.DataFrame(by_method)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register","analyze"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    protocol = dict(bootstrap_reps=BOOT, random_seed=BOOT_SEED, methods=METHODS, pools=POOLS,
                    per_method="resample 5 checkpoints across all paired pools and layouts",
                    per_layout="resample 20 member/episode reps shared by all methods and pools",
                    positions="average paired positions", layouts="fixed, equal weight",
                    components="50% Stochastic + 50% Reactive", ties="midrank and tau-b",
                    ci="paired percentile interval 2.5%-97.5%", script_sha256=digest(Path(__file__)))
    record(args.directory / "analysis_protocol.json", protocol)
    if args.mode == "register":
        return
    src = args.directory / "episodes.csv"
    align, methods = analyze(pd.read_csv(src, keep_default_na=False))
    atomic_csv(align,args.directory / "alignment.csv")
    atomic_csv(methods,args.directory / "method_scores.csv")
    result = record(args.directory / "analysis_result.json",
                    dict(episodes_sha256=digest(src), n=16800, bootstrap_reps=BOOT))
    print(result)
    print(align[align.layout.eq("all_equal")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
