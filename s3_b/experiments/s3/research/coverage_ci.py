"""Resample human dyads and official bias families without treating windows as independent."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rates(df, fields, draws, rng):
    a = df[fields].to_numpy()
    samples = rng.integers(len(df), size=(draws, len(df)))
    den = df["windows"].to_numpy()
    distribution = a[samples].sum(axis=1) / den[samples].sum(axis=1)[:, None]
    return (df[fields].sum() / den.sum()).to_numpy(), distribution


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gap_dir", type=Path)
    p.add_argument("human_profiles", type=Path)
    p.add_argument("r_coverage", type=Path)
    p.add_argument("--seed", type=int, default=68739)
    p.add_argument("--draws", type=int, default=6000)
    args = p.parse_args()
    directory = args.gap_dir
    d = pd.read_csv(directory / "exposures.csv")
    b = pd.read_csv(directory / "reachable_error_groups.csv")
    join = ["group", "identity", "ego", "seed", "seat", "window"]
    prolonged = b[b.next_effective_gap.ge(4) | (b.next_effective_gap.isna() & ~b.time_censored)]
    prolonged = prolonged.groupby(join).size().rename("prolonged").reset_index()
    d = d.merge(prolonged, on=join, how="left").fillna({"prolonged": 0})
    trials = pd.read_csv(args.human_profiles)[["trial", "dyad"]].drop_duplicates()
    fam = pd.read_csv(args.r_coverage)[["partner", "family"]].drop_duplicates()
    h = d[d.group == "Human"].merge(trials, left_on="seed", right_on="trial", validate="many_to_one")
    r = d[d.group == "R"].merge(fam, left_on="identity", right_on="partner", validate="many_to_one")
    metrics = ["openings", "prolonged"]
    cols = metrics + ["windows"]
    rows = []
    rng = np.random.default_rng(args.seed)
    h_unit = h.groupby("dyad")[cols].sum()
    h_est, h_draw = rates(h_unit, metrics, args.draws, rng)
    for anchor, sample in [("both", r), *list(r.groupby("ego"))]:
        r_unit = sample.groupby("family")[cols].sum()
        r_est, r_draw = rates(r_unit, metrics, args.draws, rng)
        for i, m in enumerate(metrics):
            diff = h_draw[:, i] - r_draw[:, i]
            rows.append(dict(metric=m, anchor=anchor, human_rate=h_est[i], r_rate=r_est[i],
                             difference=h_est[i]-r_est[i], lo=np.quantile(diff, .025), hi=np.quantile(diff, .975),
                             dyads=len(h_unit), r_families=len(r_unit), seed=args.seed, draws=args.draws))
    out = pd.DataFrame(rows)
    out.to_csv(directory / "human_vs_r_block_bootstrap.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
