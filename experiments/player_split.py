"""Retrospective participant-disjoint rerun. Run from experiments with run_player_split.sh."""

import csv
import json
import os
from itertools import combinations, product
from pathlib import Path

import s2_collect as collect
from s2_refine import GRID, digest, record

ROOT = Path(__file__).resolve().parent
OLD = ROOT / "results/s2_20261214"
PRIOR = ROOT / "results/step4_20261214"
OUT = ROOT / "results/analysis/player_split_20261215"
SEED = 20261215
WORKERS = int(os.environ.get("SPLIT_WORKERS", "22"))
LAYOUTS = collect.LAYOUTS


def read(path):
    return json.loads(path.read_text())


def split():
    import numpy as np
    import pandas as pd

    from human_roles import HH, LAYOUT_MAP
    from s2_validate import atomic_csv

    fields = [
        "layout_name",
        "trial_id",
        "player_0_id",
        "player_1_id",
        "player_0_is_human",
        "player_1_is_human",
    ]
    df = pd.read_csv(HH, usecols=fields)
    df = (
        df[
            df.layout_name.isin(LAYOUT_MAP)
            & df.player_0_is_human
            & df.player_1_is_human
        ]
        .drop_duplicates()
        .copy()
    )
    df["layout"] = df.layout_name.map(LAYOUT_MAP)
    df["pair"] = [tuple(sorted(item)) for item in zip(df.player_0_id, df.player_1_id)]
    assert df.trial_id.is_unique and not df.duplicated(["layout", "pair"]).any()
    pairs = set(df.pair)
    assert len(pairs) == 19 and len({p for pair in pairs for p in pair}) == 38
    common = set.intersection(*(set(df[df.layout == l].pair) for l in LAYOUTS))
    test = {tuple(t) for t in read(PRIOR / "s5/validation.json")["heldout_pairs"]}
    assert len(test) == 4 and test <= common
    candidates = sorted(common - test)
    shuffle = [
        candidates[i] for i in np.random.default_rng(SEED).permutation(len(candidates))
    ]
    blocks = {
        "calibration": set(shuffle[:4]),
        "validation": set(shuffle[4:9]),
        "s5_train": set(shuffle[9:]) | (pairs - common),
        "s5_test": test,
    }
    for a, b in combinations(blocks.values(), 2):
        assert {p for pair in a for p in pair}.isdisjoint(
            {p for pair in b for p in pair}
        )
    df["role"] = df.pair.map({pair: k for k, v in blocks.items() for pair in v})
    assert df.role.notna().all() and len(df) == 55
    info = df[["layout", "trial_id", "player_0_id", "player_1_id", "role"]].sort_values(
        "trial_id"
    )
    atomic_csv(info, OUT / "split.csv")
    counts = pd.crosstab(df.role, df.layout)
    print(counts, flush=True)
    assert counts.min().min() >= 4
    record(
        OUT / "protocol.json",
        dict(
            seed=SEED,
            source=digest(HH),
            split=digest(OUT / "split.csv"),
            pairs={k: len(v) for k, v in blocks.items()},
            player_overlap=0,
            design="Keep prior BC test pairs. Shuffle complete remaining pairs, assign 4 to SR, 5 to realism, remaining pairs including incomplete ones to BC fit.",
            scope="Retrospective sensitivity analysis. Prior exploration included all 55 trials.",
            selection="Minimum calibration SR ratio over the archived main and expanded grids. Use ego seeds 1 and 2 only. Ignore symmetric ablation.",
            validation="Ego seeds 3 and 4. Recompute split-half p95 on validation trials only. Equal mixture of stochastic and reactive.",
            ranking="Masked BC. All seven methods, 5 seeds, both seats, 20 replicates. Reuse identical AI-only cells. Exploratory if core <9/9. Paired bootstrap, 5000 draws.",
            bc="Original architecture, 15 epochs, seed 2019. No tuning on BC test.",
            archived={
                n: digest(OLD / n)
                for n in (
                    "calibrate.csv",
                    "calibrate_recovery.csv",
                    "human_metrics.csv",
                )
            },
            inputs={
                n: digest(ROOT / n)
                for n in (
                    "harness.py",
                    "s2_collect.py",
                    "s2_validate.py",
                    "s5_bc.py",
                    "step4_rank.py",
                    "s2_rank_analysis.py",
                )
            },
        ),
    )
    return info


def reference(info, role, segments=None):
    import numpy as np
    import pandas as pd

    import s2_validate as val
    from human_roles import HH

    prior = read(OLD / "reference.json")["sha256"]
    assert (
        digest(HH) == prior[HH.name]
        and digest(OLD / "human_metrics.csv") == prior["human_metrics.csv"]
    )
    ids = info.loc[info.role == role, "trial_id"]
    directory = OUT / role
    directory.mkdir(exist_ok=True)
    metrics = ["SR"] if role == "calibration" else val.METRICS
    # The archived table contains individual raw summaries with no fitted transforms.
    h = pd.read_csv(
        OLD / "human_metrics.csv", usecols=["layout", "unit", "player", "seg", *metrics]
    )
    h = h.loc[h.unit.isin("h" + ids.astype(str))]
    assert h.unit.nunique() == len(ids) and set(zip(h.layout, h.unit)) == set(
        zip(info.loc[info.role == role, "layout"], "h" + ids.astype(str))
    )
    if segments is not None:
        subset = segments[segments.role.eq(role) & segments.keep]
        idx = pd.MultiIndex.from_arrays(["h"+subset.trial_id.astype(str), subset.seg])
        h = h[pd.MultiIndex.from_frame(h[["unit","seg"]]).isin(idx)]
        assert len(h) == len(idx)*2 and idx.is_unique
    val.atomic_csv(h, directory / "human_metrics.csv")
    rows = []
    for l, m in product(LAYOUTS, metrics):
        g = h.loc[h.layout == l].dropna(subset=[m])
        assert g.unit.nunique() >= 2
        ds = [
            val.wasserstein_distance(a, b)
            for a, b in val.human_halves(h, m, l, 500, "ceiling")
        ]
        rows.append(
            dict(
                layout=l,
                metric=m,
                n_trials=g.unit.nunique(),
                n_human=len(g),
                ceiling_p95=np.percentile(ds, 95),
            )
        )
    val.atomic_csv(pd.DataFrame(rows), directory / "noise_ceiling.csv")
    return directory


def calibrate(info):
    directory = reference(info, "calibration")
    scores = []
    for filename in ["calibrate.csv", "calibrate_recovery.csv"]:
        path = OLD / filename
        with path.open() as f:
            assert {int(r["ego_seed"]) for r in csv.DictReader(f)} == {1, 2}
        scores += collect.calibration_scores(
            path, directory / "human_metrics.csv", directory / "noise_ceiling.csv"
        )
    settings = {}
    for l, g in product(LAYOUTS, collect.GROUPS):
        grid = collect.options(l, g)
        if (l, g) == ("random1", "Stochastic"):
            grid = grid + GRID
        values = [s for s in scores if s["layout"] == l and s["group"] == g]
        assert sorted(collect.encode(s["settings"]) for s in values) == sorted(
            map(collect.encode, grid)
        )
        best = min(values, key=lambda s: (s["ratio"], grid.index(s["settings"])))
        settings.setdefault(l, {})[g] = best["settings"]
    print("Frozen", settings, flush=True)
    return record(
        OUT / "frozen.json",
        dict(settings=settings, scores=scores, split=digest(OUT / "split.csv")),
    )


def validate(info, frozen):
    import pandas as pd

    import s2_combined as combined
    import s2_validate as val

    directory = reference(info, "validation")
    plan = list(collect.jobs("validate", frozen))
    # Original R has the exact same paired episode seeds and no human-dependent parameters.
    baseline = (
        pd.read_csv(OLD / "validate.csv", keep_default_na=False)
        .query("group=='R'")
        .copy()
    )
    assert len(baseline) == 1440 and set(baseline.job_id) == {
        j["job_id"] for j in plan if j["group"] == "R"
    }
    arms = [j for j in plan if j["group"] != "R"]
    path = directory / "partners.csv"
    collect.collect_plan("validation", path, arms, WORKERS)
    assert collect.read_done(path) == {j["job_id"] for j in arms}
    episodes = pd.concat(
        [baseline, pd.read_csv(path, keep_default_na=False)], ignore_index=True
    )
    assert len(episodes) == 2016 and set(episodes.ego_seed) == {3, 4}
    assert (
        episodes.groupby(["layout", "ego", "ego_seed", "ego_pos", "rep"])
        .episode_seed.nunique()
        .max()
        == 1
    )
    tab = val.tier_table(directory, episodes)
    val.atomic_csv(tab, directory / "tiers.csv")
    combined.SOURCE = combined.OUT = directory
    combined.analyze(episodes, "validation")
    summary = tab[tab.tier == 1].pivot(
        index=["layout", "metric"], columns="group", values="ratio"
    )
    mix = pd.read_csv(directory / "combined_validation.csv").set_index(
        ["layout", "metric"]
    )
    summary["Combined"] = mix.ratio
    assert len(summary) == 9 and not summary.isna().any().any()
    val.atomic_csv(summary.reset_index(), directory / "core.csv")
    print(summary.round(3), flush=True)
    record(
        directory / "result.json",
        dict(
            core=(summary <= 1).sum().to_dict(),
            frozen=digest(OUT / "frozen.json"),
            reference=digest(directory / "human_metrics.csv"),
            partners=digest(path),
            baseline=digest(OLD / "validate.csv"),
        ),
    )
