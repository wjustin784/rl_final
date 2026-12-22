"""Prepare matched timing controls, audit traces, and estimate seed-paired effects."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..human import sha256_file


def traces(directory, episodes):
    for path, rows in episodes.groupby("trace"):
        with gzip.open(directory / path, "rt") as handle:
            for row in rows.sort_values("seed").itertuples(index=False):
                chunks = [json.loads(next(handle)) for _ in range(row.ego_steps)]
                if any(r["seed"] != row.seed or r["step"] != t for t, r in enumerate(chunks)):
                    raise ValueError(f"Trace and seed sequence mismatch: {path}")
                yield row, chunks
            if next(handle, None) is not None:
                raise ValueError(f"Unexpected trailing trace rows: {path}")


def schedule(author, design_path, out):
    design = json.loads(design_path.read_text())
    episodes = pd.read_csv(author / "episodes.csv")
    donor_seeds = sorted(episodes.seed.unique())
    common = list(range(design["seed_start"], design["seed_start"] + design["seed_count"]))
    if set(common) & set(donor_seeds) or len(donor_seeds) != len(common):
        raise ValueError("Use one disjoint donor seed per validation seed")
    lookup = dict(zip(donor_seeds, common))
    yokes = {}
    for row, steps in traces(author, episodes):
        if row.ego != "contingent" or row.partner != design["primary"]["treatment"]:
            raise ValueError("The schedule uses only contingent donor runs under the primary treatment")
        bucket = yokes.setdefault(str(row.seat), {})
        idx = str(lookup[row.seed])
        if idx in bucket:
            raise ValueError("Duplicate donor")
        bucket[idx] = [t["step"] for t in steps if t["ego_cue"]]
    if any(len(yokes[str(seat)]) != len(common) for seat in design["seats"]):
        raise ValueError("Every seat and validation seed needs a donor")
    design["schedules"] = yokes
    design["schedule_provenance"] = {
        "design": str(design_path), "design_sha256": sha256_file(design_path), "source": str(author),
        "donor_config_sha256": sha256_file(author / "config.json"),
        "donor_seeds": [int(s) for s in donor_seeds],
    }
    with out.open("x") as f:
        json.dump(design, f, indent=2)
        f.write("\n")


def verify(directory):
    d = pd.read_csv(directory / "episodes.csv")
    n = 0
    for row, fs in traces(directory, d):
        checks = Counter()
        previous = None
        for t, f in enumerate(fs):
            a, b = f["intended_joint_action"], f["executed_joint_action"]
            if t and f["state"] != previous:
                raise ValueError(f"Discontinuous state: {row.trace}, seed {row.seed}, step {t}")
            if a[row.seat] != b[row.seat] or f["ego_seat"] != row.seat:
                raise ValueError("A manipulation changed the Ego's executed action")
            if f["state"]["timestep"] != t or f["next_state"]["timestep"] != t+1:
                raise ValueError("Simulator time does not match trace step")
            previous = f["next_state"]
            checks["reward"] += f["sparse_reward"]
            checks["actions_changed"] += a[1-row.seat] != b[1-row.seat]
            checks["cue_steps"] += bool(f["ego_cue"])
            for label, seat in (("partner", 1-row.seat), ("ego", row.seat)):
                checks[label + "_serve_events"] += f["events"][seat] == "delivery"
                checks[label + "_prep_events"] += f["events"][seat] == "PLACEMENT_IN_POT"
        for k, v in checks.items():
            if v != getattr(row, k):
                raise ValueError(f"Mismatch in {k}: {row.trace}, seed {row.seed}")
        n += len(fs)
    out = dict(episodes=len(d), verified_steps=n, trace_files=d.trace.nunique(),
               seeds=d.seed.nunique(), safe_fallbacks=int(d.safe_fallbacks.sum()))
    (directory / "verification.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


def seed_interval(series, samples):
    seed_values = series.groupby(level="seed").mean().to_numpy()
    if not np.all(np.isfinite(seed_values)) or len(seed_values) != samples.shape[1]:
        raise ValueError("The contrast requires all planned matched seeds and seats")
    bootstrap = seed_values[samples].mean(axis=1)
    return dict(estimate=seed_values.mean(), lo=np.quantile(bootstrap, .025), hi=np.quantile(bootstrap, .975))


def contrasts(e, settings):
    main = settings.get("primary", {})
    primary = main.get("candidate", "contingent"), main.get("control", "service_only")
    comparators = [k for k in e.ego.unique() if k != primary[0]]
    boot = main.get("bootstrap_draws", 3000)
    rng = np.random.default_rng(main.get("bootstrap_seed", 555643))
    seeds = len(settings["seeds"])
    samples = rng.integers(seeds, size=(boot, seeds))
    records = []
    metrics = ["reward", "prep_join", "ego_prep_events", "ego_serve_events", "collision_rate",
               "partner_prep_events", "help_acquisitions"]
    reference = main.get("reference", "base")
    for partner in e.partner.unique():
        if partner == reference:
            continue
        for control in comparators:
            for m in metrics:
                cells = e[e.ego.isin([primary[0], control]) & e.partner.isin([reference, partner])].pivot(
                    columns=["ego", "partner"], index=["seed", "seat"], values=m
                )
                assert len(cells) == seeds * len(settings["seats"]) and not cells.isna().any().any()
                plus0, plus1 = cells[primary[0], reference], cells[primary[0], partner]
                minus0, minus1 = cells[control, reference], cells[control, partner]
                vals = {
                    "interaction": (plus1 - plus0) - (minus1 - minus0),
                    "baseline_diff": plus0 - minus0,
                    "impaired_diff": plus1 - minus1,
                    "candidate_change": plus1 - plus0,
                    "control_change": minus1 - minus0,
                }
                for name, x in vals.items():
                    records.append(dict(ego=primary[0], control=control, partner=partner, metric=m, contrast=name,
                                        **seed_interval(x, samples), seeds=seeds))
    return pd.DataFrame(records)


def evaluate_gates(results, main):
    r = results[results.partner.eq(main["treatment"]) & results.control.eq(main["control"])]
    lookup = r.set_index(["metric", "contrast"])
    a = lookup.loc["reward", "interaction"]
    b = lookup.loc["prep_join", "interaction"]
    base = lookup.loc["reward", "baseline_diff"]
    active = lookup.loc["ego_serve_events", "impaired_diff"]
    collision = lookup.loc["collision_rate", "impaired_diff"]
    return {
        "team_reward": bool(a.estimate >= main["min_reward_interaction"] and a.lo > 0),
        "actual_task_coverage": bool(b.estimate >= main["min_prep_join_interaction"] and b.lo > 0),
        "matched_baseline_reward": bool(base.lo >= -main["baseline_reward_equivalence"] and
                                       base.hi <= main["baseline_reward_equivalence"]),
        "original_service_noninferior": bool(active.lo > -main["max_original_delivery_loss"]),
        "similar_collision_exposure": bool(collision.lo >= -main["max_collision_rate_difference"] and
                                           collision.hi <= main["max_collision_rate_difference"]),
    }


def study(directory):
    d = pd.read_csv(directory / "episodes.csv")
    config = json.loads((directory / "config.json").read_text())
    d["collision_rate"] = (d.ego_collisions + d.partner_collisions) / (d.ego_steps + d.partner_steps)
    d["partner_error_rate"] = d.partner_suspected / d.partner_steps
    d["partner_prep_excess"] = d.partner_prep_excess / d.partner_prep_completed.replace(0, np.nan)
    d["partner_serve_excess"] = d.partner_serve_excess / d.partner_serve_completed.replace(0, np.nan)
    k = ["ego", "partner"]
    index_cols = ["ego", "seat", "seed"]
    reward0 = d[d.partner == "base"].set_index(index_cols).reward
    d["reward_drop"] = reward0.reindex(pd.MultiIndex.from_frame(d[index_cols])).to_numpy() - d.reward
    outcomes = ["reward", "reward_drop", "prep_join", "ego_serve_events", "ego_prep_events", "partner_serve_events",
                "partner_prep_events", "partner_prep_excess", "partner_serve_excess", "partner_error_rate",
                "collision_rate", "actions_changed", "cue_steps", "help_acquisitions"]
    tables = d.groupby(k)[outcomes].mean().join(d.groupby(k).size().rename("episodes"))
    tables.to_csv(directory / "summary.csv")
    effects = contrasts(d, config)
    effects.to_csv(directory / "effects.csv", index=False)
    if "primary" in config:
        result = evaluate_gates(effects, config["primary"])
        (directory / "prespecified_checks.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
    print(tables.round(2).to_string())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for i, m in enumerate(["reward", "prep_join", "ego_serve_events"]):
        tables[m].unstack("ego").plot.bar(ax=axes[i], rot=20, legend=i == 0)
        axes[i].set_xlabel("")
        axes[i].set_title({"reward": "Team reward", "prep_join": "Completed backup prep",
                           "ego_serve_events": "Ego original service"}[m])
        axes[i].grid(axis="y", alpha=.2)
    fig.savefig(directory / "outcomes.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="operation", required=True)
    s = cmd.add_parser("schedule")
    s.add_argument("donors", type=Path)
    s.add_argument("design", type=Path)
    s.add_argument("out", type=Path)
    for name in ("study", "verify"):
        sub = cmd.add_parser(name)
        sub.add_argument("run", type=Path)
    a = p.parse_args()
    if a.operation == "schedule":
        schedule(a.donors, a.design, a.out)
    elif a.operation == "study":
        study(a.run)
    else:
        verify(a.run)


if __name__ == "__main__":
    main()
