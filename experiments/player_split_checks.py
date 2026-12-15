"""Reevaluate the prespecified S2 probes and replication with disjoint references."""

import fcntl
from itertools import product

import pandas as pd

import player_split as s
import s2_combined as combined
import s2_iff as probe
import s2_replicate as rep
import s2_validate as val
from s2_refine import digest, record


def reusable(part, settings, group, where):
    src = s.PRIOR / part
    previous = s.read(src / "protocol.json")[
        "settings" if part == "replication" else "frozen_settings"
    ]
    receipt = s.read(src / "result.json")
    original = src / "episodes.csv"
    expected = (
        receipt["sha256"]["episodes.csv"]
        if part == "replication"
        else receipt["episodes_sha256"]
    )
    assert digest(original) == expected
    matches = {
        (l, g)
        for l, g in product(s.LAYOUTS, s.collect.GROUPS)
        if settings[l][g] == previous[l][g]
    }
    data = pd.read_csv(original, keep_default_na=False, dtype=str)
    keep = data.loc[[(l, g) in matches for l, g in zip(data.layout, data[group])]]
    record(
        where / "reuse.json",
        dict(
            source=digest(original),
            cached=len(keep),
            rerun=len(data) - len(keep),
            model=digest(s.OUT / "frozen.json"),
        ),
    )
    if not (where / "episodes.csv").exists():
        val.atomic_csv(keep, where / "episodes.csv")


def probes(settings):
    d = s.OUT / "iff"
    d.mkdir(exist_ok=True)
    reusable("iff", settings, "partner", d)
    # Only the realism subset supplies the human team-score threshold.
    source = d / "reference"
    source.mkdir(exist_ok=True)
    for name in ["frozen.json", "human_metrics.csv"]:
        path = source / name
        if not path.exists():
            path.symlink_to(
                "../../" + ("validation/" if name == "human_metrics.csv" else "") + name
            )
    # s2_iff expects a separate primary override. The frozen file already contains it.
    record(
        source / "primary.json",
        dict(
            layout="random1",
            group="Stochastic",
            params=settings["random1"]["Stochastic"],
        ),
    )
    labels = probe.check_probe_labels()
    frame, protocol = probe.run(source, d, s.WORKERS)
    rates, effects = probe.summarize(frame, protocol)
    val.atomic_csv(rates, d / "error_rates.csv")
    val.atomic_csv(effects, d / "paired_effects.csv")
    print(
        record(
            d / "result.json",
            dict(
                thresholds=protocol["human_high_score_soups"],
                labels=labels,
                n=len(frame),
                supports_iff=bool(rates.rate.eq(0).all()),
                episodes=digest(d / "episodes.csv"),
            ),
        ),
        flush=True,
    )


def replication(settings):
    d = s.OUT / "replication"
    d.mkdir(exist_ok=True)
    reusable("replication", settings, "group", d)
    plan = list(rep.make_plan(settings))
    raw = d / "episodes.csv"
    s.collect.collect_plan("replication", raw, plan, s.WORKERS)
    assert s.collect.read_done(raw) == {j["job_id"] for j in plan}
    data = pd.read_csv(raw, keep_default_na=False)
    assert set(data.ego_seed) == {3, 4} and len(data) == 2304
    assert set(data.episode_seed).isdisjoint(
        pd.read_csv(s.OUT / "validation/partners.csv").episode_seed
    )
    ref = s.OUT / "validation"
    tab = val.tier_table(ref, data)
    val.atomic_csv(tab, d / "tiers.csv")
    combined.SOURCE = ref
    combined.OUT = d
    combined.analyze(data, "replication")
    core = tab.query("tier==1").pivot(
        index=["layout", "metric"], columns="group", values="ratio"
    )
    core["Combined"] = (
        pd.read_csv(d / "combined_replication.csv")
        .set_index(["layout", "metric"])
        .ratio
    )
    assert len(core) == 9 and not core.isna().any().any()
    val.atomic_csv(core.reset_index(), d / "core.csv")
    print(
        record(
            d / "result.json",
            dict(core=(core <= 1).sum().to_dict(), episodes=digest(raw), n=len(data)),
        ),
        flush=True,
    )


if __name__ == "__main__":
    with (s.OUT / ".checks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = s.read(s.OUT / "frozen.json")["settings"]
        probes(settings)
        replication(settings)
