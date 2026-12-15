"""Fit S5 on disjoint players and re-evaluate with paired episode seeds."""

import csv
import fcntl
import multiprocessing as mp
from itertools import product

import player_split as s
import step4_rank as rank
from s2_collect import timestamp
from s2_refine import digest, record

BC = s.OUT / "s5"
DEST = s.OUT / "ranking"


def init(worker=False):
    import harness  # noqa: F401 - initialize the simulator and single-thread PyTorch
    import s5_bc as bc

    bc.OUT = BC
    bc.load.cache_clear()
    rank.specification.cache_clear()
    rank.settings.cache_clear()
    if worker:
        rank.settings().update(s.read(s.OUT / "frozen.json")["settings"])


def fit(info):
    init()
    import s5_bc as bc

    BC.mkdir(exist_ok=True)
    test = set(info[info.role == "s5_test"].trial_id)
    train = set(info[info.role == "s5_train"].trial_id)
    assert len(test) == 12 and len(train) == 16 and train.isdisjoint(test)
    manifest = BC / "validation.json"
    if not manifest.exists():
        data = bc.get_examples()
        metrics = {}
        for l in s.LAYOUTS:
            rows = [r for r in data[l] if r[1] in train | test]
            held = {r[0] for r in rows if r[1] in test}
            stats = bc.fit(l, rows, held)
            metrics[l] = stats
            print(
                timestamp(),
                l,
                "train",
                stats["train_trials"],
                "test",
                stats["test_trials"],
                "nll",
                stats["nll"],
                flush=True,
            )
        record(
            manifest,
            dict(
                layouts=metrics,
                epochs=bc.EPOCHS,
                seed=bc.SEED,
                split=digest(s.OUT / "split.csv"),
            ),
        )
    summary = s.read(manifest)
    assert summary["split"] == digest(s.OUT / "split.csv")
    for l, stats in summary["layouts"].items():
        assert stats["sha256"] == digest(BC / f"{l}.pt")
        for use in ["train", "test"]:
            chosen = info[(info.layout == l) & (info.role == "s5_" + use)]
            assert set(stats[use + "_trial_ids"]) == set(chosen.trial_id)
    # Two pilot episodes per layout including both seats before scaling.
    import harness
    from pools import ego_spec

    for l, pos in product(s.LAYOUTS, [0, 1]):
        (one,) = harness.run_pair(
            l,
            ego_spec(l, "sp", 1),
            bc.partner_spec(l),
            pos,
            1,
            seed=808 + pos,
            paired_seed=True,
            log=True,
        )
        assert len(one["acts_partner"]) == 400 and len(one["acts_ego"]) == 400
    print(timestamp(), "S5 pilots passed", flush=True)


def collect():
    import s2_rank_analysis as analysis

    DEST.mkdir(exist_ok=True)
    original = s.PRIOR / "ranking"
    source = original / "episodes.csv"
    assert digest(source) == s.read(original / "merged.json")["episodes_sha256"]
    for name, sha in s.read(original / "protocol.json")["inputs"].items():
        assert digest(s.ROOT / name) == sha, name
    new_settings = s.read(s.OUT / "frozen.json")["settings"]
    regenerate = [
        (l, g)
        for l in s.LAYOUTS
        for g in rank.POOLS
        if g == "S5" or (g != "R" and new_settings[l][g] != rank.settings()[l][g])
    ]
    record(
        DEST / "protocol.json",
        dict(
            new=[list(k) for k in regenerate],
            mask=True,
            cached="All cells with identical parameters and RNG schedule",
            s5=digest(BC / "validation.json"),
            original=digest(source),
            validation=digest(s.OUT / "validation/result.json"),
            split=digest(s.OUT / "split.csv"),
            bootstrap=analysis.BOOT,
            bootstrap_seed=analysis.BOOT_SEED,
        ),
    )
    path = DEST / "new_episodes.csv"
    jobs = [
        (l, m, z, p, r, g)
        for l, g in regenerate
        for m, z, p, r in product(analysis.METHODS, range(1, 6), (0, 1), range(20))
    ]
    done = rank.load_done(path)
    assert done <= set(jobs)
    todo = [j for j in jobs if j not in done]
    print(timestamp(), len(todo), "new episodes pending", flush=True)
    if todo:
        with (
            path.open("a", newline="") as f,
            mp.get_context("spawn").Pool(
                s.WORKERS, initializer=init, initargs=(True,)
            ) as pool,
        ):
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(rank.FIELDS)
            for i, row in enumerate(
                pool.imap_unordered(rank.run, todo, chunksize=3), len(done) + 1
            ):
                writer.writerow(row)
                f.flush()
                if i % 200 == 0:
                    print(timestamp(), i, "/", len(jobs), flush=True)
    assert rank.load_done(path) == set(jobs)
    import pandas as pd

    import rank_aggregation_sensitivity
    from s2_validate import atomic_csv

    frame = pd.read_csv(source, keep_default_na=False)
    cached = frame.loc[
        [(l, g) not in regenerate for l, g in zip(frame.layout, frame.pool)]
    ]
    actual = pd.concat(
        [cached, pd.read_csv(path, keep_default_na=False)], ignore_index=True
    )
    keys = rank.FIELDS[:6]
    old = frame[frame.pool == "S5"].set_index(keys).sort_index()
    new = actual[actual.pool == "S5"].set_index(keys).sort_index()
    assert new.episode_seed.equals(old.episode_seed)
    alignment, methods = analysis.analyze(actual)
    atomic_csv(actual.sort_values(keys), DEST / "episodes.csv")
    atomic_csv(alignment, DEST / "alignment.csv")
    atomic_csv(methods, DEST / "method_scores.csv")
    rank_aggregation_sensitivity.compare(DEST)
    record(
        DEST / "result.json",
        dict(
            episodes_sha256=digest(DEST / "episodes.csv"),
            reused=len(cached),
            rerun=len(jobs),
        ),
    )
    print(timestamp(), "Ranking complete", flush=True)


if __name__ == "__main__":
    with (s.OUT / ".rank.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = s.split()
        print("Core", s.read(s.OUT / "validation/result.json")["core"], flush=True)
        fit(info)
        collect()
