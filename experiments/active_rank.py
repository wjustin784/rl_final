"""Retrospective paired-segment filter and S5 rerun on the archived split."""
import ast
import csv
import gzip
import multiprocessing as mp
import shutil
from collections import defaultdict
from itertools import product

import player_split as s
import player_split_rank as runner
import step4_rank as rank
from s2_collect import timestamp
from s2_refine import digest, record

BASE = s.OUT
OUT = BASE.with_name("active_20261215")
BC = OUT / "s5"
DEST = OUT / "ranking"
WIDTH = 400


def init():
    runner.BC = BC
    runner.init()


def segments():
    import pandas as pd
    from human_roles import HH, LAYOUT_MAP
    from s2_validate import atomic_csv

    assert digest(HH) == s.read(s.OLD / "reference.json")["sha256"][HH.name]
    assert digest(BASE/"split.csv") == s.read(BASE/"frozen.json")["split"]
    shutil.copyfile(BASE/"split.csv", OUT/"split.csv")
    info = pd.read_csv(OUT/"split.csv").set_index("trial_id", verify_integrity=True)
    players = defaultdict(set)
    raw = defaultdict(list)
    with gzip.open(HH, 'rt') as handle:
        for r in csv.DictReader(handle):
            if r["layout_name"] not in LAYOUT_MAP or not all(r[f"player_{i}_is_human"] == "True" for i in (0,1)):
                continue
            uid = int(r["trial_id"])
            raw[uid].append((int(float(r["cur_gameloop"])), r["joint_action"],
                             LAYOUT_MAP[r["layout_name"]], int(r["player_0_id"]), int(r["player_1_id"])))
    assert set(info.index) == set(raw)
    records, tails = [], []
    for uid, row in info.iterrows():
        players[row.role].update([row.player_0_id, row.player_1_id])
        steps = sorted(raw[uid])
        assert all(t == j and (l,p,q) == (row.layout,row.player_0_id,row.player_1_id)
                   for j,(t,_,l,p,q) in enumerate(steps))
        n, tail = divmod(len(steps), WIDTH)
        tails.append(dict(role=row.role, layout=row.layout, trial_id=uid, tail_steps=tail))
        for k in range(n):
            joint = [ast.literal_eval(x[1]) for x in steps[k*WIDTH:(k+1)*WIDTH]]
            counts = [sum(a[i] != [0,0] for a in joint) for i in (0,1)]
            records.append(dict(role=row.role,layout=row.layout,trial_id=uid,seg=k,
                                active0=counts[0],active1=counts[1],keep=min(counts)>0))
    assert len(set.union(*players.values())) == sum(map(len,players.values()))
    manifest = pd.DataFrame(records)
    h = pd.read_csv(s.OLD/"human_metrics.csv")
    assert len(h) == 2*len(manifest)
    cross = h.assign(trial_id=h.unit.str[1:].astype(int)).merge(manifest,validate="many_to_one")
    assert len(cross)==len(h) and not cross.duplicated(["unit","seg","player"]).any()
    for i in (0,1):
        p = cross[cross.player.eq(i)]
        assert ((WIDTH*(1-p.idle)).round().astype(int)==p[f'active{i}']).all()
    atomic_csv(manifest, OUT/"segments.csv")
    atomic_csv(pd.DataFrame(tails), OUT/"tails.csv")
    print(manifest.groupby('role').keep.agg(['size','sum']))
    return manifest.loc[manifest.keep]


def fit(kept):
    import numpy as np
    init()
    import s5_bc as bc
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
    BC.mkdir(exist_ok=True)
    manifest = BC/"validation.json"
    info = kept[kept.role.isin(["s5_train","s5_test"])]
    test = set(info[info.role=="s5_test"].trial_id)
    if not manifest.exists():
        data = bc.get_examples()
        metrics = {}
        for l in s.LAYOUTS:
            rows = []
            for pair, uid, xx, yy, _ in data[l]:
                parts = info[(info.layout==l)&(info.trial_id==uid)]
                if parts.empty:
                    continue
                idx = np.concatenate([np.arange(k*800,(k+1)*800) for k in parts.seg])
                labels = yy[idx]
                counts = (labels.reshape(-1,400,2)!=Action.ACTION_TO_INDEX[Action.STAY]).sum(axis=1)
                assert np.array_equal(counts, parts[['active0','active1']].values)
                rows.append((pair,uid,xx[idx],labels,0))
            stats = bc.fit(l,rows,{r[0] for r in rows if r[1] in test})
            stats.pop('verified_orientation_changes')
            metrics[l] = stats
            print(timestamp(),l,stats["train_actions"],stats["test_actions"],stats["nll"])
        record(manifest,dict(layouts=metrics,epochs=bc.EPOCHS,seed=bc.SEED,
                             split=digest(OUT/"split.csv"),segments=digest(OUT/"segments.csv")))
    summary = s.read(manifest)
    assert summary["segments"]==digest(OUT/"segments.csv") and summary["split"]==digest(OUT/"split.csv")
    for l, stats in summary["layouts"].items():
        assert stats["sha256"] == digest(BC / f"{l}.pt")
        for use in ("train","test"):
            chosen = info[(info.layout==l)&(info.role=="s5_"+use)]
            assert set(stats[use+"_trial_ids"]) == set(chosen.trial_id)
            assert stats[use+"_actions"] == 800*len(chosen)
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
    source = BASE/"ranking/episodes.csv"
    assert digest(source) == s.read(BASE/"ranking/result.json")["episodes_sha256"]
    record(DEST/"protocol.json",dict(source=digest(source),s5=digest(BC/"validation.json")))
    regenerate = [(l,"S5") for l in s.LAYOUTS]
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
                s.WORKERS, initializer=init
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
    import fcntl
    OUT.mkdir(exist_ok=True)
    with (OUT/"rank.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(segments())
        collect()
