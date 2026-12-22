"""Run S3 games. Resumable and parallel, one CSV row per episode.

  python -m s3.games check --out results/s3a_partner_check_v1.csv     partner-side check (S3_METRICS.md 5)
  python -m s3.games h3c   --out results/s3a_h3c_v1.csv               H3c control egos (S3_METRICS.md 2)
  python -m s3.games h3b   --out results/s3a_h3b_v1.csv               R partners with FCP seed 1 (S3_METRICS.md 4.3)

Cells are seeded with crc32 of their key, like run.py. Never reuse an --out file for another stage.
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
import zlib

import numpy as np

LAYOUTS = ["random1", "random3", "unident_s"]
EGOS = ["normal_partner", "probe_fixed_onion", "deliver_soup", "fluid_q0.45"]  # does both / onions only / serves only / fluid
KEY = ["stage", "layout", "ego", "partner", "ego_pos"]
SUMS = ["L", "M", "T", "W_pot", "W_coll", "W_stay", "W_wall", "W_int"]


def episode_row(log, ego_pos, partner=None):
    """Everything the S3 analyses need from one game. partner: the partner's script object (None for a network)."""
    from s3 import metrics as M
    from s3.steplog import EFFECTS, EV, STAY
    lay = M.get_layout(log.layout)
    row = dict(reward=log.reward)

    def put(d):
        assert not row.keys() & d.keys(), row.keys() & d.keys()
        row.update(d)

    progress = np.nonzero((log.ev != 0).any(1))[0]
    row["max_gap"] = int(np.diff(np.concatenate([[-1], progress, [log.T]])).max() - 1)  # steps without progress
    for role, i in (("ego", ego_pos), ("par", 1 - ego_pos)):
        lab = M.label_steps(log, i, lay)
        row[f"{role}_failed"] = log.failed[i]
        row[f"{role}_acted"] = int(log.acted[:, i].sum())
        put({f"{role}_{k}": v for k, v in M.side_counts(log, i, lab["side"]).items()})
        put({f"{role}_{k}": int((log.ev[:, i] == EV[k]).sum()) for k in EFFECTS})
        if role == "ego":
            continue
        subs = [r for r in M.subtasks(log, i, lab, lay) if r["std"]]
        for x in "OD":
            own = [r for r in subs if r["side"] == x]
            put({f"par_std_n_{x}": len(own), **{f"par_std_{k}_{x}": int(sum(r[k] for r in own)) for k in SUMS}})
        put({f"par_int_{k}": v for k, v in M.invalid_interacts(log, i, lay).items()})
        ins = ~log.acted[:, i]
        judged = np.array([j[i] or "-" for j in log.judged])
        put({f"par_ins_judged_{x}": int((ins & (judged == x)).sum()) for x in "OD"})
        put({f"par_ins_label_{x}": int((ins & (lab["side"] == x)).sum()) for x in "ODU"})
        row["par_ins_in_pause"] = int(sum(ins[t - n + 1:t + 1].sum() for n, t in M.pauses(log, i)))
        # side-switch rate on windows of 50 actions (not steps): how many labelled neighbours, how many differ
        ev, on = log.ev[log.acted[:, i], i], []
        for w in range(0, len(ev), 50):
            o = np.isin(ev[w:w + 50], [EV["pickup_onion_from_O"], EV["PLACEMENT_IN_POT"]]).sum()
            d = np.isin(ev[w:w + 50], [EV["pickup_dish_from_D"], EV["SOUP_PICKUP"], EV["delivery"]]).sum()
            if o != d:
                on.append(o > d)
        row["par_sr_pairs"], row["par_sr_switch"] = max(len(on) - 1, 0), int((np.diff(on) != 0).sum()) if len(on) > 1 else 0
        dec = getattr(partner, "decisions", [])
        for o in (0, 1):
            for s in (0, 1):
                jobs = [j.startswith("pickup_onion") for a, b, j in dec if (a, b) == (bool(o), bool(s))]
                row[f"par_dec_{o}{s}_onion"], row[f"par_dec_{o}{s}_soup"] = sum(jobs), len(jobs) - sum(jobs)
    return row


def work(j):
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % (2 ** 31)
    try:
        return [{**{k: j[k] for k in KEY}, "episode": ep, **episode_row(log, j["ego_pos"], inner)}
                for ep, (log, inner) in enumerate((net_games if j["stage"] == "h3b" else script_games)(j, seed))]
    except Exception as e:  # noqa: BLE001
        print("JOB FAILED", [j[k] for k in KEY], repr(e), flush=True)
        return []


def script_games(j, seed):
    from s3.partners import SlowPartner, make
    from s3.rollout import Safe, build, play
    # the normal partner runs as the wrapper with p = 1, which is step-by-step the plain script
    # (test_partners.py), so that its job choices are recorded too
    inner = SlowPartner(1.0, 1.0, seed) if j["partner"] == "normal_partner" else make(j["partner"], seed)
    pair = [build(j["ego"]), Safe(inner)]
    for log, _ in play(j["layout"], pair if j["ego_pos"] == 0 else pair[::-1], seed, j["n"]):
        yield log, inner


def net_games(j, seed):
    from pools import ego_spec, reference_pool
    from s3.rl_rollout import play_net
    ego = ego_spec(j["layout"], j["ego"][:-1], int(j["ego"][-1]))
    partner = dict(script="normal_partner") if j["partner"] == "normal_partner" else reference_pool(j["layout"])[j["partner"]]
    for log, inner in play_net(j["layout"], ego, partner, j["ego_pos"], j["n"], seed, slow_seed=seed):
        yield log, inner


def jobs_for(stage, n):
    if stage == "h3b":
        from pools import reference_pool
        return [dict(stage=stage, layout=lay, ego="fcp1", partner=p, ego_pos=pos, n=n)
                for lay in LAYOUTS for p in ["normal_partner", *reference_pool(lay)] for pos in (0, 1)]
    from s3.partners import partner_names
    egos = ["normal_partner"] if stage == "check" else EGOS
    return [dict(stage=stage, layout=lay, ego=e, partner=p, ego_pos=pos, n=n)
            for lay in LAYOUTS for e in egos for p in partner_names() for pos in (0, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "h3c", "h3b"])
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    n = a.episodes or {"check": 50, "h3c": 200, "h3b": 50}[a.stage]
    jobs, done = jobs_for(a.stage, n), set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {tuple(r[k] for k in KEY) for r in csv.DictReader(f)}
    todo = [j for j in jobs if tuple(str(j[k]) for k in KEY) not in done]
    print(f"{len(jobs)} cells x {n} episodes, {len(todo)} cells to run", flush=True)
    t0 = time.time()
    with open(a.out, "a", newline="") as fh, mp.get_context("fork").Pool(a.workers, maxtasksperchild=8) as pool:
        writer = None
        for i, rows in enumerate(pool.imap_unordered(work, todo)):
            if not rows:
                continue
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if fh.tell() == 0:
                    writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            if (i + 1) % 12 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                print(f"{i + 1}/{len(todo)}  {el / 60:.1f} min  eta {el / (i + 1) * (len(todo) - i - 1) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
