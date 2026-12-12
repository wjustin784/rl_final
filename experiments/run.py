"""Parallel, resumable runner. Appends one CSV row per episode.

usage: python run.py --layouts random1 random3 --episodes 10 --out results/pilot_v1.csv [--only-ego fcp:1 --pools R]
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
import zlib

N_EP_DEFAULT = 10


def job_key(j):
    return (j["layout"], j["ego_method"], str(j["ego_seed"]), j["pool"], j["partner_id"], str(j["ego_pos"]))


def work(j):
    import harness
    from pools import ego_spec
    before = harness.SafeAgent.failures
    try:
        rows = harness.run_pair(j["layout"], ego_spec(j["layout"], j["ego_method"], j["ego_seed"]), j["partner"],
                                j["ego_pos"], j["n"], trace=j.get("trace", False), seed=zlib.crc32("|".join(job_key(j)).encode()) % (2**31))
    except Exception as e:  # never kill the whole sweep; the job stays missing and is retried on resume
        print("JOB FAILED", job_key(j), repr(e), flush=True)
        return []
    meta = {k: j[k] for k in ("layout", "ego_method", "ego_seed", "pool", "partner_id", "ego_pos")}
    if harness.SafeAgent.failures - before:
        print("SCRIPT_FAIL_STEPS", job_key(j), harness.SafeAgent.failures - before, flush=True)
    return [{**meta, **r} for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layouts", nargs="+", default=["random1", "random3"])
    ap.add_argument("--episodes", type=int, default=N_EP_DEFAULT)
    ap.add_argument("--out", default="results/pilot_v1.csv")
    ap.add_argument("--only-ego", nargs="*", default=None, help="e.g. fcp:1")
    ap.add_argument("--pools", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--trace", action="store_true", help="add per-50-step onion/dish event counts")
    a = ap.parse_args()

    from pools import METHODS, SEEDS, partner_pools
    jobs = []
    for L in a.layouts:
        for m in METHODS:
            for s in SEEDS:
                if a.only_ego and f"{m}:{s}" not in a.only_ego:
                    continue
                for pool, partners in partner_pools(L, m, s).items():
                    if a.pools and pool not in a.pools:
                        continue
                    for pid, spec in partners.items():
                        for pos in (0, 1):
                            jobs.append(dict(layout=L, ego_method=m, ego_seed=s, pool=pool, partner_id=pid,
                                             partner=spec, ego_pos=pos, n=a.episodes, trace=a.trace))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for r in csv.DictReader(f):
                done.add((r["layout"], r["ego_method"], r["ego_seed"], r["pool"], r["partner_id"], r["ego_pos"]))
    todo = [j for j in jobs if job_key(j) not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if not todo:
        return

    writer, fh = None, open(a.out, "a", newline="")
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=50) as pool:
        for i, rows in enumerate(pool.imap_unordered(work, todo, chunksize=1)):
            if not rows:
                continue
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if fh.tell() == 0:
                    writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                print(f"{i+1}/{len(todo)} jobs  {el/60:.1f} min  eta {el/(i+1)*(len(todo)-i-1)/60:.1f} min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
