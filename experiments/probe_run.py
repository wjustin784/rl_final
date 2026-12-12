"""Step 3 (S2 iff validity): scripted probe egos x S2 partners. Resumable, parallel, one CSV row per episode.

probes : probe_adapt (complements partner), probe_random (same scripts, ignores partner), probe_fixed_onion,
         each also with eps=0.2 random actions (low motor skill)
partners: place_onion_in_pot / deliver_soup (rigid specialists, R-like), fluid_q0.45 (human-calibrated switch rate),
          fluid_q0.1 (rarely switches), bot_p0.5 (balanced, denominator of the ratio metric)

usage: python probe_run.py --episodes 30 --out results/probe_v1.csv
"""
import argparse
import csv
import multiprocessing as mp
import os
import time
import zlib

PROBES = ["probe_adapt", "probe_random", "probe_fixed_onion",
          "probe_adapt_eps0.2", "probe_random_eps0.2", "probe_fixed_onion_eps0.2"]
PARTNERS = ["place_onion_in_pot", "deliver_soup", "fluid_q0.45", "fluid_q0.1", "bot_p0.5"]
LAYOUTS = ["random1", "random3", "unident_s"]


def key(j):
    return (j["layout"], j["probe"], j["partner_id"], str(j["ego_pos"]))


def work(j):
    import harness
    try:
        rows = harness.run_pair(j["layout"], dict(script=j["probe"]), dict(script=j["partner_id"]), j["ego_pos"],
                                j["n"], seed=zlib.crc32("|".join(key(j)).encode()) % (2**31), trace=True)
    except Exception as e:
        print("JOB FAILED", key(j), repr(e), flush=True)
        return []
    return [{"layout": j["layout"], "probe": j["probe"], "partner_id": j["partner_id"], "ego_pos": j["ego_pos"], **r}
            for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--out", default="results/probe_v1.csv")
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    jobs = [dict(layout=L, probe=p, partner_id=q, ego_pos=pos, n=a.episodes)
            for L in LAYOUTS for p in PROBES for q in PARTNERS for pos in (0, 1)]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["layout"], r["probe"], r["partner_id"], r["ego_pos"]) for r in csv.DictReader(f)}
    todo = [j for j in jobs if key(j) not in done]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    fh, writer, t0 = open(a.out, "a", newline=""), None, time.time()
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=20) as pool:
        for i, rows in enumerate(pool.imap_unordered(work, todo)):
            if not rows:
                continue
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                if fh.tell() == 0:
                    writer.writeheader()
            writer.writerows(rows); fh.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                print(f"{i+1}/{len(todo)}  {el/60:.1f} min  eta {el/(i+1)*(len(todo)-i-1)/60:.1f} min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
