"""Phase B + C of the S2 partner-validation plan (docs/plan/S2_NEXT_PLAN.md).

Phase B: measure existing partners (R bias agents, RL agents, scripted bots incl. the reactive
         ComplementAgent and the S4 single-switch bots) on the same human-likeness metrics as
         human_likeness.py, paired with RL egos as teammates. No ranking of methods.
Phase C: BiasSwitchPolicy partners (harness.py) = R bias agents that switch between each other with
         a per-step hazard h. h is the ONLY tuned parameter and is chosen on SR (calibration metric)
         with calibration egos (seed 1, 2); all other metrics are then measured on fresh episodes with
         held-out egos (seed 3, 4) (validation).

usage (in experiments/, conda env zsceval):
  python partner_likeness.py run   --stage B      # Phase B episodes  -> results/likeness_B.csv
  python partner_likeness.py run   --stage C      # hazard sweep      -> results/likeness_C.csv
  python partner_likeness.py run   --stage V      # validation        -> results/likeness_V.csv
  python partner_likeness.py analyze              # tables            -> results/analysis/s2_likeness/
"""
import argparse, csv, json, multiprocessing as mp, os, sys, time, zlib
from itertools import product
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "results/analysis/s2_likeness"
LAYOUTS = ["random1", "random3", "unident_s"]
METHODS = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
CAL_SEEDS, VAL_SEEDS = (1, 2), (3, 4)
HAZARDS = [0.0, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08]
SCRIPTS = ["bot_p0.5", "place_onion_in_pot", "deliver_soup", "fluid_q0.1", "fluid_q0.45", "probe_adapt",
           "role_switch_onion2deliver", "role_switch_deliver2onion", "bot_p0.5_eps0.2"]
ONION_EV = ("pickup_onion_from_O", "PLACEMENT_IN_POT")
FIELDS = ["stage", "layout", "group", "partner", "hazard", "ego", "ego_seed", "ego_pos", "reward",
          "events", "acts_ego", "acts_partner", "switches"]


# ------------------------------------------------------------------ bias reward weights
W_NAMES = ["put_onion_on_X", "put_dish_on_X", "put_soup_on_X", "pickup_onion_from_X", "pickup_onion_from_O",
           "pickup_dish_from_X", "pickup_dish_from_D", "pickup_soup_from_X", "USEFUL_DISH_PICKUP", "SOUP_PICKUP",
           "PLACEMENT_IN_POT", "delivery", "STAY", "MOVEMENT", "IDLE_MOVEMENT", "IDLE_INTERACT_X",
           "IDLE_INTERACT_EMPTY", "sparse_reward"]
# zsceval/scripts/overcooked/shell/train_bias_agents.sh, branch for random1 / random3 / unident_s
W0_SPEC = "0,0,0,0,[-20:0:10],0,[-20:0:10],0,3,5,3,[-20:0],[-0.1:0:0.1],0,0,0,0,[0.1:1]"


def bias_weights(hsp_seed):
    """Re-derive the w0 that train_bias_agent.py used for seed `hsp_seed` (w0_offset = 0)."""
    vals = [[float(v) for v in s[1:-1].split(":")] if s.startswith("[") else [float(s)] for s in W0_SPEC.split(",")]
    bias_idx = [i for i, v in enumerate(vals) if len(v) > 1]
    cands = [c for c in product(*vals) if sum(c[i] != 0 for i in bias_idx) <= 3]
    w = cands[hsp_seed % len(cands)]
    return {W_NAMES[i]: w[i] for i in bias_idx}


# ------------------------------------------------------------------ partners
def r_pool(layout):
    from pools import reference_pool
    return reference_pool(layout)


def phase_b_partners(layout):
    from pools import ego_spec
    P = [("R", k, v) for k, v in r_pool(layout).items()]
    P += [("RL agent", f"{m}{s}", ego_spec(layout, m, s)) for m in METHODS for s in (5,)]
    P += [("script", k, dict(script=k)) for k in SCRIPTS]
    return P


def switch_partners(layout, pairs):
    """'bsw_all' = all 20 R agents; 'bsw_pair' = most onion-leaning vs most dish-leaning R agent."""
    R = r_pool(layout)
    out = {"bsw_all": (list(R), [R[k] for k in R])}
    a, b = pairs[layout]
    out["bsw_pair"] = ([a, b], [R[a], R[b]])
    return out


def egos(seeds):
    return [(m, s) for m in METHODS for s in seeds]


# ------------------------------------------------------------------ runner
def key(j):
    return "|".join(str(j[k]) for k in ("stage", "layout", "partner", "hazard", "ego", "ego_seed", "ego_pos"))


def work(j):
    import harness
    from pools import ego_spec
    try:
        r = harness.run_pair(j["layout"], ego_spec(j["layout"], j["ego"], j["ego_seed"]), j["spec"], j["ego_pos"], 1,
                             seed=zlib.crc32(key(j).encode()) % (2 ** 31), log=True)[0]
    except Exception as e:
        print("JOB FAILED", key(j), repr(e), flush=True)
        return None
    return {**{k: j[k] for k in FIELDS if k in j}, **{k: r[k] for k in ("reward", "events", "acts_ego",
                                                                         "acts_partner", "switches")}}


def build_jobs(stage):
    jobs = []
    if stage == "B":
        for L in LAYOUTS:
            for g, pid, spec in phase_b_partners(L):
                for m, s in egos(CAL_SEEDS):
                    for pos in (0, 1):
                        jobs.append(dict(stage="B", layout=L, group=g, partner=pid, hazard="", spec=spec,
                                         ego=m, ego_seed=s, ego_pos=pos))
    else:
        pairs = json.load(open(OUT / "bsw_pairs.json"))
        chosen = json.load(open(OUT / "bsw_hazard.json")) if stage == "V" else None
        for L in LAYOUTS:
            for name, (names, specs) in switch_partners(L, pairs).items():
                hs = HAZARDS if stage == "C" else [chosen[L][name]]
                for h in hs:
                    spec = dict(switch=specs, hazard=h, names=names)
                    for m, s in egos(CAL_SEEDS if stage == "C" else VAL_SEEDS):
                        for pos in (0, 1):
                            for rep in range(4):
                                jobs.append(dict(stage=stage, layout=L, group=name, partner=f"{name}_h{h}_r{rep}",
                                                 hazard=h, spec=spec, ego=m, ego_seed=s, ego_pos=pos))
    return jobs


def run(stage, workers):
    out = ROOT / f"results/likeness_{stage}.csv"
    done = set()
    if out.exists():
        with open(out) as f:
            done = {key(r) for r in csv.DictReader(f)}
    jobs = [j for j in build_jobs(stage) if key(j) not in done]
    print(f"stage {stage}: {len(jobs)} jobs to run ({len(done)} done)", flush=True)
    new = not out.exists()
    t0 = time.time()
    with open(out, "a", newline="") as f, mp.get_context("spawn").Pool(workers) as pool:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new: w.writeheader()
        for i, r in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            if r: w.writerow(r); f.flush()
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    print(f"stage {stage} finished in {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ metrics
def agent_metrics(df):
    """Same seg_metrics() as for humans; the logged agent's actions are mapped to the human format."""
    import pandas as pd
    from human_likeness import seg_metrics
    amap = {"s": [0, 0], "m": [1, 0], "i": "interact"}
    rows = []
    for r in df.itertuples():
        ev = [tuple(e) for e in json.loads(r.events)]
        acts = [[amap[a], amap[b]] for a, b in zip(r.acts_ego, r.acts_partner)]
        n = len(acts)
        for who, role in ((1, "partner"), (0, "ego")):
            m = seg_metrics(ev, [None] + acts, 1, n + 1, who)  # events use t = 1..n
            on = sum(1 for _, j, e in ev if j == who and e in ONION_EV)
            di = sum(1 for _, j, e in ev if j == who and e not in ONION_EV)
            m["onion_share"] = on / (on + di) if on + di else float("nan")
            rows.append(dict(stage=r.stage, layout=r.layout, group=r.group, partner=r.partner, hazard=r.hazard,
                             ego=r.ego, ego_seed=r.ego_seed, ego_pos=r.ego_pos, who=role, reward=r.reward,
                             unit=f"{r.partner}|{r.ego}{r.ego_seed}|{r.ego_pos}", n_switch=len(json.loads(r.switches)) - 1
                             if r.switches not in ("", "[]") else 0, **m))
    return pd.DataFrame(rows)


def load_metrics(stage):
    import pandas as pd
    p = ROOT / f"results/likeness_{stage}.csv"
    cache = OUT / f"agent_metrics_{stage}.csv"
    if cache.exists() and cache.stat().st_mtime > p.stat().st_mtime:
        return pd.read_csv(cache)
    m = agent_metrics(pd.read_csv(p, keep_default_na=False))
    m.to_csv(cache, index=False)
    return m


def dist_table(h, ceil, agents, by, metrics, rng, B=300):
    """Wasserstein distance (partner rows vs half of the humans), median over B resamples, / ceiling p95."""
    import numpy as np
    from scipy.stats import wasserstein_distance
    rows = []
    for keys, d in agents.groupby(["layout"] + by):
        L = keys[0]
        hl = h[h.layout == L]
        for mt in metrics:
            hd, od = hl.dropna(subset=[mt]), d.dropna(subset=[mt])
            if len(od) < 5:
                continue
            hu = hd.unit.unique()
            ds = []
            for _ in range(B):
                a = set(rng.choice(hu, len(hu) // 2, replace=False))
                x = hd[hd.unit.isin(a)][mt].values
                y = od[mt].values[rng.integers(0, len(od), len(x))]
                ds.append(wasserstein_distance(x, y))
            c = ceil[(ceil.layout == L) & (ceil.metric == mt)].ceiling_p95.iloc[0]
            rows.append(dict(zip(["layout"] + by, keys), metric=mt, n=len(od), mean=od[mt].mean(),
                             human_mean=hd[mt].mean(), dist=np.median(ds), ceiling_p95=c, ratio=np.median(ds) / c))
    return pd_frame(rows)


def pd_frame(rows):
    import pandas as pd
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--stage", default="B")
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "run":
        run(a.stage, a.workers)
    else:
        import likeness_analyze
        likeness_analyze.main()


if __name__ == "__main__":
    main()
