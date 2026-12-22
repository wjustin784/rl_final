"""Does the slowed partner match weak humans it was not tuned on? (S3_METRICS.md 4.4, appendix B 18-19)

  python -m s3.validate results/s3a_h3c_v1.csv

Human side: weak / strong ratio of m and of L/M in the 9 validation pairs (same method as the calibration).
Agent side: slow partner / normal partner, both with the "does both" ego, three games per unit.
Only the _s2 level is judged. Run this only after s3/pool.json is locked.
"""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from s3 import metrics as M
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, OUT, add_terms, contrast_table, subtask_table, unit_table
from s3.partners import LEVELS, POOL, SIDES
from s3.split import EXCLUDED, load_split
from s3.stats import ci

SEED = zlib.crc32(b"S3-validate-boot-v1")
GAMES_PER_UNIT = 3
SUFFIX = {"slow_soup": "_D", "slow_onion": "_O", "slow_both": ""}  # which side's columns to compare


def human(rng):
    sub = subtask_table()
    _, val = load_split()
    u = unit_table(sub)
    u = u[u.pair.isin(val)].reset_index(drop=True)
    cols = [f"log_{k}{s}" for k in ("m", "LM") for s in ("_O", "_D", "")]
    return contrast_table(u, cols, sorted(val), rng)[0]


def agent_units(d):
    """log m, L/M and e per unit of three consecutive games, per side and for both sides together."""
    d = d[d.episode < d.groupby(["layout", "ego", "partner", "ego_pos"]).episode.transform("size") // GAMES_PER_UNIT * GAMES_PER_UNIT]
    d = d.assign(unit=d.episode // GAMES_PER_UNIT)
    g = d.groupby(["layout", "ego", "partner", "ego_pos", "unit"]).sum(numeric_only=True)
    out = pd.DataFrame(index=g.index)
    for s, xs in (("_O", "O"), ("_D", "D"), ("", "OD")):
        c = pd.DataFrame({k: sum(g[f"par_std_{k}_{x}"] for x in xs) for k in COUNTS})
        n = sum(g[f"par_std_n_{x}"] for x in xs)
        t = add_terms(c.where(n >= MIN_SUB))
        for k in ("log_m", "log_LM", "log_e"):
            out[k + s] = t[k]
    return out.reset_index()


def ratio(u, ego, partner, col, rng, R=2000):
    """Slow / normal, averaged over maps in logs. Returns estimate, interval and the per-map values."""
    per, bs = [], []
    for lay in LAYOUTS:
        a, b = (u[(u.layout == lay) & (u.ego == ego) & (u.partner == p)][col].dropna().values for p in (partner, "normal_partner"))
        per.append(a.mean() - b.mean())
        bs.append(a[rng.integers(0, len(a), (R, len(a)))].mean(1) - b[rng.integers(0, len(b), (R, len(b)))].mean(1))
    lo, hi = ci(np.mean(bs, 0))
    return dict(ratio=float(np.exp(np.mean(per))), lo=float(np.exp(lo)), hi=float(np.exp(hi)),
                **{lay: float(np.exp(x)) for lay, x in zip(LAYOUTS, per)})


def pause_share_human():
    """Of the extra other-idle STAY of the weak group, how much comes from pauses of at least 5 steps (report only)."""
    from s3.replay import load_games
    rows = []
    for meta, log in load_games():
        if (meta["lname"], meta["trial"]) in EXCLUDED:
            continue
        for i in (0, 1):
            lab = M.label_steps(log, i)
            inp = np.zeros(log.T, bool)
            for n, t in M.pauses(log, i):
                inp[t - n + 1:t + 1] = True
            for r in M.subtasks(log, i, lab):
                if r["std"] and r["kept"]:
                    w = int((inp & (lab["cls"] == M.W_STAY))[r["t0"]:r["t1"] + 1].sum())
                    rows.append(dict(layout=meta["layout"], trial=meta["trial"], pair=tuple(sorted(meta["pid"])), pid=meta["pid"][i], in_pause=w, **r))
    sub = pd.DataFrame(rows)
    u = unit_table(sub)
    key = ["layout", "trial", "pair", "pid"]
    ev = sub[sub.num % 2 == 0].groupby(key).sum(numeric_only=True)
    ev["pause"] = ev.in_pause / (ev["T"] - ev.W_pot - ev.W_coll)
    u = u.merge(ev["pause"].reset_index(), on=key)
    from s3.h3a import contrast
    one = contrast(u, ["pause", "idle_stay", "idle_wall", "idle_int"], np.ones((1, len(u))))
    tot = sum(one[k][0, -1] for k in ("idle_stay", "idle_wall", "idle_int"))
    return float(one["pause"][0, -1] / tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(a.csv)
    h = human(rng)
    u = agent_units(d)
    hv = h[h.layout == "average"].set_index("metric")
    ps, rows = json.loads(POOL.read_text()), []
    for k in SIDES:
        for l in LEVELS:
            for what in ("m", "LM"):
                col = f"log_{what}{SUFFIX[k]}"
                for ego in sorted(u.ego.unique()):
                    r = ratio(u, ego, k + l, col, rng)
                    lo, hi = np.exp(hv.loc[col, ["lo", "hi"]].astype(float))
                    rows.append(dict(partner=k + l, in_pool=k + l in ps["S3A_slow"], what=what, ego=ego, p=ps["p"][k][l], **r,
                                     human=float(np.exp(hv.loc[col, "est"])), human_lo=lo, human_hi=hi,
                                     judged=l == "_s2" and ego == "normal_partner", ok=bool(lo <= r["ratio"] <= hi)))
    t = pd.DataFrame(rows)
    j = t[t.judged]
    ins = d.groupby("partner")[["par_ins_in_pause", "par_acted"]].sum()
    n = d.groupby("partner").size() * 400
    res = dict(passed={p: bool(g.ok.all()) for p, g in j.groupby("partner")},
               pause_share=dict(human_extra_idle=pause_share_human(),
                                partner_inserted={p: float(ins.par_ins_in_pause[p] / (n[p] - ins.par_acted[p])) for p in ins.index if p != "normal_partner"}))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    print("[human, validation pairs: log weak/strong]"); print(h.round(3).to_string(index=False))
    print("\n[judged]"); print(j.round(3).to_string(index=False))
    print("\n[same ego, all levels]"); print(t[t.ego == "normal_partner"].round(3).to_string(index=False))
    print(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    h.to_csv(OUT / "validate_human.csv", index=False); t.to_csv(OUT / "validate_partner.csv", index=False)
    (OUT / "validate.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
