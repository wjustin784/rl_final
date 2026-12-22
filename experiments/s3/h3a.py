"""H3a and the speed calibration on human data (S3_METRICS.md 4.1, 4.2, 4.4 and appendix B).

Run from experiments/:
  python -m s3.h3a lock     record the hashes of the spec and the code BEFORE any speed result exists
  python -m s3.h3a run      compute the results (refuses to run when the spec or the code changed)

The validation pairs are never used for rho here; that comes after the partner pool is locked.
"""
import argparse
import datetime as dt
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from s3 import metrics as M
from s3.split import EXCLUDED, SPLIT, V13, load_split
from s3.stats import ci, icc1

HERE = Path(__file__).parent
BASE = HERE.parent / "results/analysis/s3a"           # lock log, partner-side outputs, and the human results of v1.3
OUT = BASE if V13 else HERE.parent / "results/analysis/s3a_v14"
LOCK = BASE / "lock.jsonl"
SPEC = HERE.parents[2] / "S3_METRICS.md"
LOCKED_CODE = [HERE / f for f in ("steplog.py", "replay.py", "metrics.py", "stats.py", "split.py", "h3a.py")]

B = 10_000
SEED = zlib.crc32(b"S3-boot-v1")
LAYOUTS = ("random1", "random3", "unident_s")
MIN_SUB = 3
SENSITIVITY = {("random3", 8), ("random3", 58)}  # games where onions were passed over the counter (4.5)
COUNTS = ["L", "M", "T", "W_pot", "W_coll", "W_stay", "W_wall", "W_int"]


# ------------------------------------------------------------------ tables
def subtask_table():
    """One row per standard, kept subtask of every kept human game."""
    from s3.replay import load_games
    rows = []
    for meta, log in load_games():
        if (meta["lname"], meta["trial"]) in EXCLUDED:
            continue
        for i in (0, 1):
            for r in M.subtasks(log, i):
                if r["std"] and r["kept"]:
                    rows.append(dict(layout=meta["layout"], trial=meta["trial"], pair=tuple(sorted(meta["pid"])),
                                     pid=meta["pid"][i], nseg=M.n_segments(log.T), **r))
    return pd.DataFrame(rows)


def add_terms(d):
    """Append LT, LM, e, m and their logs to a table that holds summed counts."""
    d = d.copy()
    other = d.W_stay + d.W_wall + d.W_int
    free = d["T"] - d.W_pot - d.W_coll
    d["LT"], d["LM"], d["e"], d["m"] = d.L / d["T"], d.L / d.M, free / d["T"], 1 - other / free
    for k in ("LT", "LM", "e", "m"):
        d["log_" + k] = np.log(d[k])
    for k in ("W_stay", "W_wall", "W_int"):
        d["idle_" + k[2:]] = d[k] / free
    return d


def unit_table(sub):
    """One row per player x game: grouping value from odd subtasks, everything else from even ones.

    Units with fewer than MIN_SUB standard subtasks are dropped; a side with fewer than MIN_SUB is NaN.
    """
    key = ["layout", "trial", "pair", "pid"]
    n = sub.groupby(key).size()
    u = pd.DataFrame(index=n[n >= MIN_SUB].index)
    odd, even = sub[sub.num % 2 == 1], sub[sub.num % 2 == 0]
    u["group_LT"] = add_terms(odd.groupby(key)[COUNTS].sum()).LT
    ev = add_terms(even.groupby(key)[COUNTS].sum())
    for k in ("log_LT", "log_LM", "log_e", "log_m", "idle_stay", "idle_wall", "idle_int"):
        u[k] = ev[k]
    for x in "OD":
        s = sub[sub.side == x]
        enough = s.groupby(key).size() >= MIN_SUB
        v = add_terms(s[s.num % 2 == 0].groupby(key)[COUNTS].sum())
        u["log_m_" + x] = v.log_m.where(enough.reindex(v.index, fill_value=False))
        u["log_LM_" + x] = v.log_LM.where(enough.reindex(v.index, fill_value=False))
    return u.reset_index()


# ------------------------------------------------------------------ weak minus strong
def contrast(u, cols, weights, layouts=LAYOUTS):
    """Weak minus strong group means per map, and their average over maps.

    weights: (R, n_units) how often each unit is in each resample (all ones = the point estimate).
    Returns {col: (R, n_layouts + 1)}; the last column is the average over the maps that have a value.
    """
    R = len(weights)
    out = {c: np.full((R, len(layouts) + 1), np.nan) for c in cols}
    for li, lay in enumerate(layouts):
        idx = np.nonzero((u.layout == lay).values)[0]
        idx = idx[np.argsort(u.group_LT.values[idx], kind="stable")]
        w = weights[:, idx].astype(float)
        k = np.floor(w.sum(1) / 3)[:, None]
        before = np.cumsum(w, 1) - w
        after = w.sum(1)[:, None] - before - w
        low = np.clip(k - before, 0, w)       # the k units with the lowest L/T
        high = np.clip(k - after, 0, w)       # the k units with the highest L/T
        for c in cols:
            x = u[c].values[idx]
            ok = np.isfinite(x)
            x0 = np.where(ok, x, 0.0)
            with np.errstate(invalid="ignore", divide="ignore"):
                weak = (low * x0).sum(1) / (low * ok).sum(1)
                strong = (high * x0).sum(1) / (high * ok).sum(1)
            out[c][:, li] = weak - strong
    for c in cols:
        a = out[c][:, :-1]
        n = np.isfinite(a).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[c][:, -1] = np.where(np.isfinite(a), a, 0).sum(1) / n
    return out


def pair_weights(u, pairs, R, rng):
    """Cluster bootstrap: draw pairs with replacement, all games of a pair move together."""
    pairs = sorted(pairs)
    pos = {p: k for k, p in enumerate(pairs)}
    draws = rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=R)
    return draws[:, [pos[p] for p in u.pair]]


def summary(point, boot):
    ok = np.isfinite(boot)
    if not ok.any():
        return dict(est=float(point), lo=np.nan, hi=np.nan, dropped=int((~ok).sum()))
    lo, hi = ci(boot[ok])
    return dict(est=float(point), lo=float(lo), hi=float(hi), dropped=int((~ok).sum()))


def contrast_table(u, cols, pairs, rng):
    one = contrast(u, cols, np.ones((1, len(u))))
    bs = contrast(u, cols, pair_weights(u, pairs, B, rng))
    rows = [dict(metric=c, layout=(list(LAYOUTS) + ["average"])[k], **summary(one[c][0, k], bs[c][:, k]))
            for c in cols for k in range(len(LAYOUTS) + 1)]
    return pd.DataFrame(rows), {c: one[c][0, -1] for c in cols}, {c: bs[c][:, -1] for c in cols}


# ------------------------------------------------------------------ H3a parts
def test_sides(u, pairs, rng):
    """#12: which side is slow (A1) and whether both are (A2), plus rho and the three levels."""
    cols = ["log_m_O", "log_m_D", "log_m", "log_LM_O", "log_LM_D", "log_LM"]
    tab, one, bs = contrast_table(u, cols, pairs, rng)
    O, D = summary(one["log_m_O"], bs["log_m_O"]), summary(one["log_m_D"], bs["log_m_D"])
    diff = summary(one["log_m_D"] - one["log_m_O"], bs["log_m_D"] - bs["log_m_O"])
    slow = [x for x, own, gap in (("O", O, (-diff["hi"], -diff["lo"])), ("D", D, (diff["lo"], diff["hi"])))
            if own["hi"] < 0 and gap[1] < 0]
    res = dict(delta_O=O, delta_D=D, delta_D_minus_O=diff, A1=slow, A2=bool(O["hi"] < 0 and D["hi"] < 0))
    rho = {}
    for name, col in (("slow_onion", "log_m_O"), ("slow_soup", "log_m_D"), ("slow_both", "log_m")):
        s = summary(one[col], bs[col])
        r = dict(rho=float(np.exp(s["est"])), lo=float(np.exp(s["lo"])), hi=float(np.exp(s["hi"])), dropped=s["dropped"])
        r["p"] = dict(_s1=min(1.0, r["hi"]), _s2=min(1.0, r["rho"]), _s3=min(1.0, r["lo"]))
        rho[name] = r
    return tab, res, rho


def decomposition(u, pairs, rng):
    cols = ["log_LT", "log_LM", "log_e", "log_m", "idle_stay", "idle_wall", "idle_int"]
    tab, one, bs = contrast_table(u, cols, pairs, rng)
    parts = ["log_LM", "log_e", "log_m"]
    biggest = min(parts, key=lambda c: one[c])
    b = np.stack([bs[c] for c in parts], 1)
    ok = np.isfinite(b).all(1)
    res = dict(speed_is_main=bool(one["log_m"] < 0 and biggest == "log_m"),
               share_resamples_speed_is_main=float((np.argmin(b[ok], 1) == 2).mean()),
               sum_check=float(one["log_LT"] - sum(one[c] for c in parts)))
    tot = sum(one["idle_" + k] for k in ("stay", "wall", "int"))
    res["extra_idle_share"] = {k: float(one["idle_" + k] / tot) for k in ("stay", "wall", "int")}
    return tab, res


def icc_values(sub):
    """Per player x game values of m and L/T over all standard subtasks; pairs with at least 2 games."""
    key = ["layout", "trial", "pair", "pid"]
    n = sub.groupby(key).size()
    v = add_terms(sub.groupby(key)[COUNTS].sum())[["m", "LT"]][n >= MIN_SUB].reset_index()
    games = v.groupby("pair").trial.nunique()
    return v[v.pair.map(games) >= 2].reset_index(drop=True)


def icc_pair(v, col):
    """(player ICC, pair-gap ICC) after turning the values into z-scores within each map.

    `copy` tells repeated draws of the same pair apart in the bootstrap.
    """
    z = (v[col] - v.groupby("layout")[col].transform("mean")) / v.groupby("layout")[col].transform("std")
    z = z.values
    player = icc1(z, [f"{c}|{p}" for c, p in zip(v.copy_id, v.pid)])
    g = v.assign(z=z).sort_values("pid", kind="stable")
    grp = g.groupby(["copy_id", "pair", "layout", "trial"], sort=False).z
    gap = (grp.first() - grp.last())[grp.size() == 2]
    return player, icc1(gap.values, [str(i[:2]) for i in gap.index])


def icc_table(sub, rng, R=B):
    v = icc_values(sub)
    pairs = sorted(v.pair.unique())
    rows_of = {p: np.nonzero((v.pair == p).values)[0] for p in pairs}
    ids = [pd.factorize(v.layout)[0], v.pid.values, v.trial.values]
    rows = []
    for col in ("m", "LT"):
        point = icc_pair(v.assign(copy_id=0), col)
        bs = np.full((R, 2), np.nan)
        for b in range(R):
            pick = rng.integers(0, len(pairs), len(pairs))
            idx = np.concatenate([rows_of[pairs[k]] for k in pick])
            copy = np.concatenate([np.full(len(rows_of[pairs[k]]), c) for c, k in enumerate(pick)])
            bs[b] = fast_icc(v[col].values[idx], *(a[idx] for a in ids), copy)
        for k, name in enumerate(("player", "pair gap")):
            rows.append(dict(metric=col, icc=name, **summary(point[k], bs[:, k])))
    return pd.DataFrame(rows), dict(players=int(v.pid.nunique()), records=len(v), pairs=len(pairs))


def fast_icc(x, lay, pid, trial, copy):
    """Same numbers as icc_pair for one resample, without pandas."""
    z = np.empty(len(x))
    for l in np.unique(lay):
        s = lay == l
        z[s] = (x[s] - x[s].mean()) / x[s].std(ddof=1) if s.sum() > 1 else np.nan
    if not np.isfinite(z).all():
        return np.nan, np.nan
    player = icc1(z, copy * 1000 + pid)
    game = {}
    for zi, c, t, l, p in zip(z, copy, trial, lay, pid):
        game.setdefault((c, l, t), []).append((p, zi))
    gaps = [(k[0], sorted(g)) for k, g in game.items() if len(g) == 2]
    gap = icc1([g[0][1] - g[1][1] for _, g in gaps], [c for c, _ in gaps])
    return player, gap


def within_game(sub, pairs, rng):
    """#11: last segment minus first segment, per player x game, then map means, then their average."""
    key = ["layout", "trial", "pair", "pid"]
    s = sub.groupby(key + ["seg", "nseg"])
    v = add_terms(s[COUNTS].sum())[["log_m", "log_LT"]]
    v["n"] = s.size()
    v = v.reset_index()
    v = v[v.n >= MIN_SUB]
    first = v[v.seg == 0].set_index(key)
    last = v[(v.seg == v.nseg - 1) & (v.nseg >= 2)].set_index(key)
    d = (last[["log_m", "log_LT"]] - first[["log_m", "log_LT"]]).dropna().reset_index()
    w = pair_weights(d, pairs, B, rng)
    rows = []
    for c in ("log_m", "log_LT"):
        def stat(weights):
            per = []
            for lay in LAYOUTS:
                s = (d.layout == lay).values
                ws = weights[:, s]
                with np.errstate(invalid="ignore", divide="ignore"):
                    per.append((ws * d[c].values[s]).sum(1) / ws.sum(1))
            per = np.stack(per, 1)
            return np.column_stack([per, np.nanmean(per, 1)])
        one, bs = stat(np.ones((1, len(d)))), stat(w)
        rows += [dict(metric=c, layout=(list(LAYOUTS) + ["average"])[k], n=int(len(d) if k == 3 else (d.layout == LAYOUTS[k]).sum()),
                      **summary(one[0, k], bs[:, k])) for k in range(4)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ run
def analyse(sub, cal, tag, out):
    pairs = sorted(sub.pair.unique())
    u = unit_table(sub)
    cu = u[u.pair.isin(cal)].reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    res = {"tag": tag, "units": {l: int((u.layout == l).sum()) for l in LAYOUTS},
           "calibration_units": {l: int((cu.layout == l).sum()) for l in LAYOUTS},
           "calibration_group_size": {l: int((cu.layout == l).sum()) // 3 for l in LAYOUTS}}
    t1, res["sides"], res["rho"] = test_sides(cu, sorted(cal), rng)
    t2, res["decomposition"] = decomposition(u, pairs, rng)
    t3, res["icc_sample"] = icc_table(sub, rng)
    t4 = within_game(sub, pairs, rng)
    change = t4[(t4.metric == "log_m") & (t4.layout == "average")].est.iloc[0]
    gap = t2[(t2.metric == "log_m") & (t2.layout == "average")].est.iloc[0]
    res["within_game"] = dict(change_log_m=float(change), weak_minus_strong_log_m=float(gap),
                              more_than_half_of_gap=bool(change > abs(gap) / 2))
    for name, t in (("sides", t1), ("decomposition", t2), ("icc", t3), ("within_game", t4)):
        t.to_csv(out / f"h3a_{name}_{tag}.csv", index=False)
    (out / f"h3a_{tag}.json").write_text(json.dumps(res, indent=1) + "\n")
    return res, dict(sides=t1, decomposition=t2, icc=t3, within_game=t4)


def hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [SPEC, SPLIT, *LOCKED_CODE]}


def lock(note):
    BASE.mkdir(parents=True, exist_ok=True)
    rec = dict(time=dt.datetime.now().astimezone().isoformat(timespec="seconds"), note=note, sha256=hashes())
    (BASE / f"spec_at_lock_{rec['sha256'][SPEC.name][:8]}.md").write_bytes(SPEC.read_bytes())
    with open(LOCK, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, indent=1, ensure_ascii=False))


def run():
    last = json.loads(LOCK.read_text().splitlines()[-1]) if LOCK.exists() else None
    if last is None or any(last["sha256"].get(k) != v for k, v in hashes().items()):
        raise SystemExit("spec or code differs from the last lock record; run `python -m s3.lock` and say why")
    OUT.mkdir(parents=True, exist_ok=True)
    sub = subtask_table()
    cal, _ = load_split()
    pd.set_option("display.width", 160)
    for tag, s in (("main", sub), ("no_r3_g8_g58", sub[~sub[["layout", "trial"]].apply(tuple, 1).isin(SENSITIVITY)])):
        res, tabs = analyse(s, cal, tag, OUT)
        print(f"\n================ {tag}")
        print(json.dumps(res, indent=1))
        for k, t in tabs.items():
            print(f"\n[{k}]\n{t.round(3).to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["lock", "run"])
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    lock(a.note) if a.stage == "lock" else run()
