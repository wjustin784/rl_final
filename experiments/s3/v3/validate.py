"""Judgement A of S3-A version 3: does the pool look like people? (S3_METRICS.md 8.2)

  python -W ignore -m s3.v3.validate results/s3a_v3_likeness_v1.csv

Judged on raw values, nothing is lined up. Three metrics x three maps, distance / limit <= 1 passes, all nine cells of both parts:
  A1   against all people, the ruler of 7.2 with S2's functions
  A2   against people who were NOT copied: 1,000 random splits of the 19 pairs, the games that copied one of ten pairs against the other nine pairs
Everything else that is printed is report only.
"""
import json, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance as W
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table
from s3.v2.pool import names as v2_names
from s3.v2.validate import human_table, pick, ruler, show
from s3.v3.partners import NAMES, PARTS, PEOPLE, share

OUT = Path("results/analysis/s3a_v3")
SEED_A1, SEED_A2, SPLITS = zlib.crc32(b"S3-v3-likeness-v1"), zlib.crc32(b"S3-v3-heldout-v1"), 1000
METRICS = ("speed", "path", "efficiency")


def raw(t):
    return t.assign(speed=t.m, path=t.LM, efficiency=t.LT)


def people():
    """One row per player and 400-step segment, raw values, with the pair; the same rows as multiples of the fast third (7.2); one row per player-game, raw."""
    seg, game = human_table(); pair = subtask_table().groupby(["layout", "trial"]).pair.first()
    return raw(seg).assign(pair=[pair[k] for k in zip(seg.layout, seg.trial)]), seg, raw(game)


def games(d):
    """One row per game of an agent, raw values. Fewer than 3 standard subtasks: no value. person = the copied player-game, pair = their pair."""
    d = d.sort_values(["layout", "partner", "ego_pos", "ego", "episode"], kind="stable").reset_index(drop=True)      # the order in the file is the order of finishing
    s = pd.DataFrame({k: d[f"par_std_{k}_O"] + d[f"par_std_{k}_D"] for k in COUNTS})
    t = raw(add_terms(s.where(d.par_std_n_O + d.par_std_n_D >= MIN_SUB))).assign(layout=d.layout, partner=d.partner, unit=np.arange(len(d)))
    who = [PEOPLE[l][int(p[4:]) - 1][c] if c >= 0 else None for l, p, c in zip(d.layout, d.partner, d.par_copied)]
    return t.assign(person=[w and (w["trial"], w["pid"]) for w in who], pair=[w and tuple(w["pair"]) for w in who])


def heldout(h, t, others={}, seed=SEED_A2, splits=SPLITS):
    """One row per cell. `limit` = 95th percentile, over the splits, of the distance between the ten pairs themselves and the other nine.

    Every copied player-game of the ten pairs weighs the same. `others`: other pools, always whole, against the same nine pairs.
    """
    pairs = sorted(h.pair.unique()); rng = np.random.default_rng(seed); tens = [{pairs[i] for i in rng.permutation(len(pairs))[:10]} for _ in range(splits)]; rows = []
    for c in METRICS:
        for l in LAYOUTS:
            x, y = t[t.layout == l].dropna(subset=[c]), h[h.layout == l].dropna(subset=[c])
            xv, xp, yv, yp = x[c].to_numpy(), x.pair.tolist(), y[c].to_numpy(), y.pair.tolist(); n = x.groupby("person")[c].transform("size").to_numpy()
            o = {k: p[p.layout == l][c].dropna().to_numpy() for k, p in others.items()}; d = {k: [] for k in ("partners", "people", *o)}
            for ten in tens:
                a, b = np.array([q in ten for q in xp]), np.array([q in ten for q in yp])
                d["partners"].append(W(xv[a], yv[~b], 1 / n[a])); d["people"].append(W(yv[b], yv[~b]))
                for k, v in o.items(): d[k].append(W(v, yv[~b]))
            lim = np.percentile(d["people"], 95); r = np.median(d["partners"]) / lim
            rows.append(dict(metric=c, layout=l, distance=np.median(d["partners"]), ceiling=lim, ratio=r, ok=bool(r <= 1), **{f"inside: {k}": float(np.mean(np.array(v) <= lim)) for k, v in d.items()}, **{f"ratio: {k}": np.median(d[k]) / lim for k in ("people", *o)}))
    return pd.DataFrame(rows)


def in_long_stops(moves):
    """Share of the steps standing still that lie in stops of 5 steps or more."""
    s = [len(x) for x in moves.split("1") if x]; return sum(x for x in s if x >= 5) / max(sum(s), 1)


def segments_without_action():
    """S2's filter of 2026-12-15: (map, trial, segment) in which either player records STAY on all 400 steps."""
    from s3.replay import MAP, games as hh, load_hh
    out = set()
    for lname, trial, x in (g for g in hh(load_hh()) if g[0] in MAP):
        ja = [json.loads(a.replace("'", '"')) for a in x.joint_action]
        out |= {(MAP[lname], trial, k) for k in range(len(ja) // 400) if min(sum(a[i] != [0, 0] for a in ja[400 * k:400 * (k + 1)]) for i in (0, 1)) == 0}
    return out


def check(d):
    """The run is complete and nothing else is in the file."""
    from s3.v3.run import METHODS, N, N_R, N_V2, SEED
    n = d.groupby(["layout", "partner", "ego", "ego_pos"]).size().reset_index(name="n")
    want = n.partner.map(lambda p: N if p in NAMES else N_R if p.startswith("bias") else N_V2)
    assert len(n) == 3 * (9 + 20 + 8) * 7 * 2 and (n.n == want).all() and set(d.ego) == {f"{m}{SEED}" for m in METHODS}, "the run is not complete"


def main(csv):
    d = pd.read_csv(csv); check(d); OUT.mkdir(parents=True, exist_ok=True)
    mine, old, bias = d[d.partner.isin(NAMES)], d[d.partner.str.startswith("near")], d[d.partner.str.startswith("bias")]
    h, h_own, game = people(); t, v2, r = games(mine), pick(games(old), v2_names()), games(bias)

    a1 = ruler(h, t, METRICS, SEED_A1); a2 = heldout(h, t, {"version 2": v2, "R": r}); passed = bool(a1.ok.all()), bool(a2.ok.all())
    show("=== JUDGED, A1: version 3 against all people, raw values, 400-step units (<= 1 passes)", a1); print(f"cells passed: {a1.ok.sum()}/9")
    show("=== JUDGED, A2: partners that copy ten pairs against the other nine pairs (<= 1 passes)", a2); print(f"cells passed: {a2.ok.sum()}/9")
    print(f"\njudgement A: {'PASS' if all(passed) else 'NOT PASSED'}   (A1 {'pass' if passed[0] else 'not passed'}, A2 {'pass' if passed[1] else 'not passed'})")
    pd.concat([a1.assign(part="A1"), a2.assign(part="A2")]).to_csv(OUT / "likeness_judged.csv", index=False)
    (OUT / "likeness.json").write_text(json.dumps(dict(A1_cells=int(a1.ok.sum()), A2_cells=int(a2.ok.sum()), judgement_A=all(passed), source=csv), indent=1) + "\n")

    print("\n######## report only"); more = []
    print("share of the 1,000 splits inside the limit (people against people: 95%): " + ", ".join(f"{k} {a2[f'inside: {k}'].mean():.0%}" for k in ("partners", "version 2", "R")))
    print(a2.pivot(index="metric", columns="layout", values="inside: partners").loc[list(METRICS)].round(2).to_string())
    for name, p in (("version 2", v2), ("R", r)):
        x = ruler(h, p.assign(unit=np.arange(len(p))), METRICS, SEED_A1); show(f"{name}, as A1 ({x.ok.sum()}/9)", x); more.append(x.assign(what=f"{name}, A1"))
        print(f"   as A2: {(a2[f'ratio: {name}'] <= 1).sum()}/9  " + " ".join(f"{q:.2f}" for q in a2[f"ratio: {name}"]))
    fast = t[t.partner.isin(PARTS["fast"])].groupby("layout")[["speed", "efficiency"]].mean()
    x = ruler(h_own, t.assign(**{c: t[c] / t.layout.map(fast[c]) for c in fast}), METRICS, SEED_A1)
    show(f"gap between slow and fast only: everybody divided by his own fast third ({x.ok.sum()}/9)", x); more.append(x.assign(what="version 3, own fast third"))
    for k, part in enumerate(PARTS):
        x = ruler(h[h.third == k], t[t.partner.isin(PARTS[part])], METRICS, SEED_A1); show(f"{part} three against the {part} third of people ({x.ok.sum()}/9)", x); more.append(x.assign(what=f"version 3, {part} third"))
    drop = segments_without_action(); keep = h[[(l, u, s) not in drop and s < 3 for l, u, s in zip(h.layout, h.trial, h.seg)]]
    x = ruler(keep, t, METRICS, SEED_A1); show(f"people as S2 filters them, {len(drop)} segments dropped ({x.ok.sum()}/9)", x); more.append(x.assign(what="version 3, S2 filter"))
    big = pd.concat([ruler(h, t, METRICS, s).assign(seed=s) for s in range(20)]); print("\nA1 with 20 other random seeds: cells passed " + " ".join(map(str, big.groupby("seed").ok.sum())) + "; ratios " + "; ".join(f"{c} {l} {g.ratio.min():.2f}-{g.ratio.max():.2f}" for (c, l), g in big.groupby(["metric", "layout"], sort=False)))

    print("\nweak / strong (slow three / fast three; people by thirds on the even subtasks), three maps | average")
    mean = lambda x, c: np.log(x[c].dropna()).mean(); line = lambda v: " ".join(f"{np.exp(q):.2f}" for q in v) + f" | {np.exp(np.mean(v)):.2f}"
    for c in METRICS:
        print(f"   {c:10s} people    " + line([mean(game[(game.layout == l) & (game.third == 0)], c) - mean(game[(game.layout == l) & (game.third == 2)], c) for l in LAYOUTS]))
        for who, p, (slow, quick) in (("version 3", t, (PARTS["slow"], PARTS["fast"])), ("version 2", v2, (v2_names("slow"), v2_names("fast")))):
            print(f"   {'':10s} {who} " + line([mean(p[(p.layout == l) & p.partner.isin(slow)], c) - mean(p[(p.layout == l) & p.partner.isin(quick)], c) for l in LAYOUTS]))
    print("\ndid the copying work? per map, slowest to fastest: share of steps the copied people act / raw speed of the partner")
    for l in LAYOUTS:
        print(f"   {l:10s}" + "  ".join(f"{share(l, p):.2f}/{t[(t.layout == l) & (t.partner == p)].speed.mean():.2f}" for p in NAMES))
    q = mine.groupby("partner")[["par_ins_in_pause", "par_ins_judged_O", "par_ins_judged_D"]].sum(); q = q.par_ins_in_pause / (q.par_ins_judged_O + q.par_ins_judged_D)
    print("   share of standing still that lies in stops of 5+ steps, copied people / partner: " + "  ".join(f"{np.mean([in_long_stops(x['moves']) for l in LAYOUTS for x in PEOPLE[l][k]]):.0%}/{q[p]:.0%}" for k, p in enumerate(NAMES)))
    print("   raw means (speed, path, efficiency), people | version 3: " + "; ".join(f"{l} " + " ".join(f"{h[h.layout == l][c].mean():.2f}" for c in METRICS) + " | " + " ".join(f"{t[t.layout == l][c].mean():.2f}" for c in METRICS) for l in LAYOUTS))
    wrong = mine.par_dec_10_soup + mine.par_dec_01_onion + mine.par_dec_00_soup
    print(f"\npartner script errors: {int(mine.par_failed.sum())} of {int(mine.par_acted.sum())} steps; forced choices of work against the rule: {int(wrong.sum())}; games without a value: " + ", ".join(f"{l} {t[t.layout == l].speed.isna().mean():.1%}" for l in LAYOUTS) + "; games with 50+ steps without progress: " + ", ".join(f"{l} {(g.max_gap >= 50).mean():.1%}" for l, g in mine.groupby("layout")))
    pd.concat(more).to_csv(OUT / "likeness_report.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
