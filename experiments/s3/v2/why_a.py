"""Post-hoc, report only (written after the verdict): why did three of the nine likeness cells fail?

  python -W ignore -m s3.v2.why_a play      replay the 2,304 pool games with the same seeds and keep every subtask
  python -W ignore -m s3.v2.why_a           the analysis
"""
import multiprocessing as mp, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, add_terms, subtask_table
from s3.games import KEY
from s3.v2 import run, validate as A
from s3.v2.pool import PARTS, load, names
FILE = A.OUT / "likeness_subtasks.csv.gz"


def replay(j):
    from pools import ego_spec
    from s3 import metrics as M
    from s3.rl_rollout import play_net
    seed = zlib.crc32("|".join(str(j[k]) for k in KEY).encode()) % 2 ** 31
    g = play_net(j["layout"], ego_spec(j["layout"], j["ego"][:-1], int(j["ego"][-1])), dict(script=j["partner"]), j["ego_pos"], j["n"], seed, slow_seed=seed)
    return [{**{k: j[k] for k in KEY[1:]}, "episode": e, "order": i, "side": r["side"], **{k: int(r[k]) for k in COUNTS}}
            for e, (log, _) in enumerate(g) for i, r in enumerate(x for x in M.subtasks(log, 1 - j["ego_pos"]) if x["std"])]


def play():
    todo = [j for j in run.jobs("likeness") if j["partner"].startswith("near")]
    with mp.get_context("fork").Pool(12, maxtasksperchild=8) as pool:
        t = pd.DataFrame([r for rows in pool.imap_unordered(replay, todo) for r in rows])
    d = pd.read_csv("results/s3a_v2_likeness_v1.csv"); k = ["layout", "ego", "partner", "ego_pos", "episode"]
    own = d[d.partner.str.startswith("near")].set_index(k).sort_index(); s = t.groupby(k)[COUNTS].sum().reindex(own.index).fillna(0)
    assert all((s[c] == own[f"par_std_{c}_O"] + own[f"par_std_{c}_D"]).all() for c in COUNTS), "the replay differs from the formal run"
    t.sort_values(k + ["order"]).to_csv(FILE, index=False); print(len(t), "subtasks; sums identical to the formal run in all", len(own), "games")


def chunks(t, n):
    """Cut every game into consecutive pieces of n subtasks (n per map); a shorter rest is dropped."""
    k = ["layout", "ego", "partner", "ego_pos", "episode"]; t = t.sort_values(k + ["order"])
    t = t.assign(piece=t.groupby(k).cumcount() // t.layout.map(n)); g = t.groupby(k + ["piece"])
    return add_terms(g[COUNTS].sum()[g.size() == g.size().index.get_level_values(0).map(n)]).reset_index()


def main():
    seg, game = A.human_table(); nine = names(); t = pd.read_csv(FILE)
    sub = subtask_table(); n_h = sub.groupby(["layout", "trial", "pid", "seg"]).size(); n_h = n_h[n_h >= MIN_SUB].groupby("layout").median().astype(int)
    n_a = t.groupby(["layout", "partner", "ego", "ego_pos", "episode"]).size().groupby(["layout", "partner"]).median().unstack(0)
    print("standard subtasks per unit: humans (median)", n_h.to_dict()); print("   version 2, median per game:\n" + n_a.to_string())
    plain = A.agent_table(pd.read_csv("results/s3a_v2_likeness_v1.csv").query("partner.str.startswith('near')", engine="python"), nine[-1])
    small = chunks(t, n_h); b = small[small.partner == nine[-1]].groupby("layout")[["m", "LT"]].mean()
    small = A.add_metrics(small, {l: (b.m[l], b.LT[l]) for l in LAYOUTS})
    A.show("as judged: one game = one unit", A.ruler(seg, A.pick(plain, nine)))
    A.show("same games, pieces with as many subtasks as a human unit", A.ruler(seg, A.pick(small, nine)))
    print("\nquantiles 5 / 25 / 50 / 75 / 95 % (400-step units)")
    q = lambda x: " ".join(f"{v:.2f}" for v in np.nanpercentile(x, [5, 25, 50, 75, 95])) + f"  mean {np.nanmean(x):.2f}"
    for c, l in (("path", "random1"), ("path", "random3"), ("path", "unident_s"), ("efficiency", "unident_s"), ("speed", "unident_s")):
        for who, x in (("humans", seg), ("version 2", A.pick(plain, nine)), ("  pieces", A.pick(small, nine))):
            print(f"   {c:10s} {l:10s} {who:10s} {q(x[x.layout == l][c])}")
    print("\ncorrelation between speed and path (log, 400-step units): " + "; ".join(f"{l} humans {np.corrcoef(np.log(seg[seg.layout == l].speed), np.log(seg[seg.layout == l].path))[0, 1]:.2f}, version 2 {np.corrcoef(*np.log(A.pick(plain, nine).query('layout == @l')[['speed', 'path']].dropna().values.T))[0, 1]:.2f}" for l in LAYOUTS))
    # what if every map had its own speeds (S2 sets its parameter per map)? Rescaled from the games at hand, not replayed.
    per, p, out = load()["per_map"], load()["p"], []
    for l in LAYOUTS:
        for k, name in enumerate(nine):
            f = min(per[l][k], 1) / p[k]; x = plain[(plain.layout == l) & (plain.partner == name)]
            out.append(x.assign(speed=x.speed * f, efficiency=x.efficiency * f))
    A.show("forecast with each map's own nine speeds (rescaled, one game = one unit)", A.ruler(seg, pd.concat(out).assign(unit=lambda x: range(len(x)))))


if __name__ == "__main__":
    play() if sys.argv[1:] == ["play"] else main()
