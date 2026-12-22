"""Checks before the lock. Uses pilot games and people only; no formal run of version 3 is read.

  python -W ignore -m s3.v3.test_v3
"""
import json, random
import numpy as np, pandas as pd
from s3 import h3c as V1, test_h3c
from s3.h3a import LAYOUTS
from s3.rollout import Safe, build, play
from s3.v2 import rhythm as PILOT
from s3.v2.partners import make as make_v2
from s3.v2.test_partners import games, same
from s3.v2.validate import ruler
from s3.v3 import h3c, partners as P, validate as A


def test_rhythm_file():
    """Same recordings, in the same order, as the pilot; sorted from slow to fast; every player-game once; built again from the human games it is identical."""
    old = json.loads(PILOT.FILE.read_text())["ninths"]
    for l in LAYOUTS:
        assert [[x["moves"] for x in g] for g in P.PEOPLE[l]] == old[l]
        s = [x["moves"].count("1") / len(x["moves"]) for g in P.PEOPLE[l] for x in g]; assert s == sorted(s)
        who = [(x["trial"], x["pid"]) for g in P.PEOPLE[l] for x in g]; assert len(set(who)) == len(who) and all(x["pid"] in x["pair"] for g in P.PEOPLE[l] for x in g)
    assert P.build() == json.loads(P.FILE.read_text())


def test_same_games_as_the_pilot():
    for l in LAYOUTS:
        for pos in (0, 1):
            for k in (1, 5, 9):
                assert same(games(P.make(f"rhy_{k}", 5), l, pos, 21, 4), games(PILOT.make(f"rhy_{k}", 5), l, pos, 21, 4)), (l, pos, k)


def test_only_the_timing_changed():
    """If the copied person never stood still, the partner plays exactly the games of version 2's partner with p = 1."""
    keep = P.PEOPLE.copy()
    try:
        for l in LAYOUTS:
            P.PEOPLE[l] = [[dict(moves="1" * 50)]] * 9
            for pos in (0, 1):
                assert same(games(P.make("rhy_4", 5), l, pos, 33), games(make_v2("near_1000", 5), l, pos, 33))
    finally:
        P.PEOPLE.update(keep)


def test_acts_exactly_when_the_person_did():
    for l in LAYOUTS:
        for k in (1, 6):
            p = P.make(f"rhy_{k}", 8); seen = set()
            for log, _ in play(l, [build("normal_partner"), Safe(p)], 41, 12):
                m = P.PEOPLE[l][k - 1][p.rhythm.copied]["moves"]; seen.add(p.rhythm.copied)
                assert [bool(a) for a in log.acted[:, 1]] == [m[(p.rhythm.start + 1 + t) % len(m)] == "1" for t in range(log.T)]
            assert len(seen) > 1


def test_recorded_person_in_the_run():
    """The runner writes down the recording and the step it starts from, also next to a network ego."""
    from s3.v3.run import work
    rows = work(dict(stage="test", layout="random1", ego="sp1", partner="rhy_2", ego_pos=0, n=2)); assert len(rows) == 2
    for r in rows:
        m = P.PEOPLE["random1"][1][r["par_copied"]]["moves"]; assert r["par_acted"] == sum(m[(r["par_start"] + 1 + t) % len(m)] == "1" for t in range(400))
    r = work(dict(stage="v3_h3c", layout="random1", ego="deliver_soup", partner="rhy_9", ego_pos=1, n=1))[0]; assert r["par_copied"] >= 0


def pilot():
    """The pilot's games with the copied person, recovered from the seed (the pilot did not write it down)."""
    from s3.games import KEY
    import zlib
    d = pd.read_csv("results/s3a_closer_pilot_v1.csv"); d = d[d.partner.str.startswith("rhy")].reset_index(drop=True); d["par_copied"] = -1
    for key, g in d.groupby(KEY, sort=False):
        own = P.PEOPLE[key[1]][int(key[3][4:]) - 1]; r = random.Random(zlib.crc32("|".join(map(str, key)).encode()) % 2 ** 31)
        for i in g.sort_values("episode").index: d.loc[i, "par_copied"] = j = r.randrange(len(own)); r.randrange(len(own[j]["moves"]))
    return d


def test_both_parts_give_the_pilot_numbers():
    h, h_own, _ = A.people(); t = A.games(pilot())
    r = ruler(h, t, A.METRICS).ratio; assert np.abs(r - [.37, .42, .39, .51, .59, .42, .49, .62, .53]).max() < .03, r.round(2).tolist()      # random subsamples
    x = A.heldout(h, t, seed=__import__("zlib").crc32(b"rhythm-crossval")).set_index(["metric", "layout"])     # the pilot's splits
    assert np.allclose(x.distance.round(3), [.032, .032, .033, .021, .027, .014, .028, .030, .032]), x.distance.round(3).tolist()
    assert round(x["inside: partners"].mean(), 2) == .94 and (x["inside: people"] - .95).abs().max() < .01


def test_known_answers():
    """People as their own partners pass A2; people whose effective steps take 30% longer fail on speed and efficiency and only there."""
    h, _, _ = A.people(); me = h.assign(person=list(zip(h.trial, h.pid)), partner="x", unit=np.arange(len(h)))
    r = A.heldout(h, me, splits=300); assert r.ok.all() and r.ratio.max() < .75, r
    slow = me.assign(speed=me.speed * .7, efficiency=me.efficiency * .7)
    for x in (A.heldout(h, slow, splits=300), ruler(h, slow, A.METRICS)):
        k = x.groupby("metric").ok.sum(); assert k["speed"] == 0 and k["efficiency"] == 0 and k["path"] == 3, k


def test_judgement_b():
    """The pilot's numbers come out again, and made-up games with and without covering get the right verdict."""
    d = pd.read_csv("results/s3a_closer_h3c_v1.csv"); out = h3c.judge(d[d.partner.isin(h3c.AS_V1)], np.random.default_rng(1)); assert all(v["pass"] for _, v in out.values())
    est = lambda l: out[l][0][out[l][0].item == "2"].est.round(3).tolist(); assert est("random1") == [.173, .217, .292] and est("random3") == [.102, .137, .185] and est("unident_s") == [.150, .218, .285], [est(l) for l in LAYOUTS]
    back = {v: k for k, v in h3c.AS_V1.items()}
    for cover in (True, False):
        f = test_h3c.fake(np.random.default_rng(0), cover=cover); f = f[f.partner.isin(back)]; f = pd.concat([f.assign(partner=f.partner.map(back), layout=l) for l in LAYOUTS], ignore_index=True)
        assert all(v["pass"] == cover for _, v in h3c.judge(f, np.random.default_rng(1)).values())
    assert V1.LEVELS == ("_s1", "_s2", "_s3") and h3c.AS_V1["rhy_1"] == "slow_both_s3"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f) and k != "test_h3c":
            f(); print("ok", k, flush=True)
