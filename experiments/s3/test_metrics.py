"""Checks for s3/steplog.py, s3/replay.py and s3/metrics.py. No speed result (m, L/T, rho) is printed.

Run from experiments/:  python -m s3.test_metrics
"""
import itertools
import random
import sys

import numpy as np

from s3 import metrics as M
from s3.steplog import DIRS, EV, INTERACT, STAY, Recorder
from zsceval.envs.overcooked.overcooked_ai_py.mdp.actions import Action
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld, PlayerState
from zsceval.envs.overcooked.overcooked_ai_py.planning.planners import MotionPlanner

LAYOUTS = ("random1", "random3", "unident_s")
CHAR = {"^": (0, -1), "v": (0, 1), ">": (1, 0), "<": (-1, 0), ".": Action.STAY, "i": Action.INTERACT}


def play(layout, starts, scripts):
    """Run two action strings in the real MDP. starts = [((x, y), direction char), ...]"""
    mdp = OvercookedGridworld.from_layout_name(layout)
    st = mdp.get_standard_start_state()
    st.players = tuple(PlayerState(p, CHAR[c]) for p, c in starts)
    n = max(map(len, scripts))
    scripts = [s.ljust(n, ".") for s in scripts]
    rec, idle_moves = Recorder(layout, mdp), [0, 0]
    rec.state(st)
    for joint in zip(*scripts):
        joint = tuple(CHAR[c] for c in joint)
        st, info = mdp.get_state_transition(st, joint)
        rec.step(joint, info["shaped_info_by_agent"])
        rec.state(st)
        for i in (0, 1):
            idle_moves[i] += info["shaped_info_by_agent"][i]["IDLE_MOVEMENT"]
    log = rec.finish()
    log.idle_moves = idle_moves
    return log


# ---------------------------------------------------------------- shortest paths
def test_distance_table_matches_planner():
    for name in LAYOUTS:
        mdp = OvercookedGridworld.from_layout_name(name)
        mp, lay, n = MotionPlanner(mdp), M.get_layout(name), 0
        for a, b in itertools.product(mdp.get_valid_player_positions_and_orientations(), repeat=2):
            if not mp.is_valid_motion_goal(b):
                continue
            na, nb = (a[0], DIRS.index(a[1])), (b[0], DIRS.index(b[1]))
            if mp.is_valid_motion_start_goal_pair(a, b):
                assert lay.dist(na, nb) == mp.get_gridworld_distance(a, b), (name, a, b)
                n += 1
            else:
                assert nb not in lay.dist_from(na), (name, a, b)
        print(f"      {name}: {n} start-goal pairs identical to the ZSC-Eval planner")


# ---------------------------------------------------------------- hand-made games
def test_hand_made_game():
    # random1:  XXXPX / X   P / D X X / O   X / XOSXX. Player 0 works, player 1 stands at (3, 3) facing S.
    grid = ["".join(r) for r in OvercookedGridworld.from_layout_name("random1").terrain_mtx]
    assert grid == ["XXXPX", "X   P", "D X X", "O   X", "XOSXX"], grid
    # from (1, 3) facing W (the onion box): take an onion, wait 2, walk up (4 moves: 1,2 / 1,1 / 2,1 / 3,1),
    # bump nothing, face E = pot, place. 1 wasted INTERACT on the pot tile with empty hands afterwards.
    s0 = "i" + ".." + "^^>>" + "i" + "i"
    log = play("random1", [((1, 3), "<"), ((3, 3), "v")], [s0, ""])
    subs = M.subtasks(log, 0)
    assert len(subs) == 1 and subs[0]["std"] and subs[0]["side"] == "O" and subs[0]["num"] == 1
    r = subs[0]
    # pickup (1) + 4 moves + place (1) = 6 = L, plus 2 idle
    assert (r["T"], r["M"], r["L"], r["W_stay"]) == (8, 6, 6, 2), r
    inv = M.invalid_interacts(log, 0)
    assert inv == dict(n_int=3, repress=1, early=0, other=0), inv  # same tile, 1 step after the placement
    side = M.side_labels(log, 0)
    assert "".join(side) == "O" * 8 + "U", side


def test_examples_of_L():
    # The examples used when L was explained: start cell after the previous subtask -> L.
    lay = M.get_layout("random1")
    E, N, S, W = (DIRS.index(CHAR[c]) for c in ">^v<")

    def L(start, *nodes):
        seq = [start, *nodes]
        return sum(lay.dist(a, b) for a, b in zip(seq, seq[1:])) + len(nodes)

    pots = [((3, 1), N), ((3, 1), E)]
    boxes = [((1, 3), W), ((1, 3), S)]
    assert {L(((3, 1), E), b, p) for b in boxes for p in pots} == {10}
    assert {b: min(L(((2, 3), S), b, p) for p in pots) for b in boxes} == {((1, 3), W): 7, ((1, 3), S): 8}
    assert min(L(((3, 1), E), ((1, 1 + 1), W), p, ((2, 3), S)) for p in pots) == 14


def test_idle_classes():
    # Player 0 walks into player 1, who stands still at (2, 1); then waits; then bumps a counter.
    log = play("random1", [((1, 1), ">"), ((2, 1), "v")], [">" + ".." + "^^" + ".", ""])
    lab = M.label_steps(log, 0)
    #   >  blocked, same facing -> collision; two STAY after it -> collision (teammate also in front)
    #   ^  turn (effective); ^ again = bump (other idle: wall); '.' -> last non-STAY was a wall bump -> other
    assert list(lab["cls"]) == [M.W_COLL, M.W_COLL, M.W_COLL, M.EFF, M.W_WALL, M.W_STAY], lab["cls"]
    assert list(lab["blocked"]) == [True] + [False] * 5
    # A blocked move that turns is effective, and the STAY after it is collision waiting even when the
    # teammate has left and the player faces an empty floor cell.
    log = play("random1", [((1, 1), "^"), ((2, 1), ">")], [">..", ".>."])
    lab = M.label_steps(log, 0)
    assert list(lab["cls"]) == [M.EFF, M.W_COLL, M.W_COLL], lab["cls"]
    assert lab["blocked"][0]


def test_pot_waiting():
    # Player 1 fills the pot at (3, 0) from (3, 1); needs three round trips to the onion box.
    trip = "i" + "^^>>^" + "i" + "<<vv<"          # take, walk, face N, place, walk back, face W
    trip = trip.replace("vv<", "vv<")
    log = play("random1", [((2, 3), "v"), ((1, 3), "<")], ["", trip * 2 + "i^^>>^i" + "." * 25])
    assert (log.pot[-1, :, 0] == 3).any()
    lab = M.label_steps(log, 1)
    k = int(np.nonzero(log.ev[:, 1] == EV["PLACEMENT_IN_POT"])[0][2])  # third onion starts the cooking
    # the soup gains one cooking step in the same transition, so 19 waiting steps are left with cook < 20
    assert list(lab["cls"][k + 1:]) == [M.W_POT] * 19 + [M.W_STAY] * 6, lab["cls"][k + 1:]


def test_pauses_and_detours():
    log = play("random1", [((1, 1), ">"), ((3, 3), "v")], ["....." + "v" + "...." + "^" + "......", ""])
    assert M.pauses(log, 0) == [(5, 4), (6, 16)], M.pauses(log, 0)
    log = play("random1", [((1, 1), ">"), ((2, 1), "v")], [">" + "." + "v" + "^" + ">" + "...", ""])
    d = M.detours(log, 0, M.label_steps(log, 0))
    assert d == dict(blocked=2, detour=1), d


def test_handover():
    # random1: player 0 puts an onion on the counter at (2, 2), player 1 takes it from the other side.
    log = play("random1", [((1, 3), "<"), ((2, 1), "v")], ["i" + ">" + "^" + "i", "....i"])
    h = M.handovers(log)
    assert h[0]["onion"] == 1 and h[1]["onion"] == 0, h
    subs = M.subtasks(log, 0)
    assert len(subs) == 1 and not subs[0]["std"] and subs[0]["num"] == 0 and np.isnan(subs[0]["L"])


# ---------------------------------------------------------------- invariants
def check_invariants(log):
    lay = M.get_layout(log.layout)
    for i in (0, 1):
        lab = M.label_steps(log, i, lay)
        subs = M.subtasks(log, i, lab, lay)
        assert len(lab["cls"]) == log.T
        # an INTERACT counts as effective exactly when it changes what the player holds
        assert ((log.held[1:, i] != log.held[:-1, i]) == (log.ev[:, i] != 0)).all()
        assert not ((log.ev[:, i] != 0) & (log.act[:, i] != INTERACT)).any()
        # side labels, recomputed forwards from the definition
        for t in range(log.T):
            h = log.held[t, i]
            if h:
                want = "O" if h == 1 else "D"
            else:
                want = next((M.PICKUPS[int(e)] for e in log.ev[t:, i] if int(e) in M.PICKUPS), "U")
            assert lab["side"][t] == want
        prev = -1
        for r in subs:
            assert r["t0"] == prev + 1
            prev = r["t1"]
            assert log.held[r["t0"], i] == 0 and log.held[r["t1"], i] != 0 and log.held[r["t1"] + 1, i] == 0
            assert set(lab["side"][r["t0"]:r["t1"] + 1]) == {r["side"]}
            other = r["W_stay"] + r["W_wall"] + r["W_int"]
            assert r["T"] == r["M"] + r["W_pot"] + r["W_coll"] + other
            if r["std"]:
                assert r["M"] >= r["L"] >= 2, r
                x = M.terms(r["L"], r["M"], r["T"], r["W_pot"], r["W_coll"], other)
                assert abs(x["LT"] - x["LM"] * x["e"] * x["m"]) < 1e-12
        assert not np.isin(log.ev[prev + 1:, i], list(M.EMPTYING)).any()
        # T_x = N_x * d_x, so the split of M3 into choice and duration is exact
        c = M.side_counts(log, i, lab["side"])
        assert c["T_O"] + c["T_D"] + c["T_U"] == log.T
        for x in "OD":
            assert c[f"N_{x}"] == sum(r["side"] == x for r in subs)
    return True


def test_invariants_random_play():
    rng = random.Random(0)
    for name in LAYOUTS:
        mdp = OvercookedGridworld.from_layout_name(name)
        for _ in range(6):
            # random actions with many INTERACTs give blocked moves, counters and odd subtasks
            st = mdp.get_standard_start_state()
            rec, idle = Recorder(name, mdp), [0, 0]
            rec.state(st)
            for _ in range(800):
                joint = tuple(rng.choice(Action.ALL_ACTIONS + [Action.INTERACT] * 2) for _ in range(2))
                st, info = mdp.get_state_transition(st, joint)
                rec.step(joint, info["shaped_info_by_agent"])
                rec.state(st)
                for i in (0, 1):
                    idle[i] += info["shaped_info_by_agent"][i]["IDLE_MOVEMENT"]
            log = rec.finish()
            check_invariants(log)
            for i in (0, 1):
                cls = M.label_steps(log, i)["cls"]
                assert ((log.act[:, i] < 4) & (cls != M.EFF)).sum() == idle[i]


def test_human_games():
    from s3.replay import load_games
    games = load_games()
    tot = dict(nonstay=0, wall=0, blocked_idle=0, n_int=0, int_idle=0, repress=0, early=0, std=0, other=0)
    passes, seg_o, seg_d = {}, [], []
    for meta, log in games:
        check_invariants(log)
        h = M.handovers(log)
        passes[(meta["layout"], meta["trial"])] = h[0]["onion"] + h[1]["onion"]
        for i in (0, 1):
            lab = M.label_steps(log, i)
            a = log.act[:, i]
            mv = a < 4
            tot["nonstay"] += int((a != STAY).sum())
            tot["blocked_idle"] += int((lab["blocked"] & (lab["cls"] != M.EFF)).sum())
            tot["wall"] += int((mv & ~lab["blocked"] & (lab["cls"] != M.EFF)).sum())
            inv = M.invalid_interacts(log, i)
            tot["n_int"] += inv["n_int"]; tot["repress"] += inv["repress"]; tot["early"] += inv["early"]
            tot["int_idle"] += inv["repress"] + inv["early"] + inv["other"]
            assert inv["n_int"] == (a == INTERACT).sum()
            subs = M.subtasks(log, i)
            tot["std"] += sum(r["std"] for r in subs); tot["other"] += sum(not r["std"] for r in subs)
            for s in range(M.n_segments(log.T)):
                k = [r for r in subs if r["seg"] == s]
                if k:
                    seg_o.append(sum(r["std"] and r["side"] == "O" for r in k))
                    seg_d.append(sum(r["std"] and r["side"] == "D" for r in k))
    print("      totals over 55 games:", tot)
    print(f"      segments with a subtask: {len(seg_o)}, standard per segment O {np.mean(seg_o):.1f}, D {np.mean(seg_d):.1f}")
    print("      onion handovers:", {k: v for k, v in passes.items() if v})


def main():
    fns = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    bad = 0
    for n, f in fns:
        try:
            f()
            print("ok   ", n)
        except Exception as e:  # noqa: BLE001
            import traceback
            bad += 1
            print("FAIL ", n, repr(e))
            traceback.print_exc()
    print(f"{len(fns) - bad}/{len(fns)} passed")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
