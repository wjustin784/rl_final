"""s3/rl_rollout.py gives the same games as harness.run_pair. Needs the policy pool.
Run from experiments/:  python -m s3.test_rl_rollout"""
import harness as H
from pools import ego_spec, reference_pool
from s3.rl_rollout import play_net
from s3.rollout import _cached_bfs, _plain_bfs, su
from s3.steplog import EV, STAY
from s3.test_metrics import check_invariants


def main():
    n = 0
    for lay in ("random1", "random3", "unident_s"):
        ego, pool = ego_spec(lay, "fcp", 1), reference_pool(lay)
        for partner in (dict(script="normal_partner"), pool[sorted(pool)[0]], pool[sorted(pool)[1]]):
            for pos in (0, 1):
                su.bfs = _plain_bfs
                full = H.run_pair(lay, ego, partner, pos, 2, seed=5 + pos)
                su.bfs = _cached_bfs
                for row, (log, _) in zip(full, play_net(lay, ego, partner, pos, 2, 5 + pos)):
                    check_invariants(log)
                    assert row["reward"] == log.reward, (lay, partner, pos)
                    for role, p in (("ego", pos), ("partner", 1 - pos)):
                        assert all(row[f"{role}_{k}"] == (log.ev[:, p] == EV[k]).sum() for k in EV)
                        assert row[f"{role}_STAY"] == (log.act[:, p] == STAY).sum()
                    n += 1
    print(f"ok    {n} games with a network ego identical to harness.run_pair")


if __name__ == "__main__":
    main()
