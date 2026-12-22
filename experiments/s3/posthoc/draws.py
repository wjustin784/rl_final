"""Post-hoc program check: is the job draw itself 50/50 for the slow partner, and where does 0.47 come from?"""
import sys, collections; sys.path.insert(0, ".")
from s3.partners import make, SlowPartner, ONION_JOB
from s3.rollout import Safe, build, play
from s3.check import wilson
def run(name, n=60):
    raw, rec = collections.Counter(), collections.Counter()
    for lay in ("random1", "random3", "unident_s"):
        inner = SlowPartner(1.0, 1.0, 5) if name == "normal_partner" else make(name, 5)
        orig = inner._draw
        def draw(i=None, orig=orig):
            r = orig(i)
            if i is None: raw[r[0] == ONION_JOB] += 1
            return r
        inner._draw = draw
        for log, _ in play(lay, [build("normal_partner"), Safe(inner)], 777, n):
            for a, b, j in inner.decisions:
                rec[(a, b, j == ONION_JOB)] += 1
    k, N = raw[True], sum(raw.values())
    print(f"{name}: raw draws {N}, onion {k / N:.4f} {tuple(round(x, 4) for x in wilson(k, N))}; recorded when both possible: onion {rec[(True, True, True)] / (rec[(True, True, True)] + rec[(True, True, False)]):.4f} of {rec[(True, True, True)] + rec[(True, True, False)]}")
for name in ("normal_partner", "slow_onion_s3", "slow_soup_s3"):
    run(name)
