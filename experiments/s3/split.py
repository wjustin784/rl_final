"""Calibration / validation split of the human pairs (S3_METRICS.md 4.1, appendix B points 2 and 9).

`python -m s3.split` (from experiments/) writes the split once. It only looks at STAY ratios and game counts, never at speed.

Two versions of the human data:
  v1.4 (default)        every game is used: split_v14.json = the first split plus the pair that had no game left
  S3_HUMAN=v13          the first version, five games left out: split.json. pool.json comes from this one.
"""
import json
import os
import random
import zlib
from pathlib import Path

import numpy as np

from s3.replay import MAP, games, load_hh

HERE = Path(__file__).parent
V13 = os.environ.get("S3_HUMAN") == "v13"
SPLIT_V13 = HERE / "split.json"
SPLIT = SPLIT_V13 if V13 else HERE / "split_v14.json"
STAY_MAX = 0.9
EXPECTED_EXCLUDED = {("coordination_ring", 47), ("random3", 33), ("random3", 48), ("random3", 73),
                     ("asymmetric_advantages", 31)}  # one player above STAY_MAX; left out in v1.3 only
EXCLUDED = EXPECTED_EXCLUDED if V13 else frozenset()
SEED_TEXT = b"S3-split-v1"


def stay_ratios(hh):
    """[(layout_name, trial, (pid0, pid1), (stay0, stay1))] for every human-human game."""
    out = []
    for lname, trial, d in games(hh):
        ja = [json.loads(a.replace("'", '"')) for a in d.joint_action]
        out.append((lname, trial, (int(d.player_0_id.iloc[0]), int(d.player_1_id.iloc[0])),
                    tuple(float(np.mean([a[i] == [0, 0] for a in ja])) for i in (0, 1))))
    return out


def kept_games(rows):
    ex = {(l, t) for l, t, _, r in rows if max(r) > STAY_MAX}
    if ex != EXPECTED_EXCLUDED:
        raise SystemExit(f"exclusion list differs from the spec: {sorted(ex ^ EXPECTED_EXCLUDED)}")
    return [r for r in rows if (r[0], r[1]) not in ex]


def draw(kept):
    """First shuffle whose calibration / validation game counts differ by at most 1 on every map."""
    pairs = sorted({tuple(sorted(p)) for _, _, p, _ in kept})
    rng, tries = random.Random(zlib.crc32(SEED_TEXT)), 0
    half = len(pairs) // 2
    while True:
        tries += 1
        order = list(pairs)
        rng.shuffle(order)
        cal = set(order[:half])
        n = {l: [0, 0] for l in MAP}
        for l, _, p, _ in kept:
            n[l][tuple(sorted(p)) not in cal] += 1
        if all(abs(a - b) <= 1 for a, b in n.values()):
            return sorted(cal), sorted(set(pairs) - cal), n, tries


def extend(rows):
    """v1.4: keep the first split as it is and put every pair it did not contain into the calibration half."""
    old = json.loads(SPLIT_V13.read_text())
    val = sorted(map(tuple, old["validation"]))
    cal = sorted({tuple(sorted(p)) for _, _, p, _ in rows} - set(val))
    n = {l: [sum(r[0] == l and (tuple(sorted(r[2])) in val) == v for r in rows) for v in (False, True)] for l in MAP}
    return cal, val, n, [p for p in cal if list(p) not in old["calibration"]]


def load_split():
    d = json.loads(SPLIT.read_text())
    return {tuple(p) for p in d["calibration"]}, {tuple(p) for p in d["validation"]}


def main():
    rows = stay_ratios(load_hh(MAP))
    kept = kept_games(rows)
    if V13:
        cal, val, n, tries = draw(kept)
        d = dict(seed=f"crc32({SEED_TEXT.decode()}) = {zlib.crc32(SEED_TEXT)}", tries=tries)
    else:
        cal, val, n, new = extend(rows)
        d = dict(source="split.json, not drawn again", added_to_calibration=new)
    d.update(excluded=sorted(map(list, EXCLUDED)), calibration=cal, validation=val,
             kept_games={MAP[l]: dict(calibration=a, validation=b) for l, (a, b) in n.items()})
    print(json.dumps(d, indent=1))
    if SPLIT.exists():
        same = json.loads(SPLIT.read_text()) == json.loads(json.dumps(d))
        print(SPLIT.name, "already exists;", "identical" if same else "DIFFERENT, not overwritten")
    else:
        SPLIT.write_text(json.dumps(d, indent=1) + "\n")
        print("wrote", SPLIT)


if __name__ == "__main__":
    main()
