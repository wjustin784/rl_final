"""Post-hoc robustness check, report only (added 2026-12-15, after the H3a result was seen).

The pre-registered test groups players by overall L/T, and onion subtasks are about three times as common
as dish subtasks, so the grouping leans towards the onion side. Does the "onion side is slower" result (A1)
survive when both sides weigh the same in the grouping?

Run from experiments/:  python -m s3.h3a_grouping
"""
import json

import numpy as np
import pandas as pd

from s3.h3a import COUNTS, LAYOUTS, MIN_SUB, OUT, SEED, add_terms, contrast_table, subtask_table, summary, unit_table
from s3.split import load_split

KEY = ["layout", "trial", "pair", "pid"]


def side_lt(sub, parity):
    """log L/T of each side from odd (1) or even (0) subtasks; NaN when the side has fewer than MIN_SUB in the game."""
    out = {}
    for x in "OD":
        s = sub[sub.side == x]
        ok = s.groupby(KEY).size() >= MIN_SUB
        v = add_terms(s[s.num % 2 == parity].groupby(KEY)[COUNTS].sum())
        out[x] = v.log_LT.where(ok.reindex(v.index, fill_value=False))
    return pd.DataFrame(out)


def main():
    sub, (cal, _) = subtask_table(), load_split()
    u = unit_table(sub).set_index(KEY)
    odd = side_lt(sub, 1).reindex(u.index)
    z = odd.groupby("layout").transform(lambda x: (x - x.mean()) / x.std())
    groupings = {"overall L/T (pre-registered)": u.group_LT, "both sides weigh the same": z.mean(axis=1, skipna=False),
                 "onion side only": odd.O, "dish side only": odd.D}
    rows = []
    for name, g in groupings.items():
        v = u.assign(group_LT=g).reset_index()
        v = v[v.group_LT.notna()]
        for which, pairs in (("calibration", cal), ("all", set(v.pair))):
            w = v[v.pair.isin(pairs)].reset_index(drop=True)
            _, one, bs = contrast_table(w, ["log_m_O", "log_m_D"], sorted(pairs), np.random.default_rng(SEED))
            o, d = summary(one["log_m_O"], bs["log_m_O"]), summary(one["log_m_D"], bs["log_m_D"])
            gap = summary(one["log_m_D"] - one["log_m_O"], bs["log_m_D"] - bs["log_m_O"])
            rows.append(dict(grouping=name, data=which, units=len(w), O=o["est"], O_lo=o["lo"], O_hi=o["hi"], D=d["est"], D_lo=d["lo"], D_hi=d["hi"],
                             gap=gap["est"], gap_lo=gap["lo"], gap_hi=gap["hi"],
                             A1="O" if o["hi"] < 0 and gap["lo"] > 0 else "D" if d["hi"] < 0 and gap["hi"] < 0 else "-",
                             A2=bool(o["hi"] < 0 and d["hi"] < 0)))
    t = pd.DataFrame(rows)
    # how far do the two sides agree across players? (within-map z-scores, all standard subtasks)
    m = {}
    for x in "OD":
        s = sub[sub.side == x].groupby(KEY)
        m[x] = add_terms(s[COUNTS].sum()).log_m.where(s.size() >= MIN_SUB)
    m = pd.DataFrame(m).dropna()
    zz = m.groupby("layout").transform(lambda x: (x - x.mean()) / x.std())
    sd = m.groupby("layout").std()
    res = dict(correlation_O_D=float(zz.O.corr(zz.D)), units=len(m), sd_log_m={k: {x: float(sd.loc[k, x]) for x in "OD"} for k in LAYOUTS})
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(t.round(3).to_string(index=False)); print(json.dumps(res, indent=1))
    t.to_csv(OUT / "h3a_grouping_posthoc.csv", index=False)
    (OUT / "h3a_grouping_posthoc.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
