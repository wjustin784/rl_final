"""H3b: does R already contain partners as slow as weak humans? (S3_METRICS.md 4.3, appendix B 22-23)

  python -m s3.h3b results/s3a_h3b_v1.csv
"""
import argparse
import json
import zlib

import numpy as np
import pandas as pd

from s3.h3a import LAYOUTS, OUT, contrast_table, subtask_table, unit_table
from s3.partners import POOL
from s3.stats import ci
from s3.validate import agent_units

SEED, R = zlib.crc32(b"S3-h3b-boot-v1"), 10_000
SAME_WEIGHTS = {("random1", "bias10")}      # mid and final are the same file
KINDS = {"slow_onion": "log_m_O", "slow_soup": "log_m_D", "slow_both": "log_m"}


def human_rho(rng):
    u = unit_table(subtask_table())
    t = contrast_table(u, list(KINDS.values()), sorted(u.pair.unique()), rng)[0]
    for k in ("est", "lo", "hi"):
        t[k] = np.exp(t[k].astype(float))
    return t.set_index(["metric", "layout"])


def coverage(u, h, kinds):
    """Each R partner's m over the normal partner's m, against the human interval of the same map."""
    rows = []
    for lay in LAYOUTS:
        g = u[u.layout == lay].groupby("partner")[list(KINDS.values())].mean()
        for k in kinds:
            c = KINDS[k]
            rho = np.exp(g[c] - g.loc["normal_partner", c]).drop("normal_partner")
            for p, x in rho.items():
                rows.append(dict(kind=k, layout=lay, partner=p, rho=x, human=h.est[(c, lay)], human_lo=h.lo[(c, lay)], human_hi=h.hi[(c, lay)],
                                 covers=bool(x <= h.hi[(c, lay)]), covers_avg=bool(x <= h.hi[(c, "average")])))
    return pd.DataFrame(rows)


def slow_or_wrong(u, rng):
    """H3b-2 (report only): mid minus final of the three terms, averaged over the bias agents."""
    g = u.groupby(["layout", "partner"])[["log_LM", "log_e", "log_m"]].mean().reset_index()
    g[["bias", "stage"]] = g.partner.str.extract(r"(bias\d+)_(mid|final)")
    g = g.dropna(subset=["bias"])
    rows = []
    for lay in LAYOUTS:
        w = g[g.layout == lay].pivot(index="bias", columns="stage", values=["log_LM", "log_e", "log_m"])
        w = w.drop([b for l, b in SAME_WEIGHTS if l == lay])
        for c in ("log_LM", "log_e", "log_m"):
            x = (w[(c, "mid")] - w[(c, "final")]).dropna().values
            lo, hi = ci(x[rng.integers(0, len(x), (R, len(x)))].mean(1))
            rows.append(dict(layout=lay, term=c, n_bias=len(x), est=x.mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    d = pd.read_csv(a.csv)
    u = agent_units(d)
    used = {p[:-3] for p in json.loads(POOL.read_text())["S3A_slow"]}
    h = human_rho(rng)
    cov = coverage(u, h, list(KINDS))
    res = {k: {lay: dict(judged=k in used, r_covers=bool(g.covers.any()), n_covering=int(g.covers.sum()), n_na=int(g.rho.isna().sum()),
                         slowest=float(g.rho.min()), human_upper=float(g.human_hi.iloc[0]), h3b_holds=not bool(g.covers.any()))
               for lay, g in gg.groupby("layout")} for k, gg in cov.groupby("kind")}
    t = slow_or_wrong(u, rng)
    score = d.groupby(["layout", "partner"]).reward.mean().unstack(0)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 300)
    print("[human rho, all kept games]"); print(h.reset_index().round(3).to_string(index=False))
    print("\n[R partner m / normal partner m]")
    print(cov.pivot(index="partner", columns=["kind", "layout"], values="rho").round(2).to_string())
    print("\n[mid minus final, report only]"); print(t.round(3).to_string(index=False))
    print("\n[team score, sanity only]"); print(score.round(0).to_string())
    print(json.dumps(res, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    cov.to_csv(OUT / "h3b_coverage.csv", index=False); t.to_csv(OUT / "h3b_mid_final.csv", index=False)
    (OUT / "h3b.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
