"""Post-hoc, report only: the same H3c items, judged on a subset of the partner types. Does not replace the pre-set verdict."""
import pandas as pd
t = pd.read_csv("results/analysis/s3a/h3c_s3a_h3c_v1.csv"); t = t[t.ok.notna()]
t["ok"] = t.ok.astype(str) == "True"
def keep(kinds, with_3a):
    def f(r):
        if r["item"] in ("P1", "P2"):
            return r["item"] == "P2" or any(k in r["name"] for k in kinds) or "x normal_partner" in r["name"]
        used = [k for k in ("slow_soup", "slow_onion", "slow_both") if k in r["name"]]
        if r["item"] == "3a":
            return with_3a
        return all(k in kinds for k in used)
    return f
for title, kinds, w3 in (("pre-set: all three types", ("slow_soup", "slow_onion", "slow_both"), True),
                         ("pool types only (onion + both), 3a kept", ("slow_onion", "slow_both"), True),
                         ("pool types only (onion + both), 3a dropped", ("slow_onion", "slow_both"), False),
                         ("slow_both only", ("slow_both",), False)):
    print(f"\n== {title}")
    for lay in ("random1", "random3", "unident_s"):
        g = t[t.layout == lay]; g = g[g.apply(keep(kinds, w3), axis=1)]
        bad = g[~g.ok]
        print(f"  {lay}: {'PASS' if bad.empty else 'fail'} ({len(g)} judged items, {len(bad)} failed)", "; ".join(f"[{r['item']}] {r['name']} {r['est']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]" for _, r in bad.head(6).iterrows()))
