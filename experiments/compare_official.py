"""Go/no-go: compare our R-pool rewards with ZSC-Eval's published eval JSONs."""
import json, sys, pandas as pd, numpy as np
RES = "external/ZSC-Eval/zsceval/scripts/overcooked/eval/results"
OFF = {"fcp": "fcp/eval-fcp-S2-s36-{s}.json", "mep": "mep/eval-mep-S2-s36-{s}.json",
       "hsp": "hsp/eval-hsp-S2-s36-{s}.json", "cole": "cole/eval-cole-S2-s75-{s}.json",
       "sp": "sp/eval-sp-{s}.json", "e3t": "e3t/eval-e3t-{s}.json"}
df = pd.read_csv(sys.argv[1]); df = df[df.pool == "R"]
rows = []
for (L, m, s), g in df.groupby(["layout", "ego_method", "ego_seed"]):
    try:
        off = json.load(open(f"{RES}/{L}/" + OFF[m].format(s=s)))
    except FileNotFoundError:
        continue
    for pid, gp in g.groupby("partner_id"):
        k = f"either-{pid}-eval_ep_sparse_r"
        if k in off:
            rows.append(dict(layout=L, method=m, seed=s, partner=pid, ours=gp.reward.mean(), official=off[k]))
r = pd.DataFrame(rows)
summ = r.groupby(["layout", "method", "seed"])[["ours", "official"]].mean()
summ["rel_diff_%"] = 100 * (summ.ours - summ.official) / summ.official
print(summ.round(1).to_string())
print("partner-level corr:", round(np.corrcoef(r.ours, r.official)[0, 1], 3), " n =", len(r))
