"""RQ2 detail: method x individual scripted partner (mean team reward), per layout."""
import sys, pandas as pd
df = pd.read_csv(sys.argv[1])
order = ["sp", "e3t", "fcp", "mep", "hsp", "cole"]
bots = ["place_onion_in_pot", "bot_p0.9", "bot_p0.5", "bot_p0.1", "deliver_soup",
        "bot_p0.5_eps0.1", "bot_p0.5_eps0.2", "bot_p0.5_eps0.4", "role_switch_onion2deliver", "role_switch_deliver2onion",
        "bot_switch_0.1to0.9", "bot_switch_0.9to0.1"]
d = df[df.partner_id.isin(bots)].drop_duplicates(["layout", "ego_method", "ego_seed", "partner_id", "ego_pos", "episode"])
t = d.pivot_table(index=["layout", "ego_method"], columns="partner_id", values="reward", aggfunc="mean")[bots]
t = t.reindex([(L, m) for L in sorted(d.layout.unique()) for m in order])
t.round(0).to_csv("results/analysis/per_bot.csv")
pd.set_option("display.width", 250)
print(t.round(0).to_string())
