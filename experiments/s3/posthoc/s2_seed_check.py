"""Can our local code reproduce S2's published R games, seed for seed?"""
import sys, multiprocessing as mp; sys.path.insert(0, ".")
import pandas as pd
def one(x):
    import harness as H
    from pools import ego_spec, reference_pool
    try:
        r = H.run_pair(x["layout"], ego_spec(x["layout"], x["method"], int(x["ego_seed"])), reference_pool(x["layout"])[x["member"]], int(x["ego_pos"]), 1, seed=int(x["episode_seed"]))[0]
        return {**x, "ours": float(r["reward"])}
    except Exception as e:
        return {**x, "ours": None, "err": repr(e)[:150]}
if __name__ == "__main__":
    d = pd.read_csv("/tmp/claude-1000/s/861439064215/scratchpad/s2ref/step4_20261214_ranking_episodes.csv")
    print("R members:", sorted(d[d.pool == "R"].member.unique())[:4], "... | Stochastic:", d[d.pool == "Stochastic"].member.unique()[:3], "| S5:", d[d.pool == "S5"].member.unique()[:3])
    p = d[(d.pool == "R") & (d.method != "traj")].groupby(["layout", "method"]).sample(3, random_state=0)
    with mp.get_context("fork").Pool(10) as pool: r = pd.DataFrame(pool.map(one, p.to_dict("records")))
    if "err" in r: print(r[r.ours.isna()].err.value_counts().head(3))
    ok = r.dropna(subset=["ours"]); print(len(ok), "games rerun; identical score:", int((ok.ours == ok.reward).sum())); print(ok.assign(same=ok.ours == ok.reward).groupby("method").same.agg(["sum", "size"]).T.to_string())
    print(ok[["layout", "method", "member", "ego_pos", "episode_seed", "reward", "ours"]].head(8).to_string(index=False))
