import glob, sys, os, numpy as np, pandas as pd
def load(d):
    x = []
    for f in glob.glob(d + "/*.npz"):
        a = np.load(f); l, p, m, s, part = os.path.basename(f)[:-4].split("-")
        x.append(pd.DataFrame(dict(layout=l, pool=p, method=m, seed=int(s), part=int(part), partner=a["partner"], seat=a["seat"], cond=a["cond"], rep=a["rep"], score=a["score"])))
    return pd.concat(x, ignore_index=True)
if __name__ == "__main__":
    d = load(sys.argv[1]); print(len(d), "games")
    g = d.groupby(["pool", "layout", "method", "cond"]).score.mean().unstack()[["own", "same", "other", "wipe", "ghost"]]
    g["same-other"] = g.same - g.other; g["own-same"] = g.own - g.same; g["own-wipe"] = g.own - g.wipe; g["own-ghost"] = g.own - g.ghost
    print(g.round(1).to_string())
    p = d.groupby(["pool", "layout", "method", "seed", "cond"]).score.mean().unstack().dropna(); x = p.same - p.other
    print("same-other %.2f  se over egos %.2f  n=%d" % (x.mean(), x.std() / np.sqrt(len(x)), len(x)))
