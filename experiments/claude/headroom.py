"""Headroom of a partner pool from a cross-play matrix, with selection and evaluation on different games."""
import sys, numpy as np

def headroom(m, n_boot=0, seed=0, splits=20):
    """m: candidates x partners x games. Pick best policies on half of the games, score them on the other half.
    returns (know partner, one policy for all, difference), averaged over random halves"""
    rng = np.random.default_rng(seed); out = []
    A, B, G = m.shape
    for _ in range(splits):
        g = rng.permutation(G); a, b = m[:, :, g[:G // 2]].mean(2), m[:, :, g[G // 2:]].mean(2)
        for x, y in ((a, b), (b, a)):
            know = y[x.argmax(0), np.arange(B)].mean(); one = y[x.mean(1).argmax()].mean()
            out.append((know, one, know - one))
    return np.mean(out, 0)

if __name__ == "__main__":
    import os, sim
    for l in sim.LAYOUTS:
        f = f"results/payoff/{l}-R-screen.npz"
        if not os.path.exists(f): continue
        d = np.load(f); m = d["m"]; A, B = m.shape[:2]; m = m.reshape(A, B, -1); c = d["cands"]
        egos = np.array([x[:-1] in sim.METHODS for x in c])
        for name, sel in (("35 egos", egos), ("all candidates", np.ones(A, bool))):
            k, o, h = headroom(m[sel]); print(l, name, "know %.1f one %.1f headroom %.1f (%.0f%%)" % (k, o, h, 100 * h / o))
        mm = m.mean(2); print("  best ego overall:", [(c[i], round(mm[i].mean(), 1)) for i in np.argsort(-mm.mean(1))[:5]])
        for b in range(B):
            i = np.argsort(-mm[:, b])[:3]; ie = np.flatnonzero(egos)[mm[egos, b].argmax()]
            print("  ", d["parts"][b], "best ego", c[ie], round(mm[ie, b]), " best any", [(c[j], round(mm[j, b])) for j in i], " mean ego", round(mm[egos, b].mean()))
