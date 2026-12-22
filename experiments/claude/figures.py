"""Figures of the report (PNG), drawn from results/tables only. python figures.py"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
import sim
TAB = os.path.join(sim.HERE, "results", "tables"); OUT = os.path.join(sim.HERE, "..", "..", "docs", "claude", "fig"); os.makedirs(OUT, exist_ok=True)
INK, GREY, MID, RED, TEAL = "#1F2933", "#5F6B76", "#A9B3BC", "#C8402B", "#1F7A74"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GREY, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": INK, "ytick.color": GREY})
tab = lambda f: pd.read_csv(f"{TAB}/{f}.csv")
val = lambda t, **k: t.loc[(t[list(k)] == pd.Series(k)).all(axis=1)].iloc[0][["mean", "lo", "hi"]].astype(float).tolist()


def bars(ax, labels, v, colors, title, fmt="{:.0f}", pad=.03):
    m = [a[0] for a in v]; ax.bar(range(len(v)), m, color=colors, width=.6, zorder=2); ax.errorbar(range(len(v)), m, yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt="none", ecolor=INK, capsize=3, lw=1.2, zorder=3)
    top = max(a[2] for a in v); ax.set_ylim(min(0, min(a[1] for a in v) * 1.2), top * 1.18); ax.axhline(0, color=GREY, lw=.8); ax.set_yticks([]); ax.tick_params(axis="x", length=0); ax.set_xticks(range(len(v)), labels); ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    for i, a in enumerate(v): ax.text(i, max(a[2], 0) + top * pad, (("{:.1f}" if 0 < abs(a[0]) < 10 else fmt).format(a[0])).replace("-", "−"), ha="center", fontsize=13, fontweight="bold", color=colors[i] if colors[i] in (RED, TEAL) else INK)


def save(f, name): f.tight_layout(); f.savefig(f"{OUT}/{name}.png", dpi=170, facecolor="white"); plt.close(f); print(name)


def main():
    TR, AD, MG = tab("transplant"), tab("adaptive_R"), tab("merged_R"); m = lambda w: val(MG, layout="mean", what=w)
    # 1 what the released agents use, and which method remembers its partner
    SC = tab("scores_R").set_index("method"); O = [k for k in SC.index if k in ("mep", "fcp", "traj", "hsp", "cole")]; N = dict(fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE"); th = {1: "1st", 2: "2nd", 3: "3rd"}
    f, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.35])); bars(a, ["what it sees of\nthe partner now", "its memory of\nthis game", "its memory of\nthis partner"], [val(TR, layout="mean", group="all 5", contrast=c) for c in ("see_partner", "game_memory", "partner_memory")], [MID, MID, RED], "Points lost when we replace ... (all five)")
    bars(b, [f"{N[k]}\n{th.get(SC.loc[k, 'rank'], str(SC.loc[k, 'rank']) + 'th')} by score" for k in O], [val(TR, layout="mean", group=k, contrast="partner_memory") for k in O], [TEAL if k == "hsp" else MID for k in O], "Points lost with the wrong partner's memory"); save(f, "1_transplant")
    # 2 what the benchmark asks for
    f, ax = plt.subplots(figsize=(6.6, 3.5)); bars(ax, ["specialist for\nanother partner", "all specialists merged,\nno memory", "specialist for\nthis partner"], [m("wrong"), m("best_single"), m("specialist")], [MID, TEAL, MID], "Team score per game"); save(f, "2_headroom")
    # 3 same score, opposite abilities
    f, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5)); L = ["merged network,\nno memory", "recognises the partner,\nthen switches"]
    bars(a, L, [m("best_single"), m("built")], [MID, TEAL], "Team score per game"); bars(b, L, [[0, 0, 0], m("built_memory")], [MID, TEAL], "Points lost with the wrong partner's memory"); save(f, "3_iff")
    # 4 how fast can the partner be recognised
    I = tab("identify_R"); f, ax = plt.subplots(figsize=(6.6, 3.2)); g = I.groupby("step")[["correct"]].mean(); ax.plot(g.index, 100 * g.correct, color=TEAL, lw=2); ax.axhline(10, color=MID, lw=1, ls="--"); ax.text(398, 13, "chance", ha="right", color=GREY); ax.set_xlim(0, 400); ax.set_ylim(0, 103); ax.set_xlabel("step of the game"); ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"]); ax.set_title("Partner recognised correctly (10 known types)", loc="left", fontsize=12, fontweight="bold"); save(f, "4_recognition")


if __name__ == "__main__": main()
