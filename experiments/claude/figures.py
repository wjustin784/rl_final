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
    for i, a in enumerate(v): ax.text(i, max(a[2], 0) + top * pad, (("{:.1f}" if abs(a[0]) < 10 else fmt).format(a[0])).replace("-", "−"), ha="center", fontsize=13, fontweight="bold", color=colors[i] if colors[i] in (RED, TEAL) else INK)


def save(f, name): f.tight_layout(); f.savefig(f"{OUT}/{name}.png", dpi=170, facecolor="white"); plt.close(f); print(name)


def main():
    TR, SP, AD = tab("transplant"), tab("specialist_R"), tab("adaptive_R"); DI = tab("distill_R_all") if os.path.exists(f"{TAB}/distill_R_all.csv") else None
    # 1 what the released agents use
    f, ax = plt.subplots(figsize=(6.6, 3.5)); bars(ax, ["what it sees of\nthe partner now", "what it remembers\nof this game", "what it remembers\nabout this partner"], [val(TR, layout="mean", group="all 5", contrast=c) for c in ("see_partner", "game_memory", "partner_memory")], [MID, MID, RED], "Points lost per game when we replace ..."); save(f, "1_transplant")
    # 2 what the benchmark asks for
    f, ax = plt.subplots(figsize=(6.6, 3.5)); bars(ax, ["specialist for\nanother partner", "one generalist,\nnever told who", "specialist for\nthis partner"], [val(SP, layout="mean", what=w) for w in ("wrong", "generalist", "specialist")], [MID, TEAL, MID], "Team score per game"); save(f, "2_headroom")
    # 3 the test separates agents that adapt from agents that do not
    L, V, C = ["5 released methods\nwith memory"], [val(TR, layout="mean", group="all 5", contrast="partner_memory")], [RED]
    if DI is not None: L += ["same network, trained\nto adapt (10-step window)", "same network, trained\nto adapt (full game)"]; V += [val(DI, layout="mean", method=m, what="partner_memory") for m in ("w10", "w400")]; C += [TEAL, TEAL]
    L += ["recognise,\nthen switch"]; V += [val(AD, layout="mean", what="partner_memory")]; C += [TEAL]
    f, ax = plt.subplots(figsize=(1.9 * len(L) + 1, 3.5)); bars(ax, L, V, C, "Points lost with the wrong partner's memory"); save(f, "3_iff")
    # 4 how fast can the partner be recognised
    I = tab("identify_R"); f, ax = plt.subplots(figsize=(6.6, 3.2)); g = I.groupby("step")[["correct"]].mean(); ax.plot(g.index, 100 * g.correct, color=TEAL, lw=2); ax.axhline(10, color=MID, lw=1, ls="--"); ax.text(398, 13, "chance", ha="right", color=GREY); ax.set_xlim(0, 400); ax.set_ylim(0, 103); ax.set_xlabel("step of the game"); ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"]); ax.set_title("Partner recognised correctly (10 known types)", loc="left", fontsize=12, fontweight="bold"); save(f, "4_recognition")


if __name__ == "__main__": main()
