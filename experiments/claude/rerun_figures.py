"""Figures of the re-runs after the TA meeting: docs/claude/fig/ta_*.png, from results/tables/ta_*.csv (rerun_numbers.py). One figure = one slide."""
import analyze as A
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from figures import GREY, INK, OUT
from rerun_numbers import NAME, raw
BG, TEAL, BLUE, ORANGE, LIGHT = "#FAFAF7", "#0F766E", "#5B7FD1", "#D98A1F", "#AEB6BF"
T = lambda f, **k: pd.read_csv(f"{A.RES}/tables/ta_{f}.csv", **k); MEM = ["mep", "fcp", "traj", "hsp", "cole"]


def start(title, note, n=1, ratios=None, h=6.3, **k):
    f, ax = plt.subplots(1, n, figsize=(13, h), facecolor=BG, gridspec_kw=dict(width_ratios=ratios or [1] * n), **k)
    for a in np.atleast_1d(ax): a.set_facecolor(BG); a.tick_params(length=0, labelsize=14, colors=INK); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]; a.spines["bottom"].set_color(GREY)
    f.text(.03, .935, title, fontsize=19, fontweight="bold", color=INK); f.text(.03, .022, note, fontsize=13, color=GREY, va="bottom", linespacing=1.35); return f, ax


def end(f, name, **k): f.subplots_adjust(**{**dict(left=.05, right=.98, top=.80, bottom=.17), **k}); f.savefig(f"{OUT}/ta_{name}.png", dpi=170, facecolor=BG); plt.close(f)
def whisk(ax, x, lo, hi, c=INK): ax.plot([x, x], [lo, hi], color=c, lw=1.6, solid_capstyle="butt")
def legend(f, items, y=.915, x=.0225, n=3, size=14.5): f.legend(handles=items, loc="upper left", bbox_to_anchor=(x, y), ncol=n, frameon=False, fontsize=size, handlelength=1.1, handleheight=1, columnspacing=2.2)


def raw_bars():
    t = raw(A.cells(A.games("transplant", "*-R-*"))); f, ax = start("Average score in each condition (points per game)", "Mean of three maps, 3,000 games per bar; lines: ± std over 5 checkpoints. E3T and SP have no memory, so Same and Other do not apply."); x, tk, edge = 0, [], {}
    B = dict(own=(LIGHT, "Own: normal play"), same=(TEAL, "Same: memory from another game with the same partner"), other=(BLUE, "Other: memory from a game with a different partner"), ghost=(ORANGE, "Ghost: the partner in view is replaced"))
    for m in MEM + ["e3t", "sp"]:
        if m == "e3t": x += .9
        c = [k for k in B if not np.isnan(t.loc[m, (k, "mean")])]
        for i, k in enumerate(c): v, s = t.loc[m, (k, "mean")], t.loc[m, (k, "sd")]; ax.bar(x + i, v, width=.92, color=B[k][0]); whisk(ax, x + i, v - s, v + s); ax.text(x + i, v + s + 2.5, f"{v:.0f}", ha="center", fontsize=14, color=INK)
        tk.append((x + (len(c) - 1) / 2, NAME[m])); edge[m] = (x - .46, x + len(c) - .54); x += len(c) + .9
    for a, b, h in (("mep", "cole", "With memory (GRU)"), ("e3t", "sp", "No memory")): ax.plot([edge[a][0], edge[b][1]], [212, 212], color=GREY, lw=1); ax.text((edge[a][0] + edge[b][1]) / 2, 215, h, ha="center", fontsize=14, color=GREY)
    ax.set_xticks([p for p, _ in tk], [n for _, n in tk], fontsize=16, fontweight="bold"); ax.set_yticks([]); ax.set_xlim(-.7, x - .7); ax.set_ylim(0, 228); legend(f, [Patch(color=c, label=l) for c, l in B.values()], n=2, size=14); end(f, "0_raw_scores", left=.03, bottom=.145, top=.79)


def headroom():
    t = T("headroom_R").set_index("what"); H = T("headroom_R1"); d = H[[f"spec{r}" for r in (1, 2, 3)]].to_numpy() - H[[f"gen{r}" for r in (1, 2, 3)]].to_numpy(); H["sd"] = d.std(1, ddof=1); H["r"] = H.groupby("layout").v.rank(ascending=False); H = H.sort_values("v", ascending=False).reset_index(drop=True)
    f, (a, b) = start("First training only: the specialists are 20 points ahead, but the generalist was still learning", "30 fully trained official partners on three maps. Every network was trained 3 times; lines: ± std over the 3 runs.\nThe generalist gained 24 points when it was trained twice as long, so do not use these numbers alone.", 2, [1, 1.75])
    for i, (k, c, n) in enumerate((("wrong specialist", LIGHT, "Wrong\nspecialist"), ("PPO generalist", BLUE, "PPO\ngeneralist"), ("specialist", TEAL, "Right\nspecialist"))): v, s = t.loc[k, "mean"], t.loc[k, "sd"]; a.bar(i, v, width=.7, color=c); whisk(a, i, v - s, v + s); a.text(i, v + s + 5, f"{v:.0f}", ha="center", fontsize=16, color=INK)
    a.set_xticks(range(3), ["Wrong\nspecialist", "PPO\ngeneralist", "Right\nspecialist"], fontsize=14.5); a.set_yticks([]); a.set_ylim(0, 300); a.set_title("Points per game", fontsize=14.5, color=GREY, loc="left")
    for i, r in H.iterrows(): b.bar(i, r.v, width=.78, color=TEAL if r.r <= 5 else LIGHT); whisk(b, i, r.v - r.sd, r.v + r.sd, GREY)
    b.axhline(0, color=GREY, lw=1); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.set_yticks([0, 25, 50, 75, 100]); b.set_xlabel("30 partners, sorted", fontsize=14.5, color=INK); b.set_title("Right specialist − PPO generalist, for each partner (points)", fontsize=14.5, color=GREY, loc="left")
    b.legend(handles=[Patch(color=TEAL, label="High headroom (top 5 on its map)"), Patch(color=LIGHT, label="Low headroom")], loc="upper right", frameon=False, fontsize=14, handlelength=1.1, handleheight=1); end(f, "1_headroom", top=.83, wspace=.12, bottom=.215)


def training():
    """score against the number of games with each partner, and what is left of the headroom for every partner after the longest training"""
    t = pd.read_csv(f"{A.RES}/tables/tb_budget.csv").set_index(["partners", "what"]).loc["all"]; H = pd.read_csv(f"{A.RES}/tables/tb_budget1.csv"); H["v"] = H["spec 2x"] - H["gen 4x"]; H["sd"] = np.hypot(H["spec 2x sd"], H["gen 4x sd"]); H = H.sort_values("v", ascending=False).reset_index(drop=True); h = t.loc["spec 2x - gen 4x"]
    f, (a, b) = start(TITLE7(t), "30 fully trained official partners on three maps, 3 trainings each; lines: ± std over the 3 trainings.\nBoth sides start from the same agent (E3T) and have no memory. Only the specialist knows who the partner is.", 2, [1.15, 1.5])
    for k, xs, c, n, dy in (("spec", (("1x", 960), ("2x", 1920)), TEAL, "Right specialist", 1), ("gen", (("1x", 480), ("2x", 960), ("4x", 1920)), BLUE, "PPO generalist", -1)):
        q = [(np.log2(x / 480), t.loc[f"{k} {w}", "mean"], t.loc[f"{k} {w}", "sd"]) for w, x in xs]; a.plot([z[0] for z in q], [z[1] for z in q], color=c, lw=2.4)
        for x, v, s in q: a.plot([x, x], [v - s, v + s], color=c, lw=2); a.plot(x, v, "o", ms=11, color=c, mec=BG, mew=2); a.text(x, v + dy * (s + 2), f"{v:.0f}", ha="center", va="bottom" if dy > 0 else "top", fontsize=16, color=INK)
    a.set_xticks([0, 1, 2], ["480", "960", "1,920"], fontsize=15); a.set_xlim(-.25, 2.3); a.set_xlabel("Training games with each partner", fontsize=14.5, color=INK, labelpad=6); a.set_yticks([]); lo, hi = a.get_ylim(); a.set_ylim(lo - 6, hi + 10); a.set_title("Points per game", fontsize=14.5, color=GREY, loc="left")
    a.legend(handles=[Line2D([], [], color=c, lw=2.4, marker="o", ms=9, label=n) for c, n in ((TEAL, "Right specialist"), (BLUE, "PPO generalist"))], loc="upper left", frameon=False, fontsize=14, handlelength=1.4)
    for i, r in H.iterrows(): b.bar(i, r.v, width=.78, color=TEAL if r.v - r.sd > 0 else LIGHT); whisk(b, i, r.v - r.sd, r.v + r.sd, GREY)
    b.axhline(0, color=GREY, lw=1); b.set_xticks([]); b.spines["bottom"].set_visible(False); b.set_xlabel("30 partners, sorted", fontsize=14.5, color=INK); b.set_title("Specialist − generalist after 1,920 games with each partner (points)", fontsize=14.5, color=GREY, loc="left"); end(f, "7_training_length", top=.83, wspace=.12, bottom=.235, left=.03)
def TITLE7(t): h = t.loc["spec 2x - gen 4x"]; return "Longer training: draft title"


def split():
    t = T("ranking_R"); q = t[t.K == 5]; s = T("ranking_R1"); s = s[s.method == "hsp"].set_index("K"); f, (a, b) = start("With partners worth knowing HSP moves from 3rd to 1st, but the top three are too close to call", "Left: 5 of 10 partners per map on each side; lines: ± std over 5 checkpoints.\nRight: K partners per map on each side; lines: 95% interval. Right of 0: HSP scores more than MEP.", 2, [2.1, 1])
    for i, m in enumerate(["mep", "fcp", "hsp", "traj", "cole", "e3t", "sp"]):
        for j, (w, c) in enumerate((("low", LIGHT), ("high", TEAL))): r = q[(q.side == w) & (q.method == m)].iloc[0]; x = i * 2.6 + j; a.bar(x, r["mean"], width=.92, color=c); whisk(a, x, r["mean"] - r.sd, r["mean"] + r.sd); a.text(x, r["mean"] + r.sd + 4, f"{r['mean']:.0f}", ha="center", fontsize=14, color=INK); a.text(x, 8, f"#{r['rank']:.0f}", ha="center", fontsize=13.5, fontweight="bold", color=INK if w == "low" else "white")
    a.set_xticks([i * 2.6 + .5 for i in range(7)], ["MEP", "FCP", "HSP", "TrajeDi", "COLE", "E3T", "SP"], fontsize=15, fontweight="bold"); a.set_yticks([]); a.set_ylim(0, 262); a.set_title("Points per game, and rank", fontsize=14.5, color=GREY, loc="left")
    a.legend(handles=[Patch(color=LIGHT, label="Low headroom"), Patch(color=TEAL, label="High headroom")], loc="upper right", frameon=False, fontsize=14, handlelength=1.1, handleheight=1)
    for i, K in enumerate((3, 4, 5)):
        for dy, (v, lo, hi, c) in ((.14, (s.low[K], s.l_lo[K], s.l_hi[K], "#7C8792")), (-.14, (s.high[K], s.h_lo[K], s.h_hi[K], TEAL))): y = -i + dy; b.plot([lo, hi], [y, y], color=c, lw=2); b.plot(v, y, "o", ms=9, color=c); b.text(v, y + .07, f"{v:+.0f}".replace("-", "−"), ha="center", fontsize=13.5, color=INK, bbox=dict(fc=BG, ec="none", pad=.4))
    b.axvline(0, color=GREY, lw=1); b.set_yticks([0, -1, -2], ["K = 3", "K = 4", "K = 5"], fontsize=14.5); b.set_ylim(-2.45, .5); b.set_xticks([-20, 0, 20, 40]); b.set_title("HSP − MEP (points)", fontsize=14.5, color=GREY, loc="left"); end(f, "2_low_high", top=.83, wspace=.14, bottom=.19, left=.03)


def switching():
    t = T("s2"); t = t[t.what == "oracle - generalist"]; t = t[t.tag.str.startswith("s2final")].sort_values("changes"); f, ax = start("The faster the partner changes, the less it is worth to know it", "The same 10 members per map in every column. Both networks were trained with them, 3 times each. Lines: 95% interval.\nSpecialists were trained with partners that never change. The first four columns: random changes; the last: the S2 Reactive rule.")
    x = np.arange(5); ax.axhline(0, color=GREY, lw=1); ax.plot(x[:4], t["mean"].iloc[:4], color=TEAL, lw=2)
    for i, r in enumerate(t.itertuples()): c = ORANGE if i == 4 else TEAL; ax.plot([i, i], [r.lo, r.hi], color=c, lw=2.2); ax.plot(i, r.mean, "o", ms=12, color=c, mec=BG, mew=2); ax.text(i + .07, r.mean + (.7 if i < 4 else -.7), f"{r.mean:+.1f}".replace("-", "−"), va="bottom" if i < 4 else "top", fontsize=16, color=INK)
    ax.set_xticks(x, ["0\nofficial partners", "2", "8", "20", "30\nS2 Reactive"], fontsize=15); ax.set_xlabel("Partner changes per game (400 steps)", fontsize=14.5, color=INK, labelpad=8); ax.set_yticks([-10, 0, 10, 20, 30]); ax.set_xlim(-.4, 4.6); f.text(.03, .875, "Right specialist for whoever is playing now − PPO generalist (points)", fontsize=14.5, color=GREY); end(f, "3_switching", top=.85, bottom=.285)


def twobytwo():
    t = T("cross1").set_index(["pair", "what"]); f, ax = start("The ranking in S2 moves mostly because partners change, not because they are worth knowing", "New games: 5 partners per map on each side, 200 games per agent and map. Lines: 95% interval. 0 = as good as MEP.", 2, sharey=True)
    for a, p, n in zip(ax, ("e3t", "hsp"), ("E3T (no memory)", "HSP")):
        a.axhline(0, color=GREY, lw=1)
        for w, c, dx in (("low", "#7C8792", -.03), ("high", TEAL, .03)):
            v = [t.loc[(f"{p} - mep", f"{w} {o}")] for o in ("fixed", "s2")]; a.plot([dx, 1 + dx], [r["mean"] for r in v], color=c, lw=2.4)
            for i, r in enumerate(v): a.plot([i + dx] * 2, [r.lo, r.hi], color=c, lw=1.8); a.plot(i + dx, r["mean"], "o", ms=11, color=c, mec=BG, mew=2); a.text(i + (.1 if i else -.1), r["mean"], f"{r['mean']:+.0f}".replace("-", "−").replace("−0", "0"), ha="left" if i else "right", va="center", fontsize=15, color=INK, bbox=dict(fc=BG, ec="none", pad=1))
        a.set_xticks([0, 1], ["Partner never\nchanges", "Partner changes\nas in S2 Reactive"], fontsize=15); a.set_xlim(-.4, 1.4); a.set_title(n, fontsize=17, fontweight="bold", color=INK, loc="left")
    f.text(.03, .875, "Score minus MEP (points)", fontsize=14.5, color=GREY); legend(f, [Line2D([], [], color="#7C8792", marker="o", ms=9, lw=2.4, label="Low headroom partners"), Line2D([], [], color=TEAL, marker="o", ms=9, lw=2.4, label="High headroom partners")], x=.33, y=.915, n=2); end(f, "4_two_by_two", top=.79, bottom=.2, wspace=.08)


def ghost():
    t = T("view1").set_index(["group", "what"]); f, ax = start("Agents react to the partner they see now, far more than to the partner they remember", "Mean of three maps with the official partners. Lines: 95% interval. The GRU control is trained by us with half of these partners (3 runs)."); x, tk = 0, []
    for m in MEM + ["gru"]:
        x += .7 * (m == "gru")
        for i, (w, c) in enumerate((("see_now", ORANGE), ("memory", TEAL))): r = t.loc[(m, w)]; ax.bar(x + i, r["mean"], width=.92, color=c); whisk(ax, x + i, r.lo, r.hi); ax.text(x + i, r.hi + 1.2, f"{r['mean']:.1f}", ha="center", fontsize=15, color=INK)
        tk.append((x + .5, NAME[m])); x += 2.8
    ax.set_xticks([p for p, _ in tk], [n for _, n in tk], fontsize=16, fontweight="bold"); ax.set_yticks([]); ax.set_ylim(0, 68); f.text(.03, .875, "Points lost when the wrong partner is shown …", fontsize=14.5, color=GREY); legend(f, [Patch(color=ORANGE, label="… only in the current view"), Patch(color=TEAL, label="… only in the memory")], x=.36, y=.915, n=2); end(f, "5_view_or_memory", top=.83, bottom=.15, left=.03)


def memory():
    V, L, C, W, G = (T(k) for k in ("view1", "late1", "change1", "warm1", "gru1")); G = G[G.partners == "all 20"].assign(group="gru"); pick = lambda t, w: t[t.what == w].drop_duplicates("group").set_index("group")
    P = [("Memory from\nanother game", pd.concat([pick(L, "normal"), pick(G, "memory")])), ("The same, but\n20–80 steps old", pick(L, "late")), ("Wrong partner only\nin the memory", pick(V, "memory")), ("Memory replaced\nonce, mid-game", pick(C, "new_old")), ("Two games in a row\n(black box)", pick(W, "known_unknown"))]; rows = ["hsp", "mep", "fcp", "traj", "cole", "gru"]
    f, ax = start("HSP uses its memory of the partner most, but a memory replaced only once has no effect", "Points gained with a memory of the right partner instead of another one. Lines: 95% interval. “–”: not run.\nGRU control: trained by us (3 runs); in the first test it gains 17.7 with the partners it was trained with.", 5, sharey=True)
    for a, (n, t) in zip(ax, P):
        a.axvline(0, color=GREY, lw=1)
        for i, m in enumerate(rows):
            y = -i - .4 * (m == "gru"); c = TEAL if m == "hsp" else BLUE if m == "gru" else "#7C8792"
            if m not in t.index: a.text(0, y, "–", ha="center", va="center", fontsize=16, color=GREY, bbox=dict(fc=BG, ec="none", pad=2)); continue
            r = t.loc[m]; a.plot([r.lo, r.hi], [y, y], color=c, lw=2.2); a.plot(r["mean"], y, "o", ms=9.5, color=c); a.text(r["mean"], y + .2, f"{r['mean']:.1f}".replace("-", "−").replace("−0.0", "0.0"), ha="center", fontsize=13.5, color=INK, bbox=dict(fc=BG, ec="none", pad=.6))
        a.set_title(n, fontsize=14.5, color=INK, loc="center"); a.set_xticks([0, 10, 20]); a.set_xlim(-5, 21); a.set_ylim(-5.8, .6)
    ax[0].set_yticks([-i - .4 * (m == "gru") for i, m in enumerate(rows)], [NAME[m] for m in rows], fontsize=15, fontweight="bold"); end(f, "6_memory_tests", left=.115, top=.79, bottom=.175, wspace=.08)


if __name__ == "__main__":
    for k in (raw_bars, headroom, split, switching, twobytwo, ghost, memory): k()
    if "spec 2x - gen 4x" in set(pd.read_csv(f"{A.RES}/tables/tb_budget.csv").what): training()
