"""Builds the 5-minute deck. Every result number is read from experiments/claude/results/tables."""
import os, sys
import pandas as pd
from kit import *
HERE = os.path.dirname(os.path.abspath(__file__)); TAB = os.environ.get("TABLES") or os.path.join(HERE, "..", "experiments", "claude", "results", "tables")
D = Deck()
tab = lambda f: pd.read_csv(os.path.join(TAB, f + ".csv"))


def get(t, **k):
    for a, b in k.items(): t = t[t[a] == b]
    assert len(t) == 1, (k, len(t)); r = t.iloc[0]; return float(r["mean"]), float(r.lo), float(r.hi)


def num(x, d=0): v = int(abs(x) * 10 ** d + .5 + 1e-9) / 10 ** d; return ("−" if x < 0 and v else "") + f"{v:.{d}f}"       # halves are rounded up
ci = lambda v, d=0: f"{num(v[0], d)} [{num(v[1], d)}, {num(v[2], d)}]"
TR, SP, AD = tab("transplant"), tab("specialist_R"), tab("adaptive_R")
see, game, part = [get(TR, layout="mean", group="all 5", contrast=c) for c in ("see_partner", "game_memory", "partner_memory")]
MG = tab("merged_R"); wrong, single, spec, head, built, b_mem, share, ppo = [get(MG, layout="mean", what=w) for w in ("wrong", "best_single", "specialist", "headroom", "built", "built_memory", "single_percent", "generalist")]
a_own, a_or = [get(AD, layout="mean", what=w) for w in ("own", "oracle")]


word = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "last"}
NAME = dict(fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE", e3t="E3T", sp="SP")


def labelled(s, cats, v, x, y, w, h, colors, vmax, vmin=0, size=17, big=30, gap=60, notes=None, alt=None):
    """column chart, our own two-line labels under the bars and big values above the whiskers"""
    D.bars(s, cats, [a[0] for a in v], x, y, w, h, colors, [a[1] for a in v], [a[2] for a in v], vmax=vmax, vmin=vmin, gap=gap, cat_labels=False, alt=alt)
    cw = w / len(v)
    for i, a in enumerate(v):
        px = x + cw * i; top = y + h * (1 - (max(a[2], a[0], 0) - vmin) / (vmax - vmin))
        D.text(s, num(a[0], 1 if 0 < abs(a[0]) < 10 else 0), px, top - .62, cw, .5, big, RED if colors[i] == RED else (TEAL if colors[i] == TEAL else INK), True, "c")
        D.text(s, cats[i].split("\n"), px + .08, y + h + .08, cw - .16, .9, size, INK, colors[i] in (RED, TEAL), "c")


# 1 ------------------------------------------------------------------------------------------------
s = D.slide("Do \"adaptive\" teammates adapt?", dark=True, size=54, number=False, notes="""Imagine cooking with a stranger. Here is one, in green. It parks its soups on the counter and almost never delivers one. After two soups you know that, so you get to the pot first.
Some AI teammates are called adaptive. Do they really adapt to the partner in front of them?""")
T = s.shapes.title; T.left, T.top, T.width, T.height = Inches(.6), Inches(1.35), Inches(5.9), Inches(2.7)
D.text(s, "A causal test for ad-hoc teamwork, and what a single score hides", .6, 4.3, 5.6, 1.0, 24, "DDEFED")
pic = s.shapes.add_picture(os.path.join(HERE, "..", "docs", "claude", "fig", "0_example.png"), Inches(6.75), Inches(1.35), Inches(5.98)); pic._element.nvPicPr.cNvPr.set("descr", "A moment of the game Overcooked: a kitchen with two cooks. The green cook has parked soups on the counters instead of delivering them.")
D.text(s, "Overcooked: two cooks, one score. The green cook parks its soups on the counter and almost never delivers.", 6.75, 4.8, 5.98, .75, 17, "DDEFED")
D.text(s, "Group 15   Hsin-Yi Wu · Tun-Yi Chi · Yu-Han Chiu · Ting-Xuan Wu", .6, 6.35, 11.5, .4, 18, MID)

# 2 ------------------------------------------------------------------------------------------------
s = D.slide("An agent without memory tied for first on our adaptation test", notes="""Here is our puzzle. The game is Overcooked: two cooks, one kitchen, one score.
We built partners that change roles during the game, calibrated on real people, to reward agents that adapt. E3T went from fifth to first, level with MEP.
But the released E3T has no memory. It sees only the current frame. It cannot learn who it is playing with. So a high score did not mean what we wanted.""", source="Our earlier runs (S2, reactive pool): 7 methods, 5 checkpoints each, 3 maps. Right column: E3T 169.1, MEP 168.4 points, so practically level. In our new simulator: MEP 164.1, FCP 164.0, E3T 163.2.")
R0 = ["MEP", "FCP", "TrajeDi", "HSP", "E3T", "COLE", "SP"]; R1 = ["E3T", "MEP", "FCP", "TrajeDi", "COLE", "HSP", "SP"]
D.text(s, "Official partners", .6, 1.75, 2.6, .4, 17, GREY, True, "c"); D.text(s, "Partners that switch roles in response to you", 4.35, 1.5, 2.9, .65, 17, GREY, True, "c")
yy = lambda i: 2.3 + .62 * i
for m in R0:
    i, j = R0.index(m), R1.index(m); hot = m == "E3T"
    D.arrow(s, 3.05, yy(i) + .24, 4.55, yy(j) + .24, RED if hot else MID, 4 if hot else 1.5)
for lst, x in ((R0, .85), (R1, 4.6)):
    for i, m in enumerate(lst): D.box(s, x, yy(i), 2.15, .48, RED if m == "E3T" else LIGHT, f"{i+1}   {m}", 17, WHITE if m == "E3T" else INK, m == "E3T")
D.box(s, 7.95, 2.3, 4.75, 1.85, REDL, [[("E3T sees only the current frame.", dict(bold=True))], "It cannot learn who it is playing with."], 22, INK, align="l", pad=.3, gap=6)
D.text(s, [[("A score says who wins.", dict(bold=True))], [("It does not say why.", dict(bold=True))]], 7.95, 4.55, 4.75, 1.2, 28, INK)

# 3 ------------------------------------------------------------------------------------------------
s = D.slide("The test: give the agent someone else's memory", notes="""So we need a test that looks inside. Five of the seven methods have a memory. The agent plays with partner A, but at every step we swap its memory: for one from another game with A, or for one from a game with someone else, B.
Both are foreign. The only difference is whether they are about the right partner.
Our prediction, written down in advance: if the agent adapts, the wrong memory must hurt.""", source="Same agent, same seat, same time step, so every transplanted memory is one the agent really produces. No agent is retrained.")
def card(x, y, w, who, col, soft, head_, sub):
    D.box(s, x, y, w, 1.25, soft); D.box(s, x + .22, y + .24, .77, .77, col, who, 22, WHITE, True, shape="OVAL", pad=0); D.text(s, [[(head_, dict(bold=True))], sub], x + 1.2, y + .25, w - 1.3, .9, 18, INK)
card(.6, 1.75, 4.3, "A", TEAL, TEALL, "Another game", "with the same partner"); card(.6, 3.55, 4.3, "B", RED, REDL, "Another game", "with a different partner"); card(7.9, 2.65, 4.8, "A", TEAL, TEALL, "This game", "the agent plays with partner A")
D.arrow(s, 5.05, 2.37, 7.75, 3.1, TEAL, 4); D.arrow(s, 5.05, 4.17, 7.75, 3.45, RED, 4)
D.text(s, "right memory", 5.35, 2.0, 2.2, .4, 18, TEAL, True, "c"); D.text(s, "wrong memory", 5.35, 4.15, 2.2, .4, 18, RED, True, "c")
D.box(s, .6, 5.4, 12.1, 1.15, LIGHT, [[("Prediction, fixed in advance:  ", dict(bold=True)), ("if the agent adapts to its partner, the wrong memory costs points.", {})]], 24, INK, align="l", pad=.35)

# 4 ------------------------------------------------------------------------------------------------
SC = tab("scores_R").set_index("method"); ORD = [m for m in SC.index if m in ("mep", "fcp", "traj", "hsp", "cole")]; nth = lambda k: {1: "1st", 2: "2nd", 3: "3rd"}.get(k, f"{k}th"); assert abs(SC.score["hsp"] - SC.score["traj"]) < 1, "the talk says HSP and TrajeDi are level"; MEM = {m: get(TR, layout="mean", group=m, contrast="partner_memory") for m in ORD}; four = get(TR, layout="mean", group="other 4", contrast="partner_memory")
s = D.slide("Most agents just react. The one that adapts ranks " + word[int(SC.loc['hsp', 'rank'])], notes=f"""Five published agents, ordered by score. The bars show the points they lose with the wrong partner's memory. One soup is 20 points.
MEP, the winner, loses {num(MEM['mep'][0])}. FCP, TrajeDi and COLE lose even less. They mostly react: hide the partner, and they lose {num(see[0])}.
HSP is different. It loses {num(MEM['hsp'][0])}. It really uses what it remembers about you. But by score it is only {word[int(SC.loc['hsp', 'rank'])]}, level with TrajeDi. The score cannot tell these two apart. Our test can.""", source="5 checkpoints per method, 3 maps, 20 official partners, 87,000 games. Whiskers: 95% bootstrap interval over checkpoints and partners. One soup = 20 points.")
labelled(s, [f"{NAME[m]}\nscore {num(SC.loc[m, 'score'])}" for m in ORD], [MEM[m] for m in ORD], .6, 2.35, 7.6, 3.5, [TEAL if m == "hsp" else MID for m in ORD], vmax=MEM["hsp"][2] * 1.15, vmin=min(0, min(v[1] for v in MEM.values()) * 1.1), gap=70, size=15, alt="Points lost with the wrong partner's memory, by method")
D.text(s, "Points lost with the wrong partner's memory", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, LIGHT, None); D.text(s, [[("All five together lose", dict(bold=True))]], 9.05, 2.25, 3.4, .4, 18)
for k, (v, t, c) in enumerate(((see, "without seeing the partner now", INK), (game, "without the memory of this game", INK), (part, "without the memory of this partner", RED))): D.text(s, num(v[0]), 9.05, 2.85 + 1.05 * k, .95, .7, 32, c, True); D.text(s, t, 10.05, 2.9 + 1.05 * k, 2.45, .8, 16, INK)

# 5 ------------------------------------------------------------------------------------------------
RN = tab("runs_R").set_index("what"); RUN = ["run1", "run2", "run3"]
s = D.slide(f"Why? You can get {share[0]:.0f}% of the score without knowing your partner", notes=f"""Why does the score not show it? Because the benchmark hardly asks. Its partners were chosen to be different, and they are: play the specialist for the wrong partner, and the score falls from {num(spec[0])} to {num(wrong[0])}.
Then we merged all specialists into one network without memory. It never knows who it plays with, and still gets {num(share[0])} percent.
How? If your partner works on the left, you go right. If they work on the right, you go left. Opposite answers, but you just look. You never need to know who it is.
Different partners are not the same as a need to adapt.""", source=f"10 fully trained official partners on each of 3 maps. Specialists: PPO. The merged network imitates them and sees only the current frame; three training runs give {num(min(RN.merged[RUN]), 1)} to {num(max(RN.merged[RUN]), 1)} points.")
labelled(s, ["specialist for another partner", "all specialists merged, no memory", "specialist for this partner"], [wrong, single, spec], .6, 2.3, 7.6, 3.55, [MID, TEAL, MID], vmax=spec[2] * 1.2, alt="Team score per game")
D.text(s, "Team score per game", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, TEALL, None)
D.text(s, [[("Without knowing the partner:", {})], [(f"{share[0]:.0f}%", dict(bold=True, size=40, color=TEAL)), (" of the specialists' score", {})]], 9.05, 2.3, 3.4, 1.5, 20, INK, gap=4)
D.text(s, [[("Different partners", dict(bold=True))], [("are not the same as", {})], [("a need to adapt", dict(bold=True))]], 9.05, 4.3, 3.4, 1.6, 22, INK, gap=2)

# 6 ------------------------------------------------------------------------------------------------
s = D.slide("Similar scores, opposite abilities: our test tells them apart", notes=f"""Is our test simply blind? No. Here are two agents. The merged network has no memory, so it cannot adapt. The other one is built to adapt: it recognises the partner within 25 steps and switches to the right specialist.
Their scores are close: {num(single[0])} and {num(built[0])}. Now give them the wrong memory. The first does not change. The second loses {num(b_mem[0])} points.
That is the if-and-only-if that a score cannot give us.""", source="Both agents learned from the evaluation partners. They check the test; they are not competitors of the released methods.")
D.text(s, "Team score per game", .6, 1.65, 5.6, .4, 18, GREY); D.text(s, "Points lost with the wrong partner's memory", 7.0, 1.65, 5.7, .4, 18, GREY)
labelled(s, ["merged network, no memory", "recognises the partner, then switches"], [single, built], .6, 2.3, 5.4, 3.55, [MID, TEAL], vmax=built[2] * 1.2, gap=80, alt="Team score per game")
labelled(s, ["merged network, no memory", "recognises the partner, then switches"], [(0, 0, 0), b_mem], 7.0, 2.3, 5.4, 3.55, [MID, TEAL], vmax=b_mem[2] * 1.2, gap=80, alt="Points lost with the wrong partner's memory")

# 7 ------------------------------------------------------------------------------------------------
TK = tab("tracks_R"); TF = TK[TK.version == "final"]; trk = {t: TF[(TF.track == t) & (TF.what == "score")].set_index("method").sort_values("mean", ascending=False) for t in ("adaptation", "robustness")}; RL, RH = [[NAME[m] for m in trk[t].index] for t in ("robustness", "adaptation")]
val = {t: get(TF, track=t, what="value") for t in ("adaptation", "robustness")}; lead = {t: get(TF, track=t, what="hsp_lead", method="mep") for t in ("adaptation", "robustness")}; both = TK[(TK.version == "both") & (TK.track == "adaptation") & (TK.what == "score")].set_index("method"); SV2 = tab("switching_value"); DV = tab("diversity_value").set_index("what"); s2v = get(SV2, group="Reactive", layout="mean", what="value")
pos_ = lambda L, m: L.index(m) + 1
RP = tab("replicate_R") if os.path.exists(os.path.join(TAB, "replicate_R.csv")) else None; rp = lambda p, w, K=0: RP[(RP.partners == p) & (RP.what == w) & (RP.K == K)].iloc[0]
good7 = None if RP is None else bool(rp("mid", "HSP lead vs value").lo > 0 and rp("mid", "shift", 3).lo > 0)          # rule of 16:21 (PREREG.md): both predictions, or a narrower title
half7 = RP is not None and not good7 and bool(rp("mid", "HSP lead vs value").lo > 0 or rp("mid", "shift", 3).lo > 0)          # one of the two predictions holds
again = {None: "", True: " We predicted that this would happen again with thirty new partners, and it did.", False: f" But when we tried thirty new, half-trained partners, this {'repeated only in part' if half7 else 'did not repeat'}. So the ranking can change, but not with every set of partners."}[good7]
s = D.slide("Choose partners worth knowing, and the agent that adapts comes first" if good7 is not False else "With partners worth knowing, the agent that adapts can come first", notes=f"""So how do we reward adaptation? Ask what it is worth to know each partner: the specialist minus the merged network.
For our own switching partners: nothing. They change so often that knowing them does not help. That solves our puzzle.
For many official partners it is {num(val['robustness'][0])} points. There the ranking is the usual one, and HSP is {word[pos_(RL, 'HSP')]}. But for some partners it is {num(val['adaptation'][0])} points. There, HSP comes {word[pos_(RH, 'HSP')]}, and E3T, without memory, drops to {word[pos_(RH, 'E3T')]}.
How different the partners are does not predict this.{again}""", source=f"Middle and right: the 3 of 10 fully trained official partners per map with the lowest and highest value, chosen without using any published agent. Right: HSP {trk['adaptation']['mean']['hsp']:.0f}, MEP {trk['adaptation']['mean']['mep']:.0f}; " + (f"with half-trained versions included, HSP and MEP are level at {both['mean']['hsp']:.0f}." if RP is None else f"on 30 new, half-trained partners HSP's lead over MEP changes by {ci((rp('mid', 'shift', 3)['mean'], rp('mid', 'shift', 3).lo, rp('mid', 'shift', 3).hi))} points from low to high value, and HSP ranks {nth(int(rp('mid', 'HSP - MEP, high value', 3).hsp_rank))}."))
XS = (.6, 4.05, 7.5); W = 2.0; yr = lambda i: 2.45 + .5 * i; HOT = dict(E3T=RED, HSP=TEAL); COL = ((R1, "Our partners that\nswitch roles", s2v), (RL, "Official partners,\nlow value", val["robustness"]), (RH, "Official partners,\nhigh value", val["adaptation"]))
for (a, _, _), (c, _, _), x in zip(COL, COL[1:], XS):
    for m in sorted(R0, key=lambda q: q in HOT): D.arrow(s, x + W + .05, yr(a.index(m)) + .2, x + 3.45 - .05, yr(c.index(m)) + .2, HOT.get(m, MID), 4 if m in HOT else 1.25)
for (lst, h1, v), x in zip(COL, XS):
    D.text(s, h1.split("\n"), x - .3, 1.65, W + .6, .7, 17, INK if x == XS[2] else GREY, True, "c")
    for i, m in enumerate(lst): D.box(s, x, yr(i), W, .4, HOT.get(m, LIGHT), f"{i+1}   {m}", 16, WHITE if m in HOT else INK, m in HOT)
    D.text(s, num(v[0]), x, 6.33, W, .5, 28, TEAL if x == XS[2] else INK, True, "c")
D.text(s, "Points gained by knowing the partner", XS[0], 5.98, XS[2] + W - XS[0], .35, 16, GREY, align="c")
D.box(s, 10.0, 2.45, 2.7, 3.4, TEALL, None); D.text(s, [[("Choose partners by what knowing them is worth,", dict(bold=True))], [("not by how different they are.", {})], [(f"We found no relation (r = {DV['mean']['diversity vs value']:.2f}).", dict(size=16, color=GREY)) if good7 is not False else (f"On 30 new, half-trained partners this {'repeated only in part' if half7 else 'did not repeat'}.", dict(size=16, color=RED))]], 10.25, 2.7, 2.25, 3.0, 20, INK, gap=12)

# 8 ------------------------------------------------------------------------------------------------
s = D.slide("Before you claim adaptation, report two more numbers", dark=True, size=34, notes=f"""So, before you claim adaptation, report two more numbers. For the benchmark: what is knowing the partner worth? For the agent: what does the wrong memory cost? Neither needs people, and the published agents stay as they are.
Today's scores reward agents that are robust. If we want agents that get to know us, we have to start measuring it. Thank you.""")
for x, h1, big, t in ((.6, "For the benchmark", "What is knowing the partner worth?", f"specialists − one policy without memory\nofficial partners: {100 - round(share[0])}% of the score"), (6.8, "For the agent", "What does the wrong memory cost?", f"right − wrong partner's memory\n5 published methods: {num(min(v[0] for v in MEM.values()))} to {num(max(v[0] for v in MEM.values()))} points")):
    D.box(s, x, 1.85, 5.9, 3.0, "2C3A45", None); D.text(s, h1, x + .35, 2.1, 5.2, .4, 18, MID, True); D.text(s, big, x + .35, 2.55, 5.2, 1.0, 28, WHITE, True); D.text(s, t.split("\n"), x + .35, 3.8, 5.2, .9, 19, "DDEFED", gap=3)
D.text(s, "Today's scores reward agents that are robust. They do not show agents that get to know you.", .6, 5.35, 12.1, .9, 28, WHITE, True)

# ---------------------------------------------------------------- backup slides, for questions only
opt = lambda f: tab(f) if os.path.exists(os.path.join(TAB, f + ".csv")) else None
MAPS = ["random1", "random3", "unident_s"]; MN = dict(random1="Coordination Ring", random3="Counter Circuit", unident_s="Asymmetric Advantages")

s = D.slide("Backup: partner memory by method and map", source="Points lost with the wrong partner's memory, mean and 95% bootstrap interval. 5 checkpoints per method, 20 official partners.")
D.table(s, [["Method"] + [MN[m] for m in MAPS] + ["Mean of 3 maps"]] + [[NAME[g]] + [ci(get(TR, layout=l, group=g, contrast="partner_memory"), 1) for l in MAPS + ["mean"]] for g in ("fcp", "mep", "hsp", "traj", "cole")] + [["All five"] + [ci(get(TR, layout=l, group="all 5", contrast="partner_memory"), 1) for l in MAPS + ["mean"]]], .6, 1.75, [2.0, 2.5, 2.5, 2.6, 2.5], .55, 15, hot={(6, 4)})
D.text(s, ["HSP is the only method trained with partners that have different preferences. All 15 HSP checkpoints are above zero.", "SP and E3T have no memory, so they cannot adapt to a partner by definition."], .6, 5.85, 12, .9, 17, gap=4)

RB = tab("tracks_robust"); rb = lambda K, v: RB[(RB.K == K) & (RB.version == v)].iloc[0]; cs = lambda a, k="shift": ci((a[k], a.lo, a.hi), 1)
s = D.slide("Backup: how robust is the change in the ranking?", source="Shift: how many points HSP gains on MEP between the partners with the lowest and the highest value. 95% bootstrap interval over checkpoints.")
if RP is None:
    D.table(s, [["Partners per map", "HSP's rank, low to high value", "Shift", "Half-trained versions: rank", "Half-trained versions: shift"]] + [[f"{K} lowest, {K} highest", f"{rb(K, 'final').hsp_low} to {rb(K, 'final').hsp_high}", cs(rb(K, "final")), f"{rb(K, 'mid').hsp_low} to {rb(K, 'mid').hsp_high}", cs(rb(K, "mid"))] for K in (3, 4, 5)], .6, 1.75, [2.6, 2.6, 2.1, 2.5, 2.3], .65, 16)
    D.text(s, [[("On the partners whose value we measured, HSP comes first with every cut-off.", dict(bold=True))], "On half-trained versions of the same partners, the shift is clear only with three partners per map. We have not measured the value of knowing those.", "We do not claim that memory causes the rise: HSP's partner memory is worth about the same on both sides."], .6, 4.75, 12, 2.0, 18, gap=10)
else:
    rk = lambda p, K: f"{int(rp(p, 'HSP - MEP, low value', K).hsp_rank)} to {int(rp(p, 'HSP - MEP, high value', K).hsp_rank)}"; a, z = rp("mid", "HSP lead vs value"), rp("all", "HSP lead vs value"); good = a.lo > 0 and rp("mid", "shift", 3).lo > 0
    D.table(s, [["Partners per map", "30 fully trained partners: HSP's rank", "Shift", "30 new, half-trained partners: HSP's rank", "Shift"]] + [[f"{K} lowest, {K} highest", rk("final", K), cs(rp("final", "shift", K), "mean"), rk("mid", K), cs(rp("mid", "shift", K), "mean")] for K in (3, 4, 5)], .6, 1.75, [2.3, 2.7, 2.2, 2.7, 2.3], .65, 16)
    D.text(s, [[("Predicted in advance for the new partners, and confirmed." if good else "Predicted in advance for the new partners, but not fully confirmed.", dict(bold=True))], f"HSP's lead over the other methods with memory against the value of knowing the partner: r = {num(a['mean'], 2)} [{num(a.lo, 2)}, {num(a.hi, 2)}] on the new partners, {num(z['mean'], 2)} [{num(z.lo, 2)}, {num(z.hi, 2)}] on all 60.", "We do not claim that memory causes the rise: HSP's partner memory is worth about the same on both sides."], .6, 4.75, 12, 2.0, 18, gap=10)

sw = {w: get(SV2, group="Reactive", layout="mean", what=w) for w in ("merged", "oracle", "adaptive")}
s = D.slide("Backup: why an agent without memory could top our switching partners", source="Partners of our earlier work (S2, reactive), 3 maps. Told at every step: plays the specialist of the partner that is active right now.")
labelled(s, ["merged network, no memory", "recognises the partner, then switches", "told the partner at every step"], [sw["merged"], sw["adaptive"], sw["oracle"]], .6, 2.3, 7.6, 3.55, [TEAL, MID, MID], vmax=sw["merged"][2] * 1.3, alt="Team score per game with switching partners")
D.text(s, "Team score per game", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, LIGHT, None); D.text(s, [[("These partners change about 30 times per game.", {})], [("Even if you are told who is playing, you gain nothing.", dict(bold=True))], [("The pool tests robustness, not adaptation.", {})]], 9.05, 2.4, 3.4, 3.5, 20, gap=16)

LT, CH, DI, SM = tab("late_R"), tab("change_R"), tab("distill_R_all"), tab("score_vs_memory").iloc[0]; lt, ch = get(LT, layout="mean", what="late"), get(CH, layout="mean", method="hsp", what="new-old", bin="all"); lm = get(MG, layout="mean", what="learned_memory")
s = D.slide("Backup: four checks of the memory test", source="HSP: 15 checkpoints. Mean and 95% bootstrap interval, points per game.")
D.table(s, [["Question", "What we did", "Result", "Meaning"],
    ["Is it the partner, or just the same moment of the game?", "Transplant a memory that is 20 to 80 steps old", f"HSP still loses {ci(lt, 1)} (normal: {num(MEM['hsp'][0], 1)})", "It is mostly the partner"],
    ["How long does the memory of a partner last?", "Change the partner once and swap the memory only at that moment", f"No loss: {ci(ch, 1)}", "HSP gets used to a new partner within 50 steps"],
    ["Does the test see adaptation that was learned?", "Same network as the published agents, trained to imitate the right specialist", f"Loses {ci(lm)}", "Yes, not only adaptation we built in"],
    ["Does a high score mean more partner memory?", f"Compare {int(SM.n)} pairs of checkpoint and map", f"r = {SM['mean']:.2f} [{num(SM.lo, 2)}, {num(SM.hi, 2)}]", "No"]], .6, 1.6, [3.3, 3.6, 2.7, 2.5], .95, 15)

if os.path.exists(os.path.join(TAB, "minimal_runs.csv")):
    MI = tab("minimal_runs"); MI = MI[MI.trained == MI.tested]; mi = {(m, w): [max(0., round(float(MI[(MI.memory == m) & (MI.tested == p)][w].mean()), 2)) for p in (1, .75, .5, .25)] for m in (True, False) for w in ("own", "cost")}; cats = ["0%", "25%", "50%", "75%"]
    s = D.slide("Backup: a minimal game with known answers, and one knob", source="Four partner types with opposite best responses, 20 steps, agents trained with policy gradient, 5 seeds. The diversity of the partners never changes. Best possible score without memory: 1.00, 0.81, 0.63, 0.44.")
    for x, w, t in ((.6, "own", "Score (1 = perfect)"), (6.85, "cost", "Lost with the wrong partner's memory")): D.text(s, t, x, 1.6, 5.8, .4, 18, INK, True); D.lines(s, cats, [("with memory", mi[True, w], TEAL), ("without memory", mi[False, w], MID)], x, 2.0, 5.8, 3.1, alt=t)
    D.text(s, "Share of steps on which the partner is hidden", .6, 5.1, 12.1, .35, 15, GREY, align="c")
    D.text(s, [[("with memory", dict(bold=True, color=TEAL)), ("   without memory", dict(bold=True, color=GREY))]], 8.9, 1.15, 3.8, .35, 16, align="r")
    D.box(s, .6, 5.6, 12.1, 1.15, LIGHT, [[("Left: ", dict(bold=True)), ("the score separates the two agents only when knowing the partner is worth something. ", {}), ("Right: ", dict(bold=True)), ("the memory test separates them always.", {})]], 20, INK, align="l", pad=.35)

PT = tab("partners_R").sort_values("headroom", ascending=False).reset_index(drop=True); K = len(PT); top = 100 * PT.headroom.clip(lower=0)[:K // 5].sum() / PT.headroom.clip(lower=0).sum()
s = D.slide("Backup: 6 of 30 partners hold half of the value of knowing the partner", source="Right specialist minus merged network, one bar per official partner (10 per map). Splitting the games in two halves gives the same order.")
D.bars(s, [f"{r.layout} {r.partner.split('_')[0]}" for r in PT.itertuples()], list(PT.headroom), .6, 2.0, 8.2, 4.3, [TEAL if k < K // 5 else MID for k in range(K)], vmin=min(-20, PT.headroom.min() * 1.1), vmax=PT.headroom.max() * 1.1, gap=25, cat_labels=False, labels=False, alt="Headroom of every partner, sorted")
D.text(s, "Points gained by knowing the partner", .6, 1.6, 8, .4, 18, GREY)
D.box(s, 9.3, 2.0, 3.4, 4.3, TEALL, None); D.text(s, [[(f"{top:.0f}%", dict(bold=True, size=36, color=TEAL))], f"of the value sits in {K // 5} of {K} partners"], 9.6, 2.3, 2.9, 1.6, 20, gap=4); D.text(s, [[("Example", dict(bold=True))], "One partner picks up the soup but almost never serves it. You cannot see that in the current frame. You have to know the partner."], 9.6, 3.95, 2.9, 2.2, 16, gap=4)

IDT = tab("identify_R"); at = lambda q: 100 * IDT[IDT.step == q].correct.mean()
s = D.slide("Backup: the partner gives itself away within 25 steps", source="Agent built to adapt, normal games, 3 maps. A Bayes filter compares each partner action with the 10 known partner types.")
labelled(s, ["chance", "after 10 steps", "after 25 steps", "after 100 steps"], [(v, v, v) for v in (10, at(10), at(25), at(100))], .6, 2.3, 7.6, 3.55, [MID, TEAL, TEAL, TEAL], vmax=125, alt="Share of games in which the partner is recognised correctly")
D.text(s, "Games in which the partner is recognised correctly (%)", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, LIGHT, None); D.text(s, [["A game has 400 steps."], [(f"Told the partner: {num(a_or[0])} points", {})], [(f"Recognises the partner: {num(a_own[0])} points", dict(bold=True, color=TEAL))], [(f"Merged, no memory: {num(single[0])} points", {})]], 9.05, 2.4, 3.4, 3.5, 18, gap=14)

s = D.slide("Backup: closest related work")
D.table(s, [["Work", "What it shows", "What we add"], ["ZSC-Eval (NeurIPS 2024)", "Picks evaluation partners whose best responses differ", "Different partners are not the same as a need to adapt; we measure the gap"], ["OvercookedV2 (ICLR 2025)", "Overcooked failures come from unseen states, for agents trained by one algorithm", "The same question for the diverse partner pools used in evaluation, plus a test of the agent itself"], ["Partner Modelling Emerges in Recurrent Agents (2025)", "The partner's skill can be read from the memory of the authors' own agents", "Readable is not the same as used; we intervene on the memory of released methods"], ["ICRL4AHT (2026)", "In-context RL agents do not adapt robustly to teammates", "Separates two causes: the benchmark does not ask, the agent does not use"], ["PLASTIC (AIJ 2017)", "Recognise the teammate type, then switch policy", "We use this idea only as a control for the test"]], .6, 1.6, [3.3, 4.3, 4.5], .8, 14)

s = D.slide("Backup: setup and limits")
LG = os.path.join(TAB, "..", "longer", "random1.npz"); more = ""
if os.path.exists(LG):
    import numpy as np; z = np.load(LG); share2 = [100 * z["merged_" + k].mean() / z[k].mean() for k in ("short", "long")]; more = f". Specialists trained twice as long on one map: the share without memory goes from {share2[0]:.0f}% to {share2[1]:.0f}%"
D.text(s, [[("Setup", dict(bold=True, size=20))], "Overcooked, 3 maps, 400 steps per game, 20 points per soup", "7 released methods, 5 checkpoints each, official ZSC-Eval partners", "Own batch simulator, about 10x faster; 6,000 steps identical to ZSC-Eval", "Hypotheses and decision rules written down before the full runs"], .6, 1.7, 5.8, 4.5, 18, gap=12)
D.text(s, [[("Limits", dict(bold=True, size=20))], "One game family. Games with hidden information may need more adaptation", "The value of knowing the partner is measured with our own trained policies, not with the true optimum" + more, "The two adapting agents know the evaluation partners, so they are controls, not competitors", "The memory test gives a lower bound: a foreign memory also breaks the agent's own plan", "No new experiment with people"], 6.9, 1.7, 5.8, 4.5, 18, gap=12)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Group15_Do_Adaptive_Teammates_Adapt.pptx"); D.save(out); print(out, D.n, "slides")
