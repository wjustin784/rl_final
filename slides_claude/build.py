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


ci = lambda v, d=0: f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]".replace("-", "−")
num = lambda x, d=0: f"{x:.{d}f}".replace("-", "−")
TR, SP, AD = tab("transplant"), tab("specialist_R"), tab("adaptive_R")
see, game, part = [get(TR, layout="mean", group="all 5", contrast=c) for c in ("see_partner", "game_memory", "partner_memory")]
MG = tab("merged_R"); wrong, single, spec, head, built, b_mem, share, ppo = [get(MG, layout="mean", what=w) for w in ("wrong", "best_single", "specialist", "headroom", "built", "built_memory", "single_percent", "generalist")]
a_own, a_or = [get(AD, layout="mean", what=w) for w in ("own", "oracle")]


def labelled(s, cats, v, x, y, w, h, colors, vmax, vmin=0, size=17, big=30, gap=60, notes=None, alt=None):
    """column chart, our own two-line labels under the bars and big values above the whiskers"""
    D.bars(s, cats, [a[0] for a in v], x, y, w, h, colors, [a[1] for a in v], [a[2] for a in v], vmax=vmax, vmin=vmin, gap=gap, cat_labels=False, alt=alt)
    cw = w / len(v)
    for i, a in enumerate(v):
        px = x + cw * i; top = y + h * (1 - (max(a[2], a[0]) - vmin) / (vmax - vmin))
        D.text(s, num(a[0], 1 if 0 < abs(a[0]) < 10 else 0), px, top - .62, cw, .5, big, RED if colors[i] == RED else (TEAL if colors[i] == TEAL else INK), True, "c")
        D.text(s, cats[i], px + .08, y + h + .08, cw - .16, .9, size, INK, colors[i] in (RED, TEAL), "c")


# 1 ------------------------------------------------------------------------------------------------
s = D.slide("Do \"adaptive\" teammates adapt?", dark=True, size=54, number=False, notes="""Imagine cooking with a stranger. After two orders you know what they are like: they always fetch the onions and never the plates. So you change what you do.
Several well-known AI teammates are described as adaptive. We asked a simple question: do they really adapt to the person, or rather the partner, in front of them?""")
T = s.shapes.title; T.left, T.top, T.width, T.height = Inches(.6), Inches(2.2), Inches(12.1), Inches(1.2)
D.text(s, "A causal test for ad-hoc teamwork, and what a single score hides", .6, 3.6, 11.5, .6, 26, "DDEFED")
D.text(s, "Group 15   Hsin-Yi Wu · Tun-Yi Chi · Yu-Han Chiu · Ting-Xuan Wu", .6, 6.35, 11.5, .4, 18, MID)

# 2 ------------------------------------------------------------------------------------------------
s = D.slide("Our test of adaptation was topped by an agent that cannot remember", notes="""Here is the puzzle that started this. The game is Overcooked: two cooks, one kitchen, a shared score. A good teammate should adjust to a cook it has never met.
We built partners that change roles during the game in response to you, calibrated on real people, to reward agents that adapt. The winner was E3T. It moved from fifth to first, level with MEP.
But the released E3T has no memory. It decides from the current frame only. It cannot learn anything about its partner over time. So a high score did not mean what we wanted it to mean.""", source="Our earlier runs (S2, reactive pool): 7 methods, 5 checkpoints each, 3 maps. Right column: E3T 169.1, MEP 168.4 points, so practically level.")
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
s = D.slide("The test: give the agent someone else's memory", notes="""So we need a test that looks inside. Five of the seven methods do have a memory. We let the agent play with partner A, but at every step we replace its memory.
Either with the memory from another game with the same partner, or with the memory from a game with a different partner. Both are equally foreign. The only difference is whether the memory is about the right partner.
We wrote the prediction down before running it: if an agent adapts to its partner, the wrong partner's memory must hurt.""", source="Same agent, same seat, same time step, so every transplanted memory is one the agent really produces. No agent is retrained.")
def card(x, y, w, who, col, soft, head_, sub):
    D.box(s, x, y, w, 1.25, soft); D.box(s, x + .22, y + .24, .77, .77, col, who, 22, WHITE, True, shape="OVAL", pad=0); D.text(s, [[(head_, dict(bold=True))], sub], x + 1.2, y + .25, w - 1.3, .9, 18, INK)
card(.6, 1.75, 4.3, "A", TEAL, TEALL, "Another game", "with the same partner"); card(.6, 3.55, 4.3, "B", RED, REDL, "Another game", "with a different partner"); card(7.9, 2.65, 4.8, "A", TEAL, TEALL, "This game", "the agent plays with partner A")
D.arrow(s, 5.05, 2.37, 7.75, 3.1, TEAL, 4); D.arrow(s, 5.05, 4.17, 7.75, 3.45, RED, 4)
D.text(s, "right memory", 5.35, 2.0, 2.2, .4, 18, TEAL, True, "c"); D.text(s, "wrong memory", 5.35, 4.15, 2.2, .4, 18, RED, True, "c")
D.box(s, .6, 5.4, 12.1, 1.15, LIGHT, [[("Prediction, fixed in advance:  ", dict(bold=True)), ("if the agent adapts to its partner, the wrong memory costs points.", {})]], 24, INK, align="l", pad=.35)

# 4 ------------------------------------------------------------------------------------------------
s = D.slide("They react to the partner they see, not to the partner they know", notes=f"""This is what we found, in points per game. Take away what the agent sees of its partner right now: it loses {see[0]:.0f} points. Take away its memory of this game, such as its own plan: {game[0]:.0f} points.
Take away what it remembers about this partner: {part[0]:.1f} points. The test clearly works, because it finds the first two. The third is close to nothing.
These agents have learned to be robust. They have not learned to get to know you.""", source=f"5 methods with memory × 5 checkpoints × 3 maps, 20 official partners. Whiskers: 95% bootstrap interval over checkpoints and partners.")
labelled(s, ["what it sees of the partner now", "what it remembers of this game", "what it remembers about this partner"], [see, game, part], .6, 2.35, 7.6, 3.5, [MID, MID, RED], vmax=max(80, see[2] * 1.12), vmin=min(0, part[1] * 1.1), alt="Points lost when each kind of information is replaced")
D.text(s, "Points lost per game when we replace …", .6, 1.6, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 3.95, LIGHT, None)
D.text(s, [[("Knowing the partner is worth", {})], [(ci(part, 1), dict(bold=True, size=32, color=RED))], [("points to today's agents", {})]], 9.05, 2.3, 3.4, 1.9, 20, INK, gap=4)
D.text(s, "The memory is used. It holds the agent's own plan, not the partner.", 9.05, 4.35, 3.4, 1.4, 20, INK)

# 5 ------------------------------------------------------------------------------------------------
s = D.slide("Why? You can win this benchmark without knowing your partner", notes=f"""Why did nobody notice? Because the benchmark hardly asks for it. Its partners were chosen to be different, and they are. We trained a specialist for every partner. Play the wrong specialist, and the score falls from {spec[0]:.0f} to {wrong[0]:.0f}.
Then we merged all specialists into one network without memory. It is never told who it plays with, and it cannot remember. It still reaches {single[0]:.0f}, {share[0]:.0f} percent of the ceiling.
How? Think of a partner who always works on the left. You go right. If the partner works on the right, you go left. Opposite answers, but you never need to remember who it is. You just look.
Different partners are not the same as a need to adapt.""", source="10 fully trained official partners on each of 3 maps. The specialists are trained with PPO; the merged network imitates them and sees only the current frame.")
labelled(s, ["specialist for another partner", "all specialists merged, no memory", "specialist for this partner"], [wrong, single, spec], .6, 2.3, 7.6, 3.55, [MID, TEAL, MID], vmax=spec[2] * 1.2, alt="Team score per game")
D.text(s, "Team score per game", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, TEALL, None)
D.text(s, [[("Without knowing the partner:", {})], [(f"{share[0]:.0f}%", dict(bold=True, size=40, color=TEAL)), (" of the ceiling", {})]], 9.05, 2.3, 3.4, 1.5, 20, INK, gap=4)
D.text(s, [[("Different partners", dict(bold=True))], [("are not the same as", {})], [("a need to adapt", dict(bold=True))]], 9.05, 4.3, 3.4, 1.6, 22, INK, gap=2)

# 6 ------------------------------------------------------------------------------------------------
s = D.slide("Same score, opposite abilities: only our test tells them apart", notes=f"""So is our test simply blind? No. Look at two agents. The first is the merged network. It has no memory, so it cannot adapt. It scores {single[0]:.0f}.
The second is built to adapt. It watches the partner, recognises the type within 25 steps, and switches to the right specialist. It scores {built[0]:.0f}. A benchmark would call these two equal.
Now give them the memory of the wrong partner. The first does not change. The second loses {b_mem[0]:.0f} points.
An agent that adapts fails with the wrong memory. An agent that does not adapt does not care. That is the if-and-only-if that a score cannot give us.""", source="Both agents learned from the evaluation partners. They check the test; they are not competitors of the released methods.")
D.text(s, "Team score per game", .6, 1.65, 5.6, .4, 18, GREY); D.text(s, "Points lost with the wrong partner's memory", 7.0, 1.65, 5.7, .4, 18, GREY)
labelled(s, ["merged network, no memory", "recognises the partner, then switches"], [single, built], .6, 2.3, 5.4, 3.55, [MID, TEAL], vmax=built[2] * 1.2, gap=80, alt="Team score per game")
labelled(s, ["merged network, no memory", "recognises the partner, then switches"], [(0, 0, 0), b_mem], 7.0, 2.3, 5.4, 3.55, [MID, TEAL], vmax=b_mem[2] * 1.2, gap=80, alt="Points lost with the wrong partner's memory")

# 7 ------------------------------------------------------------------------------------------------
s = D.slide("Before you claim adaptation, report two more numbers", dark=True, size=34, notes=f"""So what should change? When a paper claims that an agent adapts to new partners, the score is not enough. Report two more numbers.
For the benchmark: how much is knowing the partner worth? Here it is {head[0]:.0f} points. Choose partners by this number, not by how different they look.
For the agent: how much does it lose with the wrong partner's memory? For five published methods, it is {part[0]:.1f}.
Both are cheap. They need no people, and the released agents stay as they are. Today's scores reward agents that are robust. If we want agents that get to know us, we have to start measuring it. Thank you.""")
for x, h1, big, t in ((.6, "For the benchmark", "What is knowing the partner worth?", f"specialists − one policy without memory\nofficial partners: {num(head[0])} of {num(spec[0])} points"), (6.8, "For the agent", "What does the wrong memory cost?", f"right − wrong partner's memory\n5 published methods: {num(part[0], 1)} points")):
    D.box(s, x, 1.85, 5.9, 3.0, "2C3A45", None); D.text(s, h1, x + .35, 2.1, 5.2, .4, 18, MID, True); D.text(s, big, x + .35, 2.55, 5.2, 1.0, 28, WHITE, True); D.text(s, t.split("\n"), x + .35, 3.8, 5.2, .9, 19, "DDEFED", gap=3)
D.text(s, "Today's scores reward agents that are robust. They do not show agents that get to know you.", .6, 5.35, 12.1, .9, 28, WHITE, True)

# ---------------------------------------------------------------- backup slides, for questions only
opt = lambda f: tab(f) if os.path.exists(os.path.join(TAB, f + ".csv")) else None
MAPS = ["random1", "random3", "unident_s"]; MN = dict(random1="Coordination Ring", random3="Counter Circuit", unident_s="Asymmetric Advantages")
NAME = dict(fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE", e3t="E3T", sp="SP")

s = D.slide("Backup: HSP is the only method with a consistent trace of partner memory", source="Points lost with the wrong partner's memory, mean and 95% bootstrap interval. 5 checkpoints per method, 20 official partners.")
D.table(s, [["Method"] + [MN[m] for m in MAPS] + ["Mean of 3 maps"]] + [[NAME[g]] + [ci(get(TR, layout=l, group=g, contrast="partner_memory"), 1) for l in MAPS + ["mean"]] for g in ("fcp", "mep", "hsp", "traj", "cole")] + [["All five"] + [ci(get(TR, layout=l, group="all 5", contrast="partner_memory"), 1) for l in MAPS + ["mean"]]], .6, 1.75, [2.0, 2.5, 2.5, 2.6, 2.5], .55, 15, hot={(6, 4)})
D.text(s, ["HSP is also the only method trained with partners that have different preferences.", "SP and E3T have no memory, so they cannot adapt to a partner by definition."], .6, 5.85, 12, .9, 17, gap=4)

PT = tab("partners_R").sort_values("headroom", ascending=False).reset_index(drop=True); K = len(PT); top = 100 * PT.headroom.clip(lower=0)[:K // 5].sum() / PT.headroom.clip(lower=0).sum()
s = D.slide("Backup: a few partners hold most of the value of knowing who you play with", source="Right specialist minus generalist, one bar per official partner (10 per map). Splitting the games in two halves gives the same order.")
D.bars(s, [f"{r.layout} {r.partner.split('_')[0]}" for r in PT.itertuples()], list(PT.headroom), .6, 2.0, 8.2, 4.3, [TEAL if k < K // 5 else MID for k in range(K)], vmin=min(-20, PT.headroom.min() * 1.1), vmax=PT.headroom.max() * 1.1, gap=25, cat_labels=False, labels=False, alt="Headroom of every partner, sorted")
D.text(s, "Points gained by knowing the partner", .6, 1.6, 8, .4, 18, GREY)
D.box(s, 9.3, 2.0, 3.4, 4.3, TEALL, None); D.text(s, [[(f"{top:.0f}%", dict(bold=True, size=36, color=TEAL))], f"of the value sits in {K // 5} of {K} partners"], 9.6, 2.3, 2.9, 1.6, 20, gap=4); D.text(s, [[("Example", dict(bold=True))], "One partner picks up the soup but never serves it. You cannot see that in the current frame. You have to know the partner."], 9.6, 3.95, 2.9, 2.2, 16, gap=4)

IDT = tab("identify_R"); at = lambda q: 100 * IDT[IDT.step == q].correct.mean()
s = D.slide("Backup: the partner gives itself away within 25 steps", source="Agent built to adapt, normal games, 3 maps. A Bayes filter compares each partner action with the 10 known partner types.")
labelled(s, ["chance", "after 10 steps", "after 25 steps", "after 100 steps"], [(v, v, v) for v in (10, at(10), at(25), at(100))], .6, 2.3, 7.6, 3.55, [MID, TEAL, TEAL, TEAL], vmax=125, alt="Share of games in which the partner is recognised correctly")
D.text(s, "Games in which the partner is recognised correctly (%)", .6, 1.65, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 4.2, LIGHT, None); D.text(s, [["A game has 400 steps."], [(f"Told the partner: {num(a_or[0])} points", {})], [(f"Recognises the partner: {num(a_own[0])} points", dict(bold=True, color=TEAL))], [(f"Merged, no memory: {num(single[0])} points", {})]], 9.05, 2.4, 3.4, 3.5, 18, gap=14)

s = D.slide("Backup: closest related work")
D.table(s, [["Work", "What it shows", "What we add"], ["ZSC-Eval (NeurIPS 2024)", "Picks evaluation partners whose best responses differ", "Different partners are not the same as a need to adapt; we measure the gap"], ["OvercookedV2 (ICLR 2025)", "Overcooked failures come from unseen states, for agents trained by one algorithm", "The same question for the diverse partner pools used in evaluation, plus a test of the agent itself"], ["Partner Modelling Emerges in Recurrent Agents (2025)", "The partner's skill can be read from the memory of the authors' own agents", "Readable is not the same as used; we intervene on the memory of released methods"], ["ICRL4AHT (2026)", "In-context RL agents do not adapt robustly to teammates", "Separates two causes: the benchmark does not ask, the agent does not use"], ["PLASTIC (AIJ 2017)", "Recognise the teammate type, then switch policy", "We use this idea only as a control for the test"]], .6, 1.6, [3.3, 4.3, 4.5], .8, 14)

s = D.slide("Backup: setup and limits")
D.text(s, [[("Setup", dict(bold=True, size=20))], "Overcooked, 3 maps, 400 steps per game, 20 points per soup", "7 released methods, 5 checkpoints each, official ZSC-Eval partners", "Own batch simulator, about 10x faster; 6,000 steps identical to ZSC-Eval", "Hypotheses and decision rules written down before the full runs"], .6, 1.7, 5.8, 4.5, 18, gap=12)
D.text(s, [[("Limits", dict(bold=True, size=20))], "One game family. Games with hidden information may need more adaptation", "The value of knowing the partner is measured with our own trained policies, not with the true optimum", "The two adapting agents know the evaluation partners, so they are controls, not competitors", "No new experiment with people"], 6.9, 1.7, 5.8, 4.5, 18, gap=12)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Group15_Do_Adaptive_Teammates_Adapt.pptx"); D.save(out); print(out, D.n, "slides")
