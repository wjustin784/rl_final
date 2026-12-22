"""Builds the 5-minute deck. Every result number is read from experiments/claude/results/tables."""
import os, sys
import pandas as pd
from kit import *
HERE = os.path.dirname(os.path.abspath(__file__)); TAB = os.path.join(HERE, "..", "experiments", "claude", "results", "tables")
D = Deck()
tab = lambda f: pd.read_csv(os.path.join(TAB, f + ".csv"))


def get(t, **k):
    for a, b in k.items(): t = t[t[a] == b]
    assert len(t) == 1, (k, len(t)); r = t.iloc[0]; return float(r["mean"]), float(r.lo), float(r.hi)


ci = lambda v, d=0: f"{v[0]:.{d}f} [{v[1]:.{d}f}, {v[2]:.{d}f}]".replace("-", "−")
num = lambda x, d=0: f"{x:.{d}f}".replace("-", "−")
TR, SP, AD = tab("transplant"), tab("specialist_R"), tab("adaptive_R")
see, game, part = [get(TR, layout="mean", group="all 5", contrast=c) for c in ("see_partner", "game_memory", "partner_memory")]
rel, gen, spec, head = [get(SP, layout="mean", what=w) for w in ("best_released", "generalist", "specialist", "headroom")]
a_own, a_gen, a_same, a_other, a_part, a_gain, a_or = [get(AD, layout="mean", what=w) for w in ("own", "generalist", "same", "other", "partner_memory", "gain", "oracle")]
rate = 100 * part[0] / head[0]; rate_hi = 100 * part[2] / head[0]


def labelled(s, cats, v, x, y, w, h, colors, vmax, vmin=0, size=17, big=30, gap=60, notes=None, alt=None):
    """column chart, our own two-line labels under the bars and big values above the whiskers"""
    D.bars(s, cats, [a[0] for a in v], x, y, w, h, colors, [a[1] for a in v], [a[2] for a in v], vmax=vmax, vmin=vmin, gap=gap, cat_labels=False, alt=alt)
    cw = w / len(v)
    for i, a in enumerate(v):
        px = x + cw * i; top = y + h * (1 - (max(a[2], a[0]) - vmin) / (vmax - vmin))
        D.text(s, num(a[0], 1 if abs(a[0]) < 10 else 0), px, top - .62, cw, .5, big, RED if colors[i] == RED else (TEAL if colors[i] == TEAL else INK), True, "c")
        D.text(s, cats[i], px + .08, y + h + .08, cw - .16, .9, size, INK, colors[i] in (RED, TEAL), "c")


# 1 ------------------------------------------------------------------------------------------------
s = D.slide("Do “adaptive” teammates adapt?", dark=True, size=54, number=False, notes="""Imagine cooking with a stranger. After two orders you know what they are like: they always fetch the onions and never the plates. So you change what you do.
Several well-known AI teammates are described as adaptive. We asked a simple question: do they really adapt to the person, or rather the partner, in front of them?""")
s.shapes.title.top = Inches(2.35); s.shapes.title.height = Inches(1.2)
D.text(s, "A causal test for ad-hoc teamwork, and what a single score hides", .6, 3.6, 11.5, .6, 26, "DDEFED")
D.text(s, "Group 15   Hsin-Yi Wu · Tun-Yi Chi · Yu-Han Chiu · Ting-Xuan Wu", .6, 6.35, 11.5, .4, 18, MID)

# 2 ------------------------------------------------------------------------------------------------
s = D.slide("Our test of adaptation was topped by an agent that cannot remember", notes="""Here is the puzzle that started this. The game is Overcooked: two cooks, one kitchen, a shared score. A good teammate should adjust to a cook it has never met.
We built partners that change roles during the game the way real people do, to reward agents that adapt. The winner was E3T. It moved from fifth to first, level with MEP.
But the released E3T has no memory. It decides from the current frame only. It cannot learn anything about its partner over time. So a high score did not mean what we wanted it to mean.""", source="Our earlier runs: 16,800 games, 7 methods, 5 checkpoints each, 3 maps. Reactive partners: E3T 169.1, MEP 168.4 points.")
R0 = ["MEP", "FCP", "TrajeDi", "HSP", "E3T", "COLE", "SP"]; R1 = ["E3T", "MEP", "FCP", "TrajeDi", "COLE", "HSP", "SP"]
D.text(s, "Official partners", .6, 1.75, 2.6, .4, 17, GREY, True, "c"); D.text(s, "Partners that switch roles like people", 4.35, 1.5, 2.9, .65, 17, GREY, True, "c")
yy = lambda i: 2.3 + .62 * i
for m in R0:
    i, j = R0.index(m), R1.index(m); hot = m == "E3T"
    D.arrow(s, 3.05, yy(i) + .24, 4.55, yy(j) + .24, RED if hot else MID, 4 if hot else 1.5)
for lst, x in ((R0, .85), (R1, 4.6)):
    for i, m in enumerate(lst): D.box(s, x, yy(i), 2.15, .48, RED if m == "E3T" else LIGHT, f"{i+1}   {m}", 17, WHITE if m == "E3T" else INK, m == "E3T")
D.box(s, 7.95, 2.3, 4.75, 1.85, REDL, [[("E3T sees only the current frame.", dict(bold=True))], "It cannot learn who it is playing with."], 22, INK, align="l", pad=.3, gap=6)
D.text(s, [[("A score says who wins.", dict(bold=True))], [("It does not say why.", dict(bold=True))]], 7.95, 4.55, 4.75, 1.2, 28, INK)

# 3 ------------------------------------------------------------------------------------------------
s = D.slide("The test: give the agent someone else’s memory", notes="""So we need a test that looks inside. Five of the seven methods do have a memory. We let the agent play with partner A, but at every step we replace its memory.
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
D.text(s, [[("Knowing the partner is worth", {})], [(ci(part, 1), dict(bold=True, size=32, color=RED))], [("points to today’s agents", {})]], 9.05, 2.3, 3.4, 1.9, 20, INK, gap=4)
D.text(s, "The memory is used. It holds the agent’s own plan, not the partner.", 9.05, 4.35, 3.4, 1.4, 20, INK)

# 5 ------------------------------------------------------------------------------------------------
s = D.slide("There is a lot to gain from knowing your partner", notes=f"""Maybe there is nothing to gain? We checked. For each partner we trained a specialist, and for all partners together one generalist, which got five times as much training.
The best released agent scores {rel[0]:.0f}. Practice with this kind of partner brings the generalist to {gen[0]:.0f}. Knowing exactly which partner it is brings the specialists to {spec[0]:.0f}.
So knowing your partner is worth {head[0]:.0f} points here. Today's agents collect about {rate:.0f} percent of that.""", source="10 fully trained official partners on each of 3 maps. The generalist and the specialists start from the same policy; the generalist gets 5× the training of one specialist.")
labelled(s, ["best released agent", "one generalist for all partners", "one specialist per partner"], [rel, gen, spec], .6, 2.2, 7.6, 3.65, [MID, MID, TEAL], vmax=spec[2] * 1.2, alt="Team score per game")
D.text(s, "Team score per game", .6, 1.6, 7.6, .4, 18, GREY)
D.box(s, 8.75, 2.0, 3.95, 3.95, TEALL, None)
D.text(s, [[("Knowing which partner it is", {})], [(f"+{head[0]:.0f} points", dict(bold=True, size=36, color=TEAL))], [(f"95% interval {num(head[1])} to {num(head[2])}", dict(size=16, color=GREY))]], 9.05, 2.3, 3.4, 1.9, 20, INK, gap=4)
D.text(s, [[("Today’s agents collect ", {}), (f"{rate:.0f}%", dict(bold=True, color=RED)), (" of it.", {})]], 9.05, 4.5, 3.4, 1.2, 24, INK)

# 6 ------------------------------------------------------------------------------------------------
s = D.slide("An agent that does adapt fails without the right memory, as it should", notes=f"""Does our test recognise real adaptation when it exists? We built an agent that adapts on purpose. It watches how the partner acts, works out which known type it is, and switches to the matching specialist.
Give it the wrong partner's memory and it loses {a_part[0]:.0f} points. The released agents lose {part[0]:.1f}. And adapting pays: it scores {a_own[0]:.0f}, against {a_gen[0]:.0f} for the generalist.
So the test separates agents that adapt from agents that do not. That is the if-and-only-if that a score alone could not give us.""", source="The adaptive agent knows the 10 partner types in advance. It is a control for the test, not a new state-of-the-art method.")
labelled(s, ["5 released methods with memory", "agent built to adapt"], [part, a_part], .6, 2.3, 5.6, 3.55, [RED, TEAL], vmax=a_part[2] * 1.2, vmin=min(0, part[1] * 1.1), gap=80, alt="Points lost with the wrong partner's memory")
D.text(s, "Points lost with the wrong partner’s memory", .6, 1.6, 5.9, .4, 18, GREY)
labelled(s, ["generalist", "agent built to adapt", "told the partner"], [a_gen, a_own, a_or], 7.0, 2.3, 5.7, 3.55, [MID, TEAL, MID], vmax=a_or[2] * 1.2, big=26, alt="Team score per game")
D.text(s, "Team score per game", 7.0, 1.6, 5.7, .4, 18, GREY)

# 7 ------------------------------------------------------------------------------------------------
s = D.slide("Report two more numbers next to every score", dark=True, size=38, notes=f"""So what should change? When a paper claims that an agent adapts to new partners, the score is not enough. Report two more numbers.
For the benchmark: how much is knowing the partner worth? If the answer is zero, the benchmark cannot show adaptation. For the agent: how much does it lose with someone else's memory?
Both are cheap. They need no people and no retraining of the agent, and our code runs on a laptop. The next step for the field is clear: the points are there, and nobody is collecting them. Thank you.""")
for x, col, h1, big, t in ((.6, "2C3A45", "For the benchmark", "How much is knowing the partner worth?", f"specialists − generalist\nofficial partners: {head[0]:.0f} points"), (6.8, "2C3A45", "For the agent", "How much does the wrong memory cost?", f"right − wrong partner’s memory\nreleased agents: {part[0]:.1f} points")):
    D.box(s, x, 1.85, 5.9, 3.0, col, None); D.text(s, h1, x + .35, 2.1, 5.2, .4, 18, MID, True); D.text(s, big, x + .35, 2.55, 5.2, 1.0, 28, WHITE, True); D.text(s, t.split("\n"), x + .35, 3.8, 5.2, .9, 19, "DDEFED", gap=3)
D.text(s, "The points for adapting are there. Today’s “adaptive” agents do not collect them.", .6, 5.35, 12.1, .9, 28, WHITE, True)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "Group15_Do_Adaptive_Teammates_Adapt.pptx"); D.save(out); print(out, D.n, "slides")
