"""和助教討論用的簡報:四位講者,各 5 頁,加 8 頁備用。

用法:python build.py        寫出 project/deck.json 和 project/slides/*.html(claude.ai 的 Slides 格式)
投影片上的結果都從結果表讀,不手動輸入。中文講稿從 OUTLINE.md 讀;第 2–5 頁(S2 到新題目)在 12/22 晚上改寫,不再照 OUTLINE.md,講稿寫在這裡。
project/deck.css 是手寫的樣式。
要把 Speaker 1–4 換成名字,改下面的 WHO。
"""
import html, json, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE + "/project"; REPO = os.path.normpath(HERE + "/../..")
TAB = REPO + "/experiments/claude/results/tables/"; S2 = REPO + "/experiments/results/analysis/filtered_20261215/"
os.makedirs(OUT + "/slides", exist_ok=True)
WHO = {1: "Speaker 1", 2: "Speaker 2", 3: "Speaker 3", 4: "Speaker 4"}
PART = {1: "Part I · Motivation and research questions", 2: "Part II · Memory transplantation", 3: "Part III · Benchmark headroom and validation", 4: "Part IV · Implications, replication and future work"}

INK, SOFT, MUTE, LINE, GRAY = "#16232E", "#46535F", "#66727D", "#D5DADF", "#AEB6BF"
TEAL, AMBER, AMBERT, SLATE = "#0F766E", "#D98A1F", "#9A4B00", "#5B6B7B"              # teal: uses history (HSP); amber: no memory (E3T)
NAME = dict(mep="MEP", fcp="FCP", traj="TrajeDi", hsp="HSP", e3t="E3T", cole="COLE", sp="SP")


# ------------------------------------------------------------------ numbers
def tab(f): return pd.read_csv(TAB + f + ".csv")


def get(d, **k):
    for a, b in k.items(): d = d[d[a] == b]
    assert len(d) == 1, (k, len(d)); return d.iloc[0]


def m(x, d=1):
    """number with a real minus sign, rounded half away from zero"""
    x = x + 1e-9 if x >= 0 else x - 1e-9; t = f"{x:.{d}f}"
    return (t if float(t) else f"{0:.{d}f}").replace("-", "−")


def ci(r, d=1): return f"[{m(r['lo'], d)},\u00a0{m(r['hi'], d)}]"      # no line break inside the brackets
def full(r, d=1): return f"{m(r['mean'], d)} {ci(r, d)}"


TR, MG, AD, LT, CH, PE, SW, RP, TK, DS = [tab(f) for f in ("transplant", "merged_R", "adaptive_R", "late_R", "change_R", "people_H", "switching_value", "replicate_R", "tracks_R", "distill_R_final")]
def tr(g, c="partner_memory", l="mean"): return get(TR, layout=l, group=g, contrast=c)
def mg(w, l="mean"): return get(MG, pool="R", layout=l, what=w)
def rp(p, w, K=0): return get(RP, partners=p, what=w, K=K)
def pe(w): return get(PE, layout="mean", what=w)


late, normal_hsp = get(LT, layout="mean", method="hsp", what="late"), tr("hsp"); swap = get(CH, layout="mean", method="hsp", what="new-old", bin="all")
s2val = get(SW, group="Reactive", layout="mean", what="value"); TF = TK[TK.version == "final"]
track = lambda t: get(TF, track=t, what="value"); rank = lambda t, a: int(get(TF, track=t, method=a, what="score")["rank"])
sc = pd.read_csv(S2 + "ranking/method_scores.csv"); sc = sc[sc.layout == "all_equal"]; old = {p: q.set_index("method").score for p, q in sc.groupby("pool")}; oldrank = {p: q.set_index("method")["rank"] for p, q in sc.groupby("pool")}
LG = np.load(REPO + "/experiments/claude/results/longer/random1.npz"); lg = {k: float(LG[k].mean()) for k in ("short", "merged_short", "long", "merged_long")}
MIN = tab("minimal_runs"); MIN = MIN[MIN.trained == MIN.tested]; mini = MIN.assign(memory=MIN.memory.astype(str)).groupby(["memory", "tested"]).agg(own=("own", "mean"), same=("same", "mean"), other=("other", "mean"))
own = {a: float(tr(a, "see_partner")["own"]) for a in NAME}; place = {a: i + 1 for i, a in enumerate(sorted(own, key=own.get, reverse=True))}
B = {"base": mg("best_single")["mean"], "spec": mg("specialist")["mean"], "wrong": mg("wrong")["mean"], "ppo": mg("generalist")["mean"], "share": mg("single_percent")["mean"]}

# ------------------------------------------------------------------ speaker notes, from the outline
OUTLINE = open(HERE + "/OUTLINE.md", encoding="utf-8").read()


def outline_notes(k):
    t = re.search(rf"### Slide {k:02d} —(.*?)(?=\n### Slide |\n# PART|\n# BACKUP)", OUTLINE, re.S).group(1); take = lambda a: re.search(a + r"(.*?)(?=\n\*\*[A-Z]|\n---|\Z)", t, re.S)
    time = re.search(r"\*\*Time:\*\* ([^\n]*)", t).group(1).strip(); out = [f"**{WHO[(k - 1) // 5 + 1]}｜{time}**", take(r"\*\*Speaker notes\*\*").group(1).strip()]
    for h, a in (("TA 可能會問", r"\*\*TA challenge:\*\*"), ("交棒", r"\*\*Transition to Speaker \d:\*\*"), ("最後一句", r"\*\*Closing sentence:\*\*")):
        x = take(a)
        if x: out.append(f"**{h}**\n" + re.sub(r" *\n", "\n", x.group(1).strip()))
    return out


def note(k=None, extra="", q="", text=""):
    out = outline_notes(k) if k else [text]
    if extra: out.append("**補充**\n" + extra)
    if q: out.append("**報告裡的答案**\n第 8 章 " + q)
    return html.escape("\n\n".join(out), quote=False)


# ------------------------------------------------------------------ building blocks
slides, order = {}, []


def slide(i, title, body, src, notes, k=None, backup=None):
    tag = f'<p class="who">{WHO[(k - 1) // 5 + 1]}</p><p class="eyebrow">{PART[(k - 1) // 5 + 1]}</p>' if k else f'<p class="who b">Backup {backup[0]}</p><p class="eyebrow">For questions · {backup[1]}</p>'
    order.append(i); slides[i] = f'<section id="{i}" lang="en">\n<div class="head">\n<div class="tags">{tag}</div>\n<h2>{title}</h2>\n</div>\n{body}\n<div class="foot"><p class="src">{src}</p><p class="pg"></p></div>\n<aside>{notes}</aside>\n</section>\n'


def P(x, y, w, t, s=24, c=INK, a="left", b=400, more=""): return f'<p class="pin" style="left:{x:.0f}px; top:{y:.0f}px; width:{w:.0f}px; font-size:{s}px; line-height:1.3; color:{c}; text-align:{a}; font-weight:{b};{more}">{t}</p>\n'
def box(x, y, w, h, t, s="", k=""): return f'<div class="box {k}" style="left:{x:.0f}px; top:{y:.0f}px; width:{w:.0f}px; height:{h:.0f}px"><p class="t">{t}</p>'.replace('box "', 'box"') + (f'<p class="s">{s}</p>' if s else "") + "</div>\n"
def con(x1, y1, x2, y2, c=SOFT, w=3, head="end"): return f'<x-connector x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" head="{head}" style="color:{c}; border-width:{w}px"></x-connector>\n'
def rect(x, y, w, h, c, r="0px"): return f'<div class="pin" style="left:{x:.0f}px; top:{y:.0f}px; width:{max(w, 3):.0f}px; height:{max(h, 3):.0f}px; background:{c}; border-radius:{r}"></div>\n'
def svg(w, h, label, inner): return f'<svg aria-label="{html.escape(label)}" class="pin" style="left:0px; top:0px" width="{w}" height="{h}" viewBox="0 0 {w} {h}">{inner}</svg>\n'
def ln(x1, y1, x2, y2, c=INK, w=2.5, dash=""): return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>"
def host(w, h, inner): return f'<div class="host" style="width:{w}px; height:{h}px">\n{inner}</div>'
def key(t): return f'<div class="key"><p class="key-t">{t}</p></div>'
def card(t, body, style="", k=""): return f'<div class="card {k}" style="{style}">'.replace('card "', 'card"') + (f"<h3>{t}</h3>" if t else "") + body + "</div>"
def table(rows, widths, size=26, pad="11px 16px", right=(), style=""):
    al = lambda j: "; text-align:right" if j in right else ""
    h = "".join(f'<th style="width:{w}%; padding:{pad}; background:#EEF0F2{al(j)}">{c}</th>' for j, (c, w) in enumerate(zip(rows[0], widths)))
    return f'<table style="font-size:{size}px; {style}">\n<tr>{h}</tr>\n' + "".join("<tr>" + "".join(f'<td style="padding:{pad}{al(j)}">{c}</td>' for j, c in enumerate(r)) + "</tr>\n" for r in rows[1:]) + "</table>"


def halo(f): return f("#FAFAF7", 7) + f(INK, 2.5)      # a light edge keeps the interval visible on a dark bar
def whisk(r, x0, y, s, cap=11): return halo(lambda c, w: ln(x0 + s * r["lo"], y, x0 + s * r["hi"], y, c, w) + "".join(ln(x0 + s * r[k], y - cap, x0 + s * r[k], y + cap, c, w) for k in ("lo", "hi")))
def vwhisk(r, x, y0, s, cap=11): return halo(lambda c, w: ln(x, y0 - s * r["lo"], x, y0 - s * r["hi"], c, w) + "".join(ln(x - cap, y0 - s * r[k], x + cap, y0 - s * r[k], c, w) for k in ("lo", "hi")))
v = lambda t: f"<i>{t}</i>"
def sub(a, b): return f"<i>{a}</i><sub>{b}</sub>"
say = lambda r: f"{m(r['mean'])} points (95% interval {m(r['lo'])} to {m(r['hi'])})"


# ================================================================== Speaker 1
order.append("cover")
plan = [("Motivation", "High score, but adaptive?"), ("Memory transplantation", "Who uses partner history?"), ("Benchmark headroom", "Does the test ask for it?"), ("Implications", "Ranking and replication")]
slides["cover"] = f'''<section id="cover" lang="en">
<div class="row" style="gap:60px; align-items:stretch">
<div class="col" style="width:924px; gap:24px">
<p class="eyebrow" style="font-size:26px">Group 15 · Hsin-Yi Wu · Tun-Yi Chi · Yu-Han Chiu · Ting-Xuan Wu</p>
<h1>Do “Adaptive” Teammates Really Adapt?</h1>
<p style="font-size:34px; font-weight:600; line-height:1.4">High collaboration scores do not necessarily imply history-dependent adaptation.</p>
<div class="col" style="gap:10px">
<p class="soft" style="font-size:30px">Can agents recognize and adapt to unfamiliar partners?</p>
<p class="soft" style="font-size:30px">Or do they simply react well to the current situation?</p>
</div>
</div>
{host(680, 552, '<div class="panel" style="left:0px; top:0px; width:680px; height:552px"></div>'
 + P(36, 28, 600, "Same score, different ability", 30, INK, b=700)
 + P(36, 92, 440, "Agent A only sees the current view", 26, AMBERT, b=600) + box(36, 134, 200, 84, "Current view") + box(304, 134, 150, 84, "Agent A", k="amber") + con(238, 176, 301, 176) + con(456, 176, 513, 262)
 + P(36, 250, 440, "Agent B also uses the past", 26, TEAL, b=600) + box(36, 292, 200, 84, "Current view") + box(36, 394, 200, 84, "Interaction history", k="teal") + box(304, 343, 150, 84, "Agent B", k="teal")
 + con(238, 334, 301, 368) + con(238, 436, 301, 402, TEAL, 5) + con(456, 385, 513, 312) + box(516, 212, 130, 150, "Similar team score", k="gray")
 + P(36, 498, 600, "Conceptual illustration, not measured data", 24, MUTE))}
</div>
<div class="col" style="gap:14px"><p class="soft" style="font-weight:600">One hour with the TA: four parts, about 15 minutes each, questions welcome at any time</p>
<div class="row" style="gap:20px">{"".join(f'<div class="card slim" style="flex:1; gap:4px"><p class="tagline" style="color:{SOFT}">{WHO[i + 1]}</p><p><b>{a}</b></p><p class="soft" style="font-size:24px">{b}</p></div>' for i, (a, b) in enumerate(plan))}</div></div>
<div class="foot"><p class="src">Report pp. 3, 5–6, 30. All numbers come from REPORT.pdf (2026-12-22).</p><p class="pg"></p></div>
<aside>{note(1, q="Q1、Q3")}</aside>
</section>
'''

# ------------------------------------------------------------------ slides 2-5: S2 and the way to the new question
# 12/22: written at the request of the first speaker; they replace slides 2-5 of OUTLINE.md, so their notes are here
FX = tab("s2_facts"); fx = lambda what, group, item: get(FX, what=what, group=group, item=item)
rng2 = lambda what, group: "–".join(m(x) for x in (lambda q: (q.min(), q.max()))(FX[(FX.what == what) & (FX.group == group)]["mean"]))
human_sr = FX[(FX.what == "switch_rate")]["mean"] * 100; SRH = f"{m(human_sr.min(), 0)}–{m(human_sr.max(), 0)}%"
core = pd.read_csv(S2 + "validation/core.csv"); passed = {g: int((core[g] <= 1).sum()) for g in ("R", "Stochastic", "Reactive")}; assert passed["Stochastic"] == passed["Reactive"]
PR = pd.read_csv(S2 + "iff/error_rates.csv"); pr = lambda g, who: get(PR, partner=g, layout="all", error=0.0, probe=who)
tau = pd.read_csv(S2 + "ranking/aggregation_sensitivity.csv").set_index("pool").score_first_tau; assert m(tau["R"], 3) == m(tau["S2"], 3)
gap = lambda pool: fx("score_gap", pool, "e3t-mep")


def talk(minutes, text, qa, q="", end=""):
    out = [f"**{WHO[1]}｜{minutes}**", text.strip(), "**TA 可能會問**\n" + "\n".join(f"- {a} {b}" for a, b in qa)]
    if end: out.append("**交棒**\n" + end)
    if q: out.append("**報告裡的答案**\n第 8 章 " + q)
    return html.escape("\n\n".join(out), quote=False)


mt = table([["Metric", "What it means", "Used to"],
            ["<b>Switch rate</b>", "How often the main role changes between 50-step windows", "tune the partner"],
            ["<b>Specialization</b>", "How one-sided the work is, from 0 (both roles) to 1 (one role only)", "check the partner"],
            ["<b>Persistence</b>", "How many actions in a row stay in the same role", "check the partner"],
            ["<b>Team score</b>", "20 points per delivered soup", "rank the agents"]], [23, 54, 23], 26, "9px 14px")
slide("s2-design", "S2: partners that switch roles, built to test adaptation", f'''<div class="row" style="gap:52px">
<div class="col" style="width:730px; gap:22px">
<div class="col" style="gap:4px"><h3>Purpose</h3><p>Official partners (R) never change during a game, but people switch roles. With partners that switch, we expected only agents that adapt to score high.</p></div>
<div class="card" style="padding:20px 28px; gap:4px"><h3>Version 1: Stochastic</h3><p>At every step, a 2–8% chance that another official partner takes over, whatever our agent is doing.</p></div>
<div class="card" style="padding:20px 28px; gap:4px"><h3>Version 2: Reactive</h3><p>A 4–8% base chance, higher when the other role needs help. If our agent carries a plate, the partner is more likely to fetch onions.</p></div>
<p class="soft" style="font-size:26px">Built from the 20 official partners, without training.</p>
</div>
<div class="col" style="width:882px; gap:18px">
<div class="col" style="gap:4px"><h3>Metrics</h3><p style="font-size:26px">Two roles: <b>onions</b> (fetch, fill the pot) and <b>delivery</b> (plate, soup, serve).</p></div>
{mt}
<div class="card gray" style="padding:14px 26px; gap:2px"><p style="font-size:26px"><b>Human-like</b> means: the distance to people is no larger than the distance between two random halves of the human data. 3 metrics × 3 maps give 9 checks.</p></div>
</div>
</div>''', "Report pp. 5–6, 14. Settings: S2 result files of 12/15 in our repository.", talk("3 min", f"""
S2 是我們上一階段做的隊友。官方隊友 R 整局都用同一套打法，但真人會一下拿洋蔥、一下送餐。我們當時的想法是：隊友會換工作，只有會適應的 agent 才拿得到高分。

我們沒有訓練新模型，而是重複使用每張圖的 20 個官方隊友。每一步有機率換另一個官方隊友來操作，看起來就像同一個人換了工作。有兩個版本。Stochastic 是隨機換，不管我們的 agent 在做什麼。Reactive 還會看我們的 agent 手上拿什麼：agent 拿著盤子，代表它要去送餐，隊友就比較會去拿洋蔥。

隊友做好以後，先確認它像不像真人。工作分成洋蔥和送餐兩邊，看三個指標。換邊率是多久換一次工作。分工程度是有沒有只做一邊。持續度是同一邊連續做幾次。門檻用真人自己的差異來定：把真人分兩半，兩半的差距就是門檻，隊友和真人的差距在門檻內就算過。調參數只用換邊率，另外兩個只拿來檢查。

最後才用團隊分數，去排七個 agent 的名次。""",
[("機率怎麼定的？", "用換邊率去對真人。random3 和 unident_s 是每步 8%。random1 的 Reactive 是 4%；Stochastic 是剛做洋蔥 2%、剛做送餐 4%，因為真人在洋蔥那邊待得比較久。"),
 ("Reactive 的機率提高多少？", "random1 是看到訊號就換，另外兩張圖是從 8% 變成約 13%。距離上次換至少 8 步才會觸發。"),
 ("真人會一局換二三十次嗎？", f"Reactive 內部一局換 {m(FX[(FX.what == 'member_swaps') & (FX.group == 'Reactive')]['mean'].min(), 0)}–{m(FX[(FX.what == 'member_swaps') & (FX.group == 'Reactive')]['mean'].max(), 0)} 次成員，但看得見的換工作平均是 {rng2('role_changes', 'Reactive')} 次，真人是 {rng2('role_changes', 'human')} 次。"),
 ("距離怎麼算？", "Wasserstein 距離，比較兩個分布差多遠。真人隨機分兩半 500 次，取第 95 百分位當門檻。")], q="Q5"), 2)

ht = table([["Hypothesis", "How we tested it", "Result"],
            ["<b>(a)</b> People switch roles during a game", "2019 human games: main role in one 50-step window vs. the next", f"<b>Supported.</b> It changes in {SRH} of cases"],
            ["<b>(b)</b> Official partners (R) lack this", "3 human-likeness metrics × 3 maps", f"<b>Mostly supported.</b> R passes {passed['R']} of 9 checks, each S2 version {passed['Reactive']} of 9"],
            ["<b>(c)</b> A high score means that the agent adapts", "A test agent that picks its next job at random and ignores its partner", f"<b>Not supported.</b> It still scores high in {m(100 * pr('Stochastic', 'random')['rate'])}% (Stochastic) and {m(100 * pr('Reactive', 'random')['rate'])}% (Reactive) of games"]], [30, 32, 38], 28, "10px 20px")
slide("s2-hypotheses", "The key hypothesis failed: high scores do not prove adaptation", f'''{ht}
<div class="col" style="gap:10px"><h3>We ranked seven public agents. They come in two kinds.</h3>
<div class="row" style="gap:28px">
<div class="card amber" style="flex:1; padding:16px 28px; gap:4px"><p style="font-size:30px"><b>No memory:</b> SP, E3T</p><p class="soft">Decide from the current view only</p></div>
<div class="card teal" style="flex:1; padding:16px 28px; gap:4px"><p style="font-size:30px"><b>With memory (GRU):</b> FCP, MEP, TrajeDi, HSP, COLE</p><p class="soft">Can also use what happened earlier in the game</p></div>
</div></div>
{key("Having a memory does not show that an agent uses it to know its partner.")}''', "Report pp. 5–6. High score: at least as many soups as the top quarter of human teams.", talk("3 min", f"""
教授要求新的隊友滿足三個條件，也就是我們的三個假設。

(a) 真人會換工作：成立。相鄰的兩個 50 步裡，有 {SRH} 換了主要工作。
(b) 官方隊友沒有這個特性：大致成立。9 個檢查裡 R 只過 {passed['R']} 個，兩種 S2 各過 {passed['Reactive']} 個。
(c) 高分代表會適應：不成立。我們放了一個隨機選工作的測試 agent，它完全不看隊友，還是有 {m(100 * pr('Stochastic', 'random')['rate'])}% 和 {m(100 * pr('Reactive', 'random')['rate'])}% 的對局達到高分。高分的定義是送出的湯達到真人隊伍的前四分之一。

接著是我們排名的七個 agent，都是公開的權重，沒有重訓。它們分成兩種。SP 和 E3T 沒有記憶，只看當下的畫面。另外五個有 GRU，可以用到前面發生過的事。但有記憶，不代表有用來認識隊友。這個分法下一頁馬上會用到。""",
[("R 過的是哪三格？", "都在 random3。random1 和 unident_s 全部沒過。"),
 ("S2 沒過的是哪一格？", f"unident_s 的分工程度，差距是門檻的 {m(float(core[(core.layout == 'unident_s') & (core.metric == 'SI')]['Reactive'].iloc[0]), 2)}（Reactive）和 {m(float(core[(core.layout == 'unident_s') & (core.metric == 'SI')]['Stochastic'].iloc[0]), 2)}（Stochastic）倍。換模擬種子重做，兩種合起來是 9/9，但真人資料是同一批。"),
 ("會看隊友的測試 agent 表現比較好嗎？", f"幾乎一樣。它看隊友手上拿什麼就去補另一邊，平均送出的湯是 Stochastic {m(pr('Stochastic', 'adapt')['mean_soups'])} 碗、Reactive {m(pr('Reactive', 'adapt')['mean_soups'])} 碗；隨機的是 {m(pr('Stochastic', 'random')['mean_soups'])} 和 {m(pr('Reactive', 'random')['mean_soups'])} 碗。"),
 ("怎麼知道有沒有記憶？", "直接檢查權重檔裡有沒有 GRU 的參數，不是看論文描述。")], q="Q5、Q24"), 3)

seq = ["mep", "fcp", "traj", "hsp", "e3t", "cole", "sp"]; two = dict(hsp=("#A5D2CC", TEAL), e3t=("#F2D3A0", AMBER), sp=("#F2D3A0", AMBER)); k4 = 2.0; bars = ""
for i, a in enumerate(seq):
    x, c = 8 + i * 158, two.get(a, ("#D5DADF", "#8F9AA5"))
    for j, q in enumerate(("R", "Reactive")): h = k4 * old[q][a]; bars += rect(x + j * 68, 408 - h, 64, h, c[j], "5px 5px 0px 0px") + P(x + j * 68 - 8, 408 - h - 36, 80, m(old[q][a]), 24, INK, "center", 700 if a in two else 400)
    bars += P(x - 10, 416, 152, NAME[a], 28, INK, "center", 700)
bars = svg(1120, 410, "Bar chart of points per game with official partners and with S2 Reactive partners. " + "; ".join(f"{NAME[a]} {m(old['R'][a])} and {m(old['Reactive'][a])}" for a in seq), ln(0, 408, 1110, 408, GRAY, 2)) + bars
lg4 = rect(8, 478, 28, 28, "#D5DADF", "5px") + P(46, 475, 270, "Official partners (R)", 24, SOFT) + rect(322, 478, 28, 28, "#8F9AA5", "5px") + P(360, 475, 160, "S2 Reactive", 24, SOFT) + P(530, 475, 590, "Points per game. Amber: no memory. Teal: HSP.", 24, SOFT)
hd = get(sc, pool="Reactive", method="hsp"); assert [int(oldrank[p]["e3t"]) for p in ("R", "Stochastic")] == [5, 3]
obs = lambda n, t, b, c=INK: f'<div class="col" style="gap:4px"><h3 style="color:{c}">{n}. {t}</h3><p class="soft">{b}</p></div>'
slide("s2-observations", "An agent without memory ties for first on S2 Reactive", f'''<div class="row" style="gap:40px">
<div class="col" style="width:504px; gap:26px">
{obs(1, "E3T has no memory, yet it ties for first", f"With R it is 5th. With Stochastic it is 3rd ({m(old['Stochastic']['e3t'])}; MEP has {m(old['Stochastic']['mep'])}).", AMBERT)}
{obs(2, "HSP drops the most", f"{m(hd['drop_vs_R'])} points lower than with R. We do not know why.", TEAL)}
{obs(3, "S2 is not shown to be closer to people", f"R and S2 agree equally with our human proxy (rank correlation {m(tau['S2'], 2)}).")}
</div>
{host(1120, 512, bars + lg4)}
</div>
{key("A high score on S2 does not tell us that an agent adapts to its partner.")}''', "Report pp. 5–6, 14, 26. Run of 12/15. New simulator, Reactive: MEP 164.1, FCP 164.0, E3T 163.2.", talk("2.5 min", f"""
有三個觀察。

第一，E3T 沒有記憶，在官方隊友上排第 5，在 Reactive 上卻和 MEP、FCP 並列第一。它不可能靠記得隊友來得分。
第二，HSP 掉最多，從 {m(old['R']['hsp'])} 掉到 {m(old['Reactive']['hsp'])} 分。原因到現在還不知道。
第三，S2 的排名沒有比 R 更接近真人代理。

所以在 S2 拿高分，不能說這個 agent 會適應隊友。

（提醒自己：說「並列第一」，不要說 E3T 贏。）""",
[("E3T 真的是第一嗎？", f"是並列。它只比 MEP 多 {m(gap('Reactive')['mean'])} 分，95% 區間 {ci(gap('Reactive'))}。在新的模擬器重跑也是平手。"),
 ("Stochastic 也是這樣嗎？", f"不是，E3T 在那裡排第 3，比 MEP 少 {m(-gap('Stochastic')['mean'])} 分，區間 [{m(-gap('Stochastic')['hi'])}, {m(-gap('Stochastic')['lo'])}]，包含 0。"),
 ("和真人的一致度怎麼算？", f"S5 是用真人對局訓練的代理。比較兩份排名的 Kendall τ-b，R 和 S2 都是 {m(tau['S2'], 3)}。S5 不是真人，只能當參考。"),
 ("S2 白做了嗎？", "沒有，它是好的穩健測驗。要修正的只有「S2 高分代表會適應」這句話。")], q="Q23、Q24"), 4)

qt = table([["Possible explanation", "What we ask", "How we measure it"],
            ["Agents with memory do not use it for the partner", "<b>Agent side:</b> does the agent use what it remembers about its partner?", "<b>Memory transplantation:</b> give it the memory from a game with another partner"],
            ["The test does not require knowing the partner", "<b>Benchmark side:</b> how many points is knowing the partner worth?", "<b>Adaptation headroom:</b> partner specialists vs. one policy without memory"]], [28, 33, 39], 28, "12px 20px")
slide("from-s2", "The same high score has two explanations, so we test both", f'''{qt}
{key("Our question: does a high score come from adapting to the partner, or from one robust way of playing?")}
<div class="col" style="gap:14px"><h3>How we use two words</h3>
<div class="row" style="gap:28px">
<div class="card slim" style="flex:1; padding:18px 28px; gap:4px"><p><b style="color:{AMBERT}">Reactive:</b> uses only what it sees now</p><p class="soft">“My partner holds an onion, so I fetch a plate.”</p></div>
<div class="card slim" style="flex:1; padding:18px 28px; gap:4px"><p><b style="color:{TEAL}">Adaptive:</b> also uses its history with this partner</p><p class="soft">“My partner rarely delivers, so I take over delivery.”</p></div>
</div></div>''', "Report pp. 3, 5–7. These words describe our agents. “S2 Reactive” is only the name of a partner version.", talk("2.5 min + discussion", """
S2 的結果有兩種可能的解釋。一種在 agent 這邊：有記憶的 agent 沒有把記憶用在隊友身上。另一種在測驗這邊：這個測驗本來就不需要認識隊友。

分數分不出是哪一種，所以題目變成：拿高分是因為適應了隊友，還是因為有一套對誰都有效的打法？接下來分兩邊量。Speaker 2 換掉 agent 的記憶，看它有沒有用到對隊友的記憶。Speaker 3 量認識隊友值幾分。

最後先說清楚兩個詞。Reactive 是只看當下：看到隊友拿洋蔥，我就去拿盤子。Adaptive 是還用到過去的互動：隊友一直很少送餐，所以我提前接手。後面說的適應，都是指第二種。""",
[("對眼前的隊友做反應，不也是適應嗎？", "廣義上是。我們分開講，是因為反應不需要記憶，兩種能力要用不同的方法測。"),
 ("S2 Reactive 和這裡的 reactive 一樣嗎？", "不一樣。S2 Reactive 是隊友的版本名稱，這裡說的是我們的 agent。"),
 ("原本的題目為什麼換？", "沒有丟掉，是往下問了一層。要先能量出有沒有考到適應，再談怎麼設計隊友。")], q="Q1、Q2、Q5", end='"First, if scores cannot tell us whether an agent uses partner history, can we intervene directly on its memory?"'), 5)

# ================================================================== Speaker 2
g6 = ""
for i, t in enumerate(("t − 1", "t", "t + 1")):
    x = 64 + i * 352
    g6 += box(x, 0, 236, 62, "Action", k="gray") + box(x, 124, 236, 84, "GRU", k="teal") + box(x, 262, 236, 62, "CNN + MLP", k="gray") + box(x, 378, 236, 88, "Observation", f"step {t}")
    g6 += con(x + 118, 122, x + 118, 65) + con(x + 118, 260, x + 118, 211) + con(x + 118, 376, x + 118, 327) + con(x + 239, 166, x + 349 if i < 2 else x + 320, 166, TEAL, 7) + P(x + 236, 116, 116, f'<b>{sub("h", ("t−1", "t", "t+1")[i])}</b>', 28, TEAL, "center")
g6 = con(0, 166, 61, 166, TEAL, 7) + g6
slide("gru-memory", "A recurrent agent can remember more than its partner", f'''<div class="row" style="gap:48px">
{host(1096, 470, g6)}
<div class="col" style="width:520px; gap:16px">
<h3>What can this memory hold?</h3>
<div class="card slim"><p><b>Episode progress</b></p><p class="soft">how long the pot has been cooking</p></div>
<div class="card slim"><p><b>Its own plan</b></p><p class="soft">what it was about to do</p></div>
<div class="card slim teal"><p><b>Partner behavior</b></p><p class="soft">what this partner tends to do</p></div>
</div>
</div>
<div class="row" style="gap:48px; align-items:center"><p class="math">{sub("h", "t")} = GRU( {v("f")}({sub("o", "t")}), {sub("h", "t−1")} )</p><p class="soft">64 numbers, passed from step to step. The observation has 20 spatial channels.</p></div>
{key("Removing all memory does not isolate partner-specific information.")}''', "Report pp. 8–10. The five recurrent methods share the same network structure.", note(6, q="Q42"), 6)

g7 = ""
for r, (t, c, who, kk) in enumerate((("<b>Same:</b> memory from another episode with partner A", TEAL, "with A", "teal"), ("<b>Other:</b> memory from an episode with partner B", SLATE, "with B", "slate"))):
    y = r * 222; g7 += P(0, y, 780, t, 26, INK) + P(0, y + 54, 120, "Donor", 24, SOFT, b=600) + P(0, y + 140, 120, "Receiver", 24, SOFT, b=600)
    for i in range(4): x = 122 + i * 166; g7 += box(x, y + 44, 146, 54, who, k=kk + " mini") + box(x, y + 132, 146, 54, "with A", k="mini") + con(x + 73, y + 100, x + 73, y + 129, c, 6)
t7 = table([["Condition", "Memory given to the agent", "What it sees"], ["<b>Own</b>", "Its own episode", "Normal"], [f'<b><span style="color:{TEAL}">Same</span></b>', "Another episode, same partner", "Normal"], ["<b>Other</b>", "An episode with a different partner", "Normal"], ["<b>Wipe</b>", "Zero at every step", "Normal"], ["<b>Ghost</b>", "Its own episode", "Partner’s position, orientation and held items replaced"]], [15, 38, 47], 24, "9px 14px")
eq = lambda a, b: f'{sub("J", a)} − {sub("J", b)}'
slide("transplant", "Transplant memory while leaving the actual partner unchanged", f'''<div class="row" style="gap:44px">
{host(780, 412, g7)}
<div style="width:840px">{t7}</div>
</div>
<div class="row" style="gap:24px">
<div class="card slim teal" style="flex:5"><p class="math">{sub("D", "partner")} = {eq("same", "other")}</p><p class="soft"><b>Partner-related memory.</b> Both memories are foreign; by design, only the partner differs.</p></div>
<div class="card slim" style="flex:3"><p class="math">{eq("own", "same")}</p><p class="soft">Memory of this episode</p></div>
<div class="card slim" style="flex:3"><p class="math">{eq("own", "ghost")}</p><p class="soft">The partner in view</p></div>
</div>''', f"Report pp. 10–11. J: mean points per game. The swap is repeated at every one of the 400 steps.", note(7, q="Q6、Q7、Q10、Q39"), 7)

flow = [("Public checkpoints and partners", "gray"), ("Batch simulator (C) + rebuilt PyTorch network", "gray"), ("Pick the donor’s memory at every step", "teal"), ("Raw episodes (.npz)", "gray"), ("Bootstrap analysis, then result tables", "gray")]
g8 = "".join(box(0, i * 78, 600, 54, a, k=b + " mini") + (con(300, i * 78 + 56, 300, i * 78 + 75) if i < 4 else "") for i, (a, b) in enumerate(flow))
tiles = [("3", "maps"), ("5", "checkpoints"), ("20", "partners"), ("2", "seats"), ("5", "repetitions"), ("29", "method × condition")]
x8, g8b = 0, ""
for i, (a, b) in enumerate(tiles + [("87,000", "episodes")]):
    w = 184 if i < 5 else 262 if i == 5 else 222; g8b += f'<div class="box{" dark" if i == 6 else ""}" style="left:{x8}px; top:0px; width:{w}px; height:112px"><p class="big">{a}</p><p class="s">{b}</p></div>\n' + (P(x8 + w, 34, 42, "×" if i < 5 else "=", 32, SOFT, "center") if i < 6 else ""); x8 += w + 42
slide("implementation", "Controlled implementation and 87,000 evaluation episodes", f'''<div class="row" style="gap:44px">
{host(600, 366, g8)}
<div class="col" style="width:1020px; gap:20px">
<pre>for t in range(400):
    h_in = h[donor]      # donor’s memory, same time step
    h_in[wipe] = 0
    logp, h = ego(obs, avail, h_in)
    action = sample(logp)</pre>
<p><b>Donor:</b> same checkpoint, same seat, same time step, from a normal episode.</p>
<p><b>Simulator:</b> written in C, checked against ZSC-Eval step by step for 6,000 steps.</p>
</div>
</div>
{host(1664, 112, g8b)}
<p class="soft">29 = 5 recurrent methods × 5 conditions + 2 memoryless methods × 2 conditions (own and ghost).</p>''', "Report pp. 8–11, 15–16, 27–28", note(8, q="Q25、Q29、Q38、Q40"), 8)

three = [("The partner in view", "own − ghost", tr("all 5", "see_partner"), GRAY), ("Memory of this episode", "own − same", tr("all 5", "game_memory"), GRAY), ("Partner-related memory", "same − other", tr("all 5"), TEAL)]; x0, s9 = 384, 10.4
g9 = svg(1200, 460, "Horizontal bars, points lost per game. " + "; ".join(f"{a}: {say(r)}" for a, _, r, _ in three), "".join(ln(x0 + s9 * t, 0, x0 + s9 * t, 408, LINE if t else GRAY, 2) for t in (0, 20, 40)))
g9 += "".join(rect(x0, 16 + i * 134, s9 * r["mean"], 78, c, "0px 6px 6px 0px") + P(0, 18 + i * 134, 370, a, 30, INK, b=700) + P(0, 60 + i * 134, 370, b, 24, SOFT) for i, (a, b, r, c) in enumerate(three))
g9 += svg(1200, 460, "95% intervals of the three bars", "".join(whisk(r, x0, 55 + i * 134, s9) for i, (_, _, r, _) in enumerate(three))) + "".join(P(x0 + s9 * r["hi"] + 18, 36 + i * 134, 250, f"<b>{m(r['mean'])}</b> {ci(r)}", 28, TEAL if c == TEAL else INK) for i, (_, _, r, c) in enumerate(three))
g9 += "".join(P(x0 + s9 * t - 60, 416, 120, str(t), 24, MUTE, "center") for t in (0, 20, 40)) + P(x0 + s9 * 40 + 40, 416, 300, "points lost per game", 24, MUTE)
slide("three-effects", "Current observations matter more than partner history", f'''<div class="row" style="gap:44px">
{host(1200, 460, g9)}
<div class="col" style="width:420px; gap:30px">
<div class="col" style="gap:4px"><h3>How to read it</h3><p class="soft">Three separate interventions. They are not shares that add up to the score.</p></div>
<div class="col" style="gap:4px"><h3 style="color:{TEAL}">Small, but not zero</h3><p class="soft">We expected almost no use of partner memory. The interval excludes 0, so that hypothesis did not hold.</p></div>
</div>
</div>
{key("Of the three measured effects, partner-related memory is by far the smallest.")}''', "Report pp. 17, 30–31. Mean of the five recurrent methods on three maps, with 95% bootstrap intervals.", note(9, extra="這一頁的結論句和原稿不同。原稿寫「history-dependent memory 不是主要貢獻」，但「這一局的記憶」也是歷史，而且差值有 30 分，所以只能說「和隊友有關的記憶」最小。", q="Q6、Q12"), 9)

five = sorted(("mep", "fcp", "traj", "hsp", "cole"), key=lambda a: place[a]); xa, sa, xb, sb = 190, 1.8, 706, 15.0; nth = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th", 5: "5th", 6: "6th"}
g10 = svg(1200, 470, "Two aligned bar charts. " + "; ".join(f"{NAME[a]}: score {m(own[a], 0)}, partner-related memory {say(tr(a))}" for a in five), ln(xa, 46, xa, 440, GRAY, 2) + "".join(ln(xb + sb * t, 46, xb + sb * t, 440, GRAY if t == 0 else LINE, 2) for t in (0, 10, 20)))
g10 += P(xa, 0, 420, "Team score (points per game)", 24, SOFT, b=600) + P(xb - 30, 0, 480, "Same − Other (points per game)", 24, SOFT, b=600)
for i, a in enumerate(five):
    y, c, r = 58 + i * 78, TEAL if a == "hsp" else GRAY, tr(a)
    g10 += P(0, y - 6, 190, NAME[a], 28, INK, b=700) + P(0, y + 28, 190, f"{nth[place[a]]} of 7", 24, SOFT) + rect(xa, y, sa * own[a], 54, c, "0px 6px 6px 0px") + P(xa + sa * own[a] + 12, y + 9, 80, m(own[a], 0), 28, INK, b=700)
    g10 += rect(xb, y, sb * r["mean"], 54, c, "0px 6px 6px 0px") + P(xb + sb * r["hi"] + 16, y + 9, 200, f"<b>{m(r['mean'])}</b> {ci(r)}", 26, TEAL if a == "hsp" else INK)
g10 += svg(1200, 470, "95% intervals", "".join(whisk(tr(a), xb, 85 + i * 78, sb) for i, a in enumerate(five))) + "".join(P(xb + sb * t - 40, 444, 80, str(t), 24, MUTE, "center") for t in (0, 10, 20))
s10 = 13.4; ins = "".join(P(0, i * 100, 330, a, 24, SOFT) + rect(0, 34 + i * 100, s10 * r["mean"], 40, TEAL if i == 0 else "#5FA8A0", "0px 5px 5px 0px") for i, (a, r) in enumerate((("Same time step", normal_hsp), ("20 to 80 steps old", late)))) + svg(330, 200, f"Same − Other for HSP: {say(normal_hsp)} with memory from the same time step, {say(late)} with memory 20 to 80 steps old", "".join(whisk(r, 0, 54 + i * 100, s10, 9) for i, r in enumerate((normal_hsp, late))))
slide("hsp", "HSP uses partner-related memory the most, but is not the top scorer", f'''<div class="row" style="gap:44px">
{host(1230, 480, g10)}
<div class="card" style="width:390px; box-sizing:border-box; gap:14px"><h3>Stale-memory check</h3><p class="soft" style="font-size:24px">HSP only. If two episodes with one partner were just in sync, old memory should not help.</p>{host(330, 184, ins)}<p style="font-size:26px"><b>{m(normal_hsp["mean"])}</b> falls to <b>{m(late["mean"])}</b> {ci(late)}</p></div>
</div>
{key(f"The other four recurrent methods lose only {full(tr('other 4'))} points on average.")}''', "Report pp. 17, 21–22, 24–25, 31. Ranks among all seven methods. Black lines: 95% bootstrap intervals.", note(10, q="Q7、Q8、Q9、Q12"), 10)


# ================================================================== Speaker 3
pi = lambda i: f"π<sub>{i}</sub>"; J = lambda a, b: f"{v('J')}({a}, {b})"; pp = lambda i: f"{v('p')}<sub>{i}</sub>"
cols = [("1", "1"), ("2", "2"), ("3", "3"), ("10", "10")]; X11 = [0, 176, 352, 606]
gs = P(0, 0, 766, "<b>Specialists:</b> trained with one partner each", 28) + P(0, 40, 766, "Told who the partner is, so the right one is chosen", 24, SOFT)
gg = P(0, 0, 766, "<b>Generalist:</b> one memoryless policy for all partners", 28) + P(0, 40, 766, "Not told who the partner is; sees only the current observation", 24, SOFT) + box(0, 92, 766, 76, f"Generalist {pi('g')}", k="amber")
for x, (a, _) in zip(X11, cols):
    gs += box(x, 92, 160, 76, pi(a), k="slate") + con(x + 80, 171, x + 80, 219) + box(x, 222, 160, 76, "Partner " + a, k="mini")
    gg += con(x + 80, 171, x + 80, 219) + box(x, 222, 160, 76, "Partner " + a, k="mini")
gs += P(509, 104, 100, "…", 36, SOFT, "center", 700) + P(509, 234, 100, "…", 36, SOFT, "center", 700); gg += P(509, 234, 100, "…", 36, SOFT, "center", 700)
slide("headroom", "How valuable is knowing the partner?", f'''<div class="row" style="gap:132px">
{host(766, 300, gs)}
{host(766, 300, gg)}
</div>
<div class="card" style="flex-direction:row; gap:48px; align-items:center">
<div class="col" style="width:950px; gap:8px"><h3>Adaptation headroom: the empirical value of knowing the partner</h3><p class="math" style="font-size:42px">{v("H")} = (1/{v("N")}) Σ<sub>{v("i")}</sub> [ {J("π<sub><i>i</i></sub>", "<i>p</i><sub><i>i</i></sub>")} − {J("π<sub>g</sub>", "<i>p</i><sub><i>i</i></sub>")} ]</p></div>
<p class="soft" style="flex:1">{v("J")}(π, {v("p")}): mean points per game of policy π with partner {v("p")}. {v("N")} = 10 final partners per map.</p></div>
<div class="row" style="gap:48px">
<div class="col" style="flex:1; gap:4px"><h3>What it measures</h3><p class="soft">How many points partner identity is worth on this benchmark, relative to the policies we trained.</p></div>
<div class="col" style="flex:1; gap:4px"><h3>What it is not</h3><p class="soft">A theoretical optimum, or a zero-shot score. Specialists are a measuring tool, not competitors.</p></div>
</div>''', "Report pp. 11–13, 18", note(11, q="Q13、Q14"), 11)

g12 = box(0, 72, 256, 110, "Best public E3T", "on each map") + box(330, 0, 320, 110, "10 specialists", "PPO, one partner each", "slate") + box(724, 0, 340, 110, "Specialist labels", "on states the student visits") + box(1138, 0, 220, 110, "Merged", "no memory", "amber")
g12 += box(330, 144, 320, 110, "PPO generalist", "all 10 partners, 5× steps", "amber") + box(1432, 0, 232, 254, "Stronger policy", "chosen per map", "dark")
g12 += con(259, 108, 327, 62) + con(259, 146, 327, 192) + con(653, 55, 721, 55) + con(1067, 55, 1135, 55) + con(1361, 55, 1429, 55) + con(653, 214, 1429, 214)
g12 += P(1058, 12, 86, "KL", 24, SOFT, "center", 600) + P(724, 118, 680, "DAgger: the student plays, and the current partner’s own specialist labels every state it reaches", 24, SOFT)
t12 = table([["PPO specialist", "Setting"], ["Starting point", "Best public E3T checkpoint on that map"], ["Training", "20 × 48 episodes = 384,000 steps"], ["Frozen layers", "CNN feature layers"], ["Reward", "Delivered soups only"], ["Evaluation", "New episodes, not used in training"]], [30, 70], 26, "10px 16px")
slide("comparator", "Build strong specialists and a strong memoryless comparator", f'''{host(1664, 254, g12)}
<div class="row" style="gap:40px">
<div style="width:800px">{t12}</div>
<div class="col" style="flex:1; gap:20px">
<div class="card amber" style="gap:8px"><h3>Partner identity picks the teacher only</h3><p>It is never an input to the student, and the student’s memory is reset at every step.</p></div>
<div class="col" style="gap:8px"><p><b>Specialists:</b> 30 in total, 10 partners on each of 3 maps</p><p><b>Merged network:</b> 3 training runs</p><p><b>Stronger policy:</b> merged network on random1 and random3, PPO generalist on unident_s</p></div>
</div>
</div>''', "Report pp. 11–15, 25, 27, 31", note(12, q="Q14、Q16、Q35、Q36、Q37、Q41"), 12)

four = [("Wrong specialist", "trained for another partner", B["wrong"], GRAY), ("PPO generalist", "no memory", B["ppo"], "#F2D3A0"), ("Stronger memoryless policy", "merged network or PPO, per map", B["base"], AMBER), ("Right specialist", "told who the partner is", B["spec"], SLATE)]; x13, s13 = 420, 1.85
g13 = svg(980, 300, "Horizontal bars, points per game: " + "; ".join(f"{a} {m(x, 0)}" for a, _, x, _ in four), ln(x13, 0, x13, 296, GRAY, 2))
g13 += "".join(P(0, 0 + i * 76, 400, a, 28, INK, b=700) + P(0, 34 + i * 76, 400, b, 24, SOFT) + rect(x13, 4 + i * 76, s13 * x, 58, c, "0px 6px 6px 0px") + P(x13 + s13 * x + 14, 13 + i * 76, 80, m(x, 0), 30, INK, b=700) for i, (a, b, x, c) in enumerate(four))
scene = host(752, 58, box(0, 0, 200, 58, "Partner left", k="gray mini") + con(203, 29, 227, 29) + box(230, 0, 138, 58, "Go right", k="mini") + box(384, 0, 200, 58, "Partner right", k="gray mini") + con(587, 29, 611, 29) + box(614, 0, 138, 58, "Go left", k="mini"))
slide("result-93", "A memoryless network reaches 93% of specialist performance", f'''<div class="row" style="gap:44px">
{host(980, 300, g13)}
<div class="card" style="flex:1; gap:10px; justify-content:center"><p style="font-size:92px; font-weight:700; line-height:1.05; color:{AMBERT}">{m(B["share"], 0)}%</p><p>of the right specialist’s score, with no memory and without knowing the partner</p><p style="font-size:30px"><b>Headroom: {m(mg("headroom")["mean"])}</b> {ci(mg("headroom"))} <b>points</b></p></div>
</div>
<div class="row" style="gap:28px">
<div class="card slim" style="flex:1; gap:12px; padding:18px 28px"><p><b>Different partners, but one look is enough</b></p>{scene}<p class="soft">The current view already shows which action is right.</p></div>
<div class="card slim" style="flex:1; gap:12px; padding:18px 28px"><p><b>One look is not enough</b></p><p class="soft">Partner bias10 on unident_s picks up soup but almost never delivers it. Its specialist takes the soup first.</p><p>Not knowing it: <b>85</b> points. Knowing it: <b>141</b> points.</p></div>
</div>
{key("Partner diversity is not the same as a need for adaptation.")}''', f"Report pp. 18, 25, 31. Headroom is computed from unrounded per-map results. Merged network alone: {m(mg('merged')['mean'])} points.", note(13, extra="235 是「每張圖取較強的那個無記憶 policy」：random1、random3 用合併網路，unident_s 用 PPO 通才。只看合併網路是 234.5 分。", q="Q13、Q15、Q17、Q33"), 13)

g14 = box(0, 0, 290, 96, "Partner’s action", "seen at every step") + box(362, 0, 372, 96, "Belief over 10 partners", "the agent’s only memory", "teal") + box(806, 0, 250, 96, "Above 0.8?", "confidence check") + box(1128, 0, 536, 42, "Yes: that partner’s specialist", k="slate mini") + box(1128, 54, 536, 42, "No: PPO generalist", k="amber mini")
g14 += con(293, 48, 359, 48) + con(737, 48, 803, 48) + con(1059, 38, 1125, 22) + con(1059, 58, 1125, 74)
wl, wn = mg("learned_memory"), AD[(AD.layout == "mean")].set_index("what").loc["partner_memory"]
rows14 = [("Stronger memoryless policy", "cannot remember anything", B["base"], None, AMBER), ("Infers the partner", "belief + specialists, built by us", mg("built")["mean"], wn, TEAL), ("Learned recurrent student", "never told who the partner is", mg("learned")["mean"], wl, TEAL)]
xa4, sa4, xb4, sb4 = 430, 1.35, 940, 2.6; b14 = svg(1664, 330, "Two aligned bar charts. " + "; ".join(f"{a}: normal score {m(s, 0)}, loss with the wrong partner's memory {say(r) if r is not None else 0}" for a, _, s, r, _ in rows14), ln(xa4, 44, xa4, 326, GRAY, 2) + ln(xb4, 44, xb4, 326, GRAY, 2))
b14 += P(xa4, 0, 460, "Normal score (points per game)", 24, SOFT, b=600) + P(xb4, 0, 700, "Same − Other (points per game)", 24, SOFT, b=600)
for i, (a, b, s, r, c) in enumerate(rows14):
    y = 52 + i * 94; b14 += P(0, y, 410, a, 28, INK, b=700) + P(0, y + 36, 410, b, 24, SOFT) + rect(xa4, y + 3, sa4 * s, 62, c, "0px 6px 6px 0px") + P(xa4 + sa4 * s + 14, y + 14, 80, m(s, 0), 30, INK, b=700)
    b14 += (rect(xb4, y + 3, sb4 * r["mean"], 62, c, "0px 6px 6px 0px") + P(xb4 + sb4 * r["hi"] + 18, y + 14, 300, f"<b>{m(r['mean'])}</b> {ci(r)}", 28, TEAL)) if r is not None else P(xb4 + 14, y + 14, 600, "<b>0</b> by design: its output ignores the memory", 28, INK)
b14 += svg(1664, 330, "95% intervals", "".join(whisk(r, xb4, 86 + i * 94, sb4) for i, (_, _, _, r, _) in enumerate(rows14) if r is not None))
slide("controls", "Positive controls: memory transplantation can detect adaptation", f'''<div class="col" style="gap:18px"><p><b>Our built control, “Infers the partner”:</b> it finds the right partner within 25 steps in 98% of episodes.</p>
{host(1664, 96, g14)}</div>
{host(1664, 336, b14)}
{key("Similar scores can hide very different dependence on partner memory.")}''', "Report pp. 7, 13–14, 19, 22, 25, 31. Learned student: trained once, through whole episodes (w400).", note(14, extra="原稿的表裡，學出來的 w400 沒有填平常的分數；結果表裡有，是 243 分，所以圖上補了。", q="Q12、Q28"), 14)

hid = [0, 25, 50, 75]; pv = [1.0, .75, .5, .25]; wm = [mini.loc[("True", q)] for q in pv]; nm = [mini.loc[("False", q)] for q in pv]; x15 = lambda i: 84 + i * 150; y15 = lambda t: 90 + 250 * (1 - t)
poly = lambda q, c: f'<polyline points="{" ".join(f"{x15(i)},{y15(r.own):.1f}" for i, r in enumerate(q))}" fill="none" stroke="{c}" stroke-width="5"/>' + "".join(f'<circle cx="{x15(i)}" cy="{y15(r.own):.1f}" r="9" fill="{c}"/>' for i, r in enumerate(q))
c15 = svg(700, 420, "Line chart of the normalized score against how often the partner is hidden. " + "; ".join(f"{h}% hidden: with memory {m(a.own, 2)}, without memory {m(b.own, 2)}" for h, a, b in zip(hid, wm, nm)), "".join(ln(60, y15(t), 560, y15(t), LINE, 2) for t in (0, .5, 1)) + ln(60, y15(0), 560, y15(0), GRAY, 2) + poly(nm, AMBER) + poly(wm, TEAL))
c15 += P(0, 0, 560, "Score (1 = perfect)", 24, SOFT, b=600) + "".join(P(0, y15(t) - 16, 50, f"{t:g}", 24, MUTE, "right") for t in (0, .5, 1)) + "".join(P(x15(i) - 50, 348, 100, f"{h}%", 24, INK, "center") for i, h in enumerate(hid)) + P(60, 380, 520, "How often the partner is hidden", 24, SOFT, "center")
c15 += "".join(P(x15(i) - 60, y15(r.own) + 14, 120, m(r.own, 2), 24, AMBERT, "center", 700) for i, r in enumerate(nm) if i) + "".join(P(x15(i) - 60, y15(r.own) - 46 if i else y15(r.own) + 14, 120, m(r.own, 2), 24, TEAL if i else INK, "center", 700) for i, r in enumerate(wm))
c15 += P(578, y15(wm[3].own) - 30, 122, "With memory", 24, TEAL, b=700) + P(578, y15(nm[3].own) - 30, 122, "Without memory", 24, AMBERT, b=700)
loss = [(a.same - a.other, b.same - b.other) for a, b in zip(wm, nm)]; y6 = 340
d15 = svg(394, 420, "Same minus Other in the small game. " + "; ".join(f"{h}% hidden: with memory {m(a, 2)}, without memory {m(b, 2)}" for h, (a, b) in zip(hid, loss)), ln(0, y6, 394, y6, GRAY, 2)) + P(0, 0, 390, "Same − Other", 24, SOFT, b=600)
d15 += "".join(rect(4 + i * 98, y6 - 250 * a, 44, 250 * a, TEAL, "5px 5px 0px 0px") + P(i * 98 - 8 if i else 0, y6 - 250 * a - 36, 68, m(a, 2), 24, TEAL, "center", 700) + rect(52 + i * 98, y6 - 3, 36, 3, AMBER) + P(44 + i * 98, y6 - 38, 52, m(b, 0), 24, AMBERT, "center", 700) + P(-2 + i * 98, 348, 96, f"{h}%", 24, INK, "center") for i, (h, (a, b)) in enumerate(zip(hid, loss))) + P(0, 380, 394, "How often the partner is hidden", 24, SOFT, "center")
st = "".join(box(i * 122, 44, 108, 76, str(i + 1), k="slate" if i == 1 else "dark" if i == 2 else "gray") for i in range(4)) + P(80, 0, 192, "Partner stays", 24, SLATE, "center", 700) + P(198, 126, 200, "We score here", 24, INK, "center", 700) + P(0, 0, 84, "Station", 24, SOFT, "center")
slide("minimal-game", "A controlled game separates diversity from information availability", f'''<div class="row" style="gap:40px">
<div class="col" style="width:490px; gap:18px">
{host(490, 160, st)}
<p style="font-size:26px">Four partner types, each at its own station. We score at the next one. The partner is visible with probability {v("p")}.</p>
<div class="col" style="gap:4px"><p class="math" style="font-size:32px">{v("J")}<sup>*</sup><sub>memoryless</sub> = {v("p")} + (1 − {v("p")}) / 4</p><p class="math" style="font-size:32px">{v("H")}<sup>*</sup> = 0.75 (1 − {v("p")})</p></div>
<p class="soft" style="font-size:26px">Theory for 0, 25, 50, 75% hidden: headroom {", ".join(m(.75 * h / 100 , 2) for h in hid)}</p>
</div>
{host(700, 420, c15)}
{host(394, 420, d15)}
</div>
{key("Partner diversity stays fixed; only the need for adaptation changes.")}''', "Report pp. 14–15, 21. Mean of 5 training seeds per point. Without memory, the measured score sits on the theoretical limit.", note(15, q="Q31、Q32、Q33"), 15)

# ================================================================== Speaker 4
g16 = P(0, 14, 230, "Active partner", 26, INK, b=700) + P(0, 122, 230, "Informed policy", 26, INK, b=700)
for i, (a, b) in enumerate((("Onion", "A"), ("Delivery", "B"), ("Onion", "C"), ("Delivery", "D"), ("Onion", "A"), ("Delivery", "E"))): x = 240 + i * 238; g16 += box(x, 0, 224, 62, a, k="gray mini" if i % 2 == 0 else "mini") + con(x + 112, 65, x + 112, 105) + box(x, 108, 224, 62, "Specialist " + b, k="slate mini")
neg = s2val
slide("s2-headroom", "Frequent role switching did not reward partner identity in S2 Reactive", f'''<div class="col" style="gap:14px">
{host(1664, 170, g16)}
<p class="soft">Conceptual timeline. Real S2 Reactive partners switch <b>22–37 times</b> in one 400-step episode. The informed policy is told the active partner at every step and plays its specialist.</p>
</div>
<div class="row" style="gap:28px; align-items:stretch">
<div class="card" style="width:500px; box-sizing:border-box; gap:6px; justify-content:center"><p class="tagline">Estimated S2 Reactive headroom</p><p style="font-size:64px; font-weight:700; line-height:1.15">{m(neg["mean"])} points</p><p>95% interval {ci(neg)}</p></div>
<div class="card" style="flex:1; gap:10px"><h3>What we can say</h3><p>Being told who is active did not raise the score, with the policies we have.</p></div>
<div class="card" style="flex:1; gap:10px"><h3>What we cannot say</h3><p>That knowing the partner is harmful. Our specialists were trained with partners that never switch.</p></div>
</div>
{key("With these policies, S2 Reactive does not reward knowing the partner.")}''', "Report pp. 14, 19, 23, 26. S2 Stochastic was not measured.", note(16, extra="標題加上「S2 Reactive」，因為只量了 Reactive；Stochastic 為了時間取消了。", q="Q22、Q24"), 16)

lo17, hi17 = track("robustness"), track("adaptation"); pools = [("S2 Reactive", "partners that switch", s2val, int(oldrank["Reactive"]["hsp"]), int(oldrank["Reactive"]["e3t"])), ("Low headroom", "final partners", lo17, rank("robustness", "hsp"), rank("robustness", "e3t")), ("High headroom", "final partners", hi17, rank("adaptation", "hsp"), rank("adaptation", "e3t"))]
cx = lambda i: 330 + i * 270; z17, k17 = 170, 3.3; yr = lambda r: 306 + (r - 1) * 34
g17 = svg(1040, 530, "Top: headroom of three partner pools. Bottom: ranks of HSP and E3T with the same pools. " + "; ".join(f"{a}: headroom {say(r)}, HSP rank {h}, E3T rank {e}" for a, _, r, h, e in pools), ln(190, z17, 1010, z17, GRAY, 2) + "".join(ln(190, yr(r), 1010, yr(r), "#E6E9EC", 2) for r in range(1, 8)) + "".join(f'<polyline points="{" ".join(f"{cx(i)},{yr(q[k])}" for i, q in enumerate(pools))}" fill="none" stroke="{c}" stroke-width="6"/>' + "".join(f'<circle cx="{cx(i)}" cy="{yr(q[k])}" r="17" fill="{c}"/>' for i, q in enumerate(pools)) for k, c in ((4, AMBER), (3, TEAL))))
g17 += "".join(rect(cx(i) - 56, z17 - k17 * max(r["mean"], 0), 112, k17 * abs(r["mean"]), "#A3AEB9", "5px 5px 0px 0px" if r["mean"] > 0 else "0px 0px 5px 5px") for i, (_, _, r, _, _) in enumerate(pools)) + svg(1040, 530, "95% intervals", "".join(vwhisk(r, cx(i), z17, k17) for i, (_, _, r, _, _) in enumerate(pools)))
g17 += "".join(P(cx(i) - 130, z17 - k17 * max(r["hi"], 0) - 42, 260, f"<b>{m(r['mean'])}</b> {ci(r)}", 26, INK, "center") + P(cx(i) - 134, 212, 268, f"<b>{a}</b>", 26, INK, "center") + P(cx(i) - 134, 244, 268, b, 24, SOFT, "center") for i, (a, b, r, _, _) in enumerate(pools))
g17 += P(0, 90, 180, "<b>Headroom</b> (points)", 26, INK) + P(0, 362, 170, "<b>Rank</b> among seven methods", 26, INK) + "".join(P(150, yr(r) - 15, 30, str(r), 24, MUTE, "right") for r in (1, 7)) + "".join(P(cx(i) - 19, yr(h) - 16, 38, str(h), 24, "#FFFFFF", "center", 700) + P(cx(i) - 19, yr(e) - 16, 38, str(e), 24, INK, "center", 700) for i, (_, _, _, h, e) in enumerate(pools)) + P(cx(0) - 130, yr(1) - 16, 100, "tied", 24, AMBERT, "right", 600) + P(900, yr(1) - 18, 100, "HSP", 28, TEAL, b=700) + P(900, yr(6) - 18, 100, "E3T", 28, AMBERT, b=700)
slide("ranking", "Selecting high-headroom partners can change the ranking", f'''<div class="row" style="gap:44px">
{host(1040, 530, g17)}
<div class="col" style="flex:1; gap:26px">
<div class="col" style="gap:4px"><h3>How partners were chosen</h3><p class="soft">Top and bottom 3 per map, by specialist minus merged score. The seven methods’ own scores were not used.</p></div>
<div class="col" style="gap:4px"><h3>What this does not show</h3><p class="soft">That HSP rises because of its memory.</p></div>
<div class="col" style="gap:4px"><h3>Proposal</h3><p class="soft">Report robustness-oriented and adaptation-oriented evaluation separately.</p></div>
</div>
</div>
{key("The way partners are selected can decide which method comes first.")}''', "Report pp. 19–20, 25–26. S2 ranks: original run of 12/15; E3T, MEP and FCP are nearly tied there.", note(17, q="Q18–Q21"), 17)

xs, ss = 236, 9.0; X18 = lambda t: xs + ss * (t + 5); g18 = svg(800, 392, "Shift of the HSP minus MEP gap from low-headroom to high-headroom partners. " + "; ".join(f"{K} partners per map: final partners {say(rp('final', 'shift', K))}, new versions {say(rp('mid', 'shift', K))}" for K in (3, 4, 5)), "".join(ln(X18(t), 44, X18(t), 350, INK if t == 0 else LINE, 2) for t in (0, 10, 20, 30)))
g18 += P(0, 0, 800, "Shift of the HSP − MEP gap, low to high headroom (points)", 24, SOFT, b=600); W18 = ""
for i, K in enumerate((3, 4, 5)):
    g18 += P(0, 76 + i * 102, 150, f"<b>{K} per map</b>", 26)
    for j, (p, c, n) in enumerate((("final", TEAL, "final"), ("mid", INK, "new"))):
        r, y = rp(p, "shift", K), 72 + i * 102 + j * 42; lo_, hi_ = [int(rp(p, f"HSP - MEP, {q} value", K)["hsp_rank"]) for q in ("low", "high")]
        W18 += whisk(r, X18(0), y, ss, 9).replace(INK, c) + f'<circle cx="{X18(r["mean"]):.1f}" cy="{y}" r="9" fill="{c if j == 0 else "#FAFAF7"}" stroke="{c}" stroke-width="4"/>'
        g18 += P(150, y - 16, 70, n, 24, c, b=600) + P(X18(r["hi"]) + 16, y - 16, 140, f"rank {lo_} → {hi_}", 24, c)
g18 += svg(800, 392, "95% intervals", W18) + "".join(P(X18(t) - 30, 354, 60, str(t), 24, MUTE, "center") for t in (0, 10, 20, 30))
r0, sh = rp("mid", "HSP lead vs value"), rp("mid", "shift", 3)
t18 = table([["Prediction, written before the results", "Result", "Status"], ["Higher headroom goes with a larger HSP lead", f"{v('r')} = {full(r0, 2)}", "<b>Not supported</b>"], ["The HSP − MEP gap moves toward HSP (3 partners per map)", f"+{m(sh['mean'])} {ci(sh)} points", "<b>Supported</b>"]], [44, 31, 25], 28, "18px 18px")
slide("replication", "The ranking result only partially replicated", f'''<div class="row" style="gap:44px">
<div style="width:820px">{t18}</div>
{host(800, 392, g18)}
</div>
<p><b>New partners:</b> 30 mid-training versions of the same families as the 30 final ones, so not independent new families. Their mean headroom is {full(rp("mid", "value"))} points. In their high-headroom group HSP ranks 3rd, not 1st.</p>
{key("Ranking changes are possible, but not established for other partners.")}''', "Report pp. 20, 23, 26, 35–36. Rank: HSP among seven methods, low to high headroom. With 4 or 5 per map, the new intervals include 0.", note(18, extra="原稿寫「Preregistered」。這兩個預測是在看到結果前寫進我們自己的紀錄（PREREG.md，16:21），不是在公開平台登記，所以投影片改成「written before the results」。第一個預測的「lead」，是 HSP 領先另外四種有記憶方法的分數。", q="Q18、Q28"), 18)

h = pe("headroom"); t19 = table([["Check", "What we found", "Limitation"],
    ["<b>Behavior-cloned human partners</b><br>18 people, 6 per map", f"Merged {m(pe('merged')['mean'], 0)} vs. specialists {m(pe('specialist')['mean'], 0)} ({m(pe('single_percent')['mean'], 0)}%). Headroom {full(h)} points", "The clones are not validated as human-like. No new human study"],
    ["<b>HSP, partner changed at step 200</b><br>memory swapped once", f"New vs. old partner’s memory:<br>{full(swap)} points", "Our guess that old memory hurts HSP is not supported. The cause of its large loss in S2 is unknown"],
    ["<b>Specialists trained twice as long</b><br>random1 only", f"Merged / specialist ratio: {m(100 * lg['merged_short'] / lg['short'])}% → {m(100 * lg['merged_long'] / lg['long'])}%", "The other two maps are unchecked"]], [31, 34, 35], 26, "9px 18px")
un = ["More than three maps", "Independent partner families", "Variation between training seeds", "Does memory encode partner identity?"]
slide("limits", "Supporting evidence, unresolved causes, and limitations", f'''{t19}
<div class="col" style="gap:14px"><h3>Still open</h3>
<div class="row" style="gap:20px">{"".join(f'<div class="card slim gray" style="flex:1; padding:14px 22px; justify-content:center"><p style="font-size:26px; font-weight:600">{a}</p></div>' for a in un)}</div></div>
{key("Many comparisons, no multiple-comparison correction: several results are exploratory.")}''', "Report pp. 14, 20–23, 25–29. An interval that includes 0 does not prove that there is no effect.", note(19, q="Q4、Q9、Q27、Q31"), 19)

met = [("Performance", "", "Team score " + v("J"), "How well does the pair play?", "Depends on the method", "", INK), ("The agent’s use of partner memory", "", eq("same", "other"), "Does the agent use what it remembers about this partner?", f"<b>{m(tr('all 5')['mean'])}</b> {ci(tr('all 5'))} points", "teal", TEAL), ("The benchmark’s demand", "", eq("specialist", "memoryless"), "Does knowing the partner pay off on this test?", f"<b>{m(mg('headroom')['mean'])}</b> {ci(mg('headroom'))} points", "slate", INK)]
c20 = "".join(f'<div class="card {k}" style="flex:1; gap:10px{"; background:#DFE4EA; border-color:#5B6B7B" if k == "slate" else ""}"><p class="tagline" style="color:{c}">{a}</p><p class="math"><b>{f}</b></p><p class="soft">{q}</p><p style="font-size:30px">{e}</p></div>' for a, b, f, q, e, k, c in met)
slide("takeaway", "Report both capability and demand, not just scores", f'''<div class="row" style="gap:24px; align-items:stretch">{c20}</div>
{key("Good coordination is not sufficient evidence of history-dependent adaptation.")}
<div class="row" style="gap:24px; align-items:stretch">
<div class="card" style="flex:3; gap:14px"><h3>Next steps</h3>
<div class="row" style="gap:36px"><div class="col" style="flex:1; gap:10px"><p>Independent partners and seeds</p><p>Stronger specialist validation</p></div><div class="col" style="flex:1; gap:10px"><p>Probing the memory</p><p>Tasks with hidden intentions</p></div></div></div>
<div class="card" style="flex:2; gap:12px; background:#1F2D3A; border-color:#1F2D3A; justify-content:center"><p class="tagline" style="color:#D5DADF">Question for the TA</p><p style="font-size:34px; font-weight:700; line-height:1.35; color:#FAFAF7">Which validation should we prioritize before the final report?</p></div>
</div>''', "Report pp. 22, 28–29. The two new numbers answer different questions; do not divide one by the other.", note(20, q="Q3、Q34"), 20)


# ================================================================== backup
def ul(rows, size=26, gap=12): return f'<ul style="font-size:{size}px">' + "".join(f'<li style="margin-bottom:{gap}px">{x}</li>' for x in rows) + "</ul>"


t = table([["Method", "How it was trained", "Public checkpoint has memory?"], ["<b>SP</b>", "With a copy of itself (self-play)", "No"], ["<b>E3T</b>", "With a mixture of its own policy and random actions", "No"], ["<b>FCP</b>", "With a self-play population, saved at three stages of training", "Yes"], ["<b>MEP</b>", "With a population kept diverse by a maximum-entropy bonus", "Yes"], ["<b>TrajeDi</b>", "With a population rewarded for different trajectories", "Yes"], [f'<b><span style="color:{TEAL}">HSP</span></b>', "With a population that has diverse hidden preferences", "Yes"], ["<b>COLE</b>", "Mostly with the partners it currently coordinates with worst", "Yes"]], [14, 58, 28], 26, "7px 16px")
slide("b1-methods", "Seven evaluated methods and the official partner pool", f'''{t}
<div class="row" style="gap:28px">
<div class="card" style="flex:1; gap:8px"><h3>Official partners (R)</h3><p style="font-size:26px">20 per map: 10 hidden preferences × 2 versions, fully trained (final) and mid-training (mid). They are memoryless and never change during an episode.</p></div>
<div class="card" style="flex:1; gap:8px"><h3>Public checkpoints</h3><p style="font-size:26px">5 training seeds per method, released with ZSC-Eval, not retrained. We checked for memory in the weight files themselves.</p></div>
</div>''', "Report pp. 4–6", note(text="**Backup B1｜被問到「這些方法差在哪」或「隊友從哪裡來」時用**\n先說有沒有記憶：SP、E3T 沒有，其他五個有 GRU。再說隊友：每張圖 20 位，是 10 種偏好各有完整訓練和半訓練兩個版本。\n不要說「有 GRU 就會適應」，那正是第 2 部分要測的事。"), backup=("B1", WHO[1]))

om = ["mep", "fcp", "traj", "hsp", "e3t", "cole", "sp"]
t = table([["Points per game", "Original", "Ours (C)"]] + [[f"<b>{NAME[a]}</b>", m(old["R"][a]), m(own[a])] for a in om], [44, 28, 28], 26, "8px 16px", right=(1, 2))
slide("b2-simulator", "Simulator equivalence and exact episode count", f'''<div class="row" style="gap:48px">
<div class="col" style="width:1040px; gap:24px">
<div class="card" style="gap:6px"><p class="math" style="font-size:32px">3 × 5 × 20 × 2 × 5 × (5 × 5 + 2 × 2) = <b>87,000</b> episodes</p><p class="soft" style="font-size:24px">maps × checkpoints × partners × seats × repetitions × (recurrent methods × 5 conditions + memoryless methods × 2)</p></div>
{ul(["<b>Same rules, same order:</b> interactions by player slot, then simultaneous movement and collisions, then the cooking timer.", "<b>Same quirk:</b> the original merges object lists, so some objects disappear from the observation. We kept this, because the agents were trained with it.", "<b>Step-by-step check:</b> 6,000 steps of observations, available actions, rewards, events and action probabilities (tolerance 1e−4). All agree.", "<b>Intervals:</b> bootstrap over checkpoints and partner families; final and mid versions of one family stay together. 2.5th to 97.5th percentile.", "<b>Own, Same and Other</b> are independent episodes, so the difference also contains episode-level luck."])}
</div>
<div class="col" style="width:576px; gap:14px"><h3>Normal scores with official partners</h3>{t}<p class="soft" style="font-size:24px">The two never differ by more than 1.4 points</p></div>
</div>''', "Report pp. 8–11, 15–16", note(text="**Backup B2｜被問到「自己寫的模擬器可信嗎」或「87,000 怎麼來」時用**\n先給結論：同樣的動作餵給兩個環境，6,000 步逐步比對，全部一致；七個方法的平均分數最多差 1.4 分。\n再給算式：每張圖、每個 checkpoint、每位隊友、兩個座位、各 5 局。\n統計單位是 checkpoint 和隊友家族，不是單局。", q="Q25、Q29、Q39、Q40"), backup=("B2", WHO[2]))

hs = tr("hsp", "game_memory")
t = table([["Alternative explanation", "Check, or honest answer"], ["Two episodes with the same partner are simply in sync", f"HSP with memory from 20 to 80 steps earlier: still {full(late)} points, instead of {m(normal_hsp['mean'])}"], ["HSP simply depends more on any memory", f"Partly true. Own − Same is {m(hs['mean'])} for HSP. The partner part is about 19% of its total, and 8 to 12% for the others"], ["The memory does not fit the current view", "Donors are normal episodes with the same agent, seat and time step. This helps, but does not guarantee a familiar input"], ["The agent remembers recent behavior, not identity", "Not settled. The probing program is written but was not run"], ["One swap after a partner change should then hurt", f"No clear effect at step 200: {full(swap)} points"]], [36, 64], 26, "8px 18px")
slide("b3-identify", "What memory transplantation does and does not identify", f'''{t}
<div class="key"><p><b>Same − Other is the effect of one specific intervention.</b> It is not the exact benefit of adaptation, and not a formal lower bound: a wrong memory can also do extra harm. The stale-memory and one-swap checks used HSP only.</p></div>''', "Report pp. 14, 21–25, 27", note(text="**Backup B3｜被問到「你們測到的真的是隊友嗎」時用**\n先承認它是一個介入的差別，不是「適應讓它多拿幾分」。錯的記憶可能造成額外傷害，所以不要說它是下限，也不要說它是精確的好處。\n最強的檢查是舊記憶：進度對不上，HSP 還是少 9.5 分。\n最弱的地方是 probing 沒有跑，所以不知道它記得的是身分還是最近的行為。", q="Q6–Q10、Q12"), backup=("B3", WHO[2]))

t = table([["PPO", "Specialist", "Generalist"], ["Partners", "1", "all 10 on the map"], ["Episodes per iteration", "48", "160"], ["Iterations", "20", "30"], ["Environment steps", "384,000", "1,920,000"]], [42, 26, 32], 26, "9px 16px")
slide("b4-settings", "PPO and distillation settings", f'''<div class="row" style="gap:44px">
<div class="col" style="width:800px; gap:22px">
{t}
{ul(["<b>Discount and advantage:</b> γ = 0.99, GAE λ = 0.95", "<b>Update:</b> clip 0.2, entropy 0.005, 6 epochs, batch 1024, gradient clip 0.5, learning rate 1e−3 (actor and critic)", "<b>Networks:</b> CNN frozen; dense layers and output trained; critic 128–128–1", "<b>Restart rule,</b> fixed before the comparison: if the final score is below 90% of the peak or below the start, rerun with 3e−4. The best training checkpoint is kept."], 26, 10)}
</div>
<div class="card" style="flex:1; gap:14px"><h3>Merged memoryless network</h3>
{ul(["<b>DAgger-style data:</b> 12 rounds; each round has 10 partners × 24 games × 400 steps = 96,000 states", "<b>Memory of the data:</b> the latest 3 rounds", "<b>Loss:</b> KL from the teacher’s to the student’s action distribution, 6 epochs per round", "<b>Teacher:</b> the current partner’s own specialist. Partner identity only selects this teacher", "<b>Student:</b> sees the current observation; hidden state reset at every step", "<b>Training runs:</b> 3, with 234.6, 233.9 and 234.9 points"], 26, 12)}</div>
</div>''', "Report pp. 11–13, 18", note(text="**Backup B4｜被問到訓練設定時用**\n常見的追問：\n- 為什麼凍結 CNN：在沒有 GPU 的筆電上才練得動。\n- 為什麼不用 reward shaping：起點 E3T 已經會送湯，中間獎勵可能讓專家去追別的目標。\n- 專家會不會太像：拿錯專家只剩 106 分，拿對是 253 分。\n弱點：沒有試過別的起點，每位專家只訓練一次。", q="Q35、Q36、Q41"), backup=("B4", WHO[3]))

rows = [[l] + [m(mg(w, l)["mean"], 0) for w in ("specialist", "merged", "generalist")] + [full(mg("headroom", l))] for l in ("random1", "random3", "unident_s")] + [["<b>Mean</b>"] + [f'<b>{m(mg(w)["mean"], 0)}</b>' for w in ("specialist", "merged", "generalist")] + [f'<b>{full(mg("headroom"))}</b>']]
t = table([["Points per game", "Right specialist", "Merged", "PPO generalist", "Headroom (95% interval)"]] + rows, [22, 19, 15, 19, 25], 28, "11px 18px", right=(1, 2, 3, 4))
t2 = table([["random1, new episodes", "Specialist", "Merged", "Ratio"], ["20 iterations (used in the talk)", m(lg["short"]), m(lg["merged_short"]), m(100 * lg["merged_short"] / lg["short"]) + "%"], ["40 iterations", m(lg["long"]), m(lg["merged_long"]), m(100 * lg["merged_long"] / lg["long"]) + "%"]], [46, 18, 18, 18], 28, "11px 18px", right=(1, 2, 3))
slide("b5-maps", "Headroom by map, and the training-length check", f'''{t}
<p class="soft">Headroom uses the stronger memoryless policy on each map and unrounded results.</p>
<div class="row" style="gap:40px; align-items:center">
<div style="width:1010px">{t2}</div>
<div class="col" style="flex:1; gap:8px"><h3>Rule written before the check</h3><p style="font-size:26px">If the ratio moves by at most 3 percentage points, the conclusion stays. It moved by 0.9.</p><p class="soft" style="font-size:26px">Specialists still improved by {m(lg["long"] - lg["short"], 0)} points, so their score is not an upper limit. Only this map was checked.</p></div>
</div>''', "Report pp. 18, 25, 31, 36", note(text="**Backup B5｜被問到「93% 是不是因為專家沒練好」或「每張圖各是多少」時用**\n先說規則是先寫好的：比例變動在 3 個百分點以內就維持結論，實際變動 0.9。\n再主動承認：專家多練一倍還進步 22 分，所以專家分數不是理論上限；另外兩張圖沒有做。", q="Q13、Q26"), backup=("B5", WHO[3]))

lead = get(TF, track="adaptation", method="mep", what="hsp_lead"); ph = lambda t: get(TF, track=t, method="hsp", what="partner_memory")
t = table([["Partners per map", "30 final partners", "30 mid versions"]] + [[str(K), full(rp("final", "shift", K)), full(rp("mid", "shift", K))] for K in (3, 4, 5)], [30, 35, 35], 26, "12px 16px", right=(1, 2))
slide("b6-ranking", "Why rankings are not causal evidence about memory", f'''<div class="row" style="gap:44px">
<div class="col" style="width:880px; gap:24px">
{ul([f"With high-headroom final partners, HSP leads MEP by <b>{full(lead)}</b> points. The interval covers checkpoints only.", f"HSP’s partner memory is worth about the same in both groups: <b>{m(ph('adaptation')['mean'], 0)}</b> points with high-headroom and <b>{m(ph('robustness')['mean'], 0)}</b> with low-headroom partners. So memory alone does not explain the rise.", "HSP was trained with preference-driven partners, as the evaluation partners were. The public code should exclude those exact partners, but the training lists were not released.", "The mid versions belong to the same families, so they are not independent evidence."], 28, 16)}
</div>
<div class="col" style="width:740px; gap:14px"><h3>Shift of the HSP − MEP gap, low to high headroom</h3>{t}<p class="soft" style="font-size:24px">Points per game with 95% intervals. Two of the three intervals for the mid versions include 0.</p></div>
</div>
{key("HSP’s memory may matter, but similarity to its training partners is not ruled out.")}''', "Report pp. 20, 25–26", note(text="**Backup B6｜被問到「HSP 第一是因為它會認人嗎」時用**\n直接回答：我們沒有證明。\n支持的線索：領先 MEP 12 分，而它對這些隊友的記憶值 18 分。\n反對的線索：同一份記憶在低 headroom 的隊友上也值 22 分，所以解釋不了為什麼只在這一組特別好。\n另一個可能是它的訓練隊友和評估隊友屬於同一類。", q="Q19–Q21"), backup=("B6", WHO[4]))

t = table([["Hypothesis, written before the results", "Outcome", "Evidence"], ["<b>H1</b> Recurrent methods gain almost nothing from adapting", "<b>Not supported</b>", f"Same − Other is {full(tr('all 5'))} points, not 0. The original ratio rule (upper limit below 10%) was badly defined"], ["<b>H2</b> The intervention detects real effects of the partner", "<b>Supported</b>", f"Replacing the partner in view costs {full(tr('all 5', 'see_partner'))} points"], ["<b>H3</b> The official benchmark has headroom", "<b>Supported, but small</b>", f"{full(mg('headroom'))} points, about 7% of the specialist score"], ["<b>H4</b> Memory reveals the partner better than the current view", "<b>Not tested</b>", "The program is written; it was dropped for time"], ["<b>H5</b> An agent built to adapt passes the test and beats a single policy", "<b>Supported</b>", f"Loses {m(wn['mean'])} points with the wrong memory; beats the stronger memoryless policy by {full(mg('built_gain'))}"]], [38, 18, 44], 26, "8px 18px")
slide("b7-hypotheses", "Hypotheses and evidence status", f'''{t}
<div class="col" style="gap:14px"><p>Everything else is exploratory unless marked. There is no multiple-comparison correction.</p>
<p class="soft">Appendix C of the report lists every change to the plan. The plan is our own log, not a public registration.</p></div>''', "Report pp. 7, 22–23, 26–27, 33–36", note(text="**Backup B7｜被問到「哪些是事先寫好的」時用**\n主假設 H1 不成立，要主動講。H2、H3、H5 成立，H3 的量很小。H4 沒有測。\nH1 原本用「適應率」當判準，後來發現它不是真正的比例：錯的記憶會造成傷害，不只是少拿好處，所以改成兩個數字分開報。\n逐方法的比較、HSP 的解釋、名次，都是看到結果之後才做的。", q="Q27、Q28"), backup=("B7", "all speakers"))

slide("b8-next", "Next experiments and reproducibility", f'''<div class="row" style="gap:44px">
<div class="col" style="width:930px; gap:16px"><h3>In order of priority</h3>
<ol style="font-size:27px">
<li>Train the merged network for the mid versions from scratch, with several seeds; then test partners from new, independent families.</li>
<li>Repeat the specialists and the learned controls with several seeds.</li>
<li>Repeat the training-length check on the other two maps.</li>
<li>Run the probing program: partner identity from the memory vs. from the current view, split by episode.</li>
<li>Run the stale-memory check for the other four recurrent methods.</li>
<li>Later: tasks with hidden partner intentions, and new experiments with people.</li>
</ol></div>
<div class="col" style="width:690px; gap:16px"><h3>Rerun everything</h3>
<pre>cd experiments/claude
python verify_sim.py
./pipeline.sh
python behaviour.py &amp;&amp; python minimal.py
./make.sh</pre>
<p class="soft" style="font-size:26px">One laptop with 6 cores and no GPU: about 3 hours for all experiments. Finished parts are skipped.</p>
<p class="soft" style="font-size:26px">Each experiment stores every single episode, so the statistics can be redone without new runs.</p></div>
</div>
{key("Before the final report (12/30), we suggest steps 1 to 4.")}''', "Report pp. 28–29, 33–36", note(text="**Backup B8｜被問到「接下來做什麼」或「別人能不能重跑」時用**\n報告前建議做 1 到 4；5 也不難，但排在後面。\n第 1 項分兩步：先把量尺做準（同一批對局，只能去掉雜訊，不算新證據），再練新的偏好隊友，那才是新證據。\n助教如果有不同的優先順序，就照助教的建議改。", q="Q34，第 9 章的表"), backup=("B8", WHO[4]))


# ------------------------------------------------------------------ write
idx = {"v": 5, "createdOnFiles": {"v": 1, "at": "2026-12-22T09:28:40Z"}, "lists": "css", "format": {"v": 1, "shared": ["project/deck.css"]}, "title": "Do “Adaptive” Teammates Really Adapt? Group 15 discussion with the TA", "cover": "cover", "order": order,
       "sections": {k: {"description": d, "start": s} for k, d, s in (("part1", "Speaker 1: what S2 was built to test, its three hypotheses, what we observed, and the question it led to", "cover"), ("part2", "Speaker 2: memory transplantation, how it is built, and what the public agents lose", "gru-memory"), ("part3", "Speaker 3: what knowing the partner is worth, the 93% result, and the positive controls", "headroom"), ("part4", "Speaker 4: back to S2, the ranking, the partial replication, limits and next steps", "s2-headroom"), ("backup", "Backup slides, only if the TA asks", "b1-methods")) if s in slides},
       "faces": {"inter": {"family": "Inter", "href": "https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,400..700;1,400..700&display=swap"}, "space-grotesk": {"family": "Space Grotesk", "href": "https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500..700&display=swap"}, "jetbrains-mono": {"family": "JetBrains Mono", "href": "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400..700&display=swap"}}, "designSystems": []}
json.dump(idx, open(OUT + "/deck.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for f in os.listdir(OUT + "/slides"):
    if f[:-5] not in slides: os.remove(f"{OUT}/slides/{f}")
for i, h in slides.items(): open(f"{OUT}/slides/{i}.html", "w", encoding="utf-8").write(h)
print(len(slides), "slides")
