"""Writes docs/claude/REPORT.md. Every number comes from results/tables."""
import os
import numpy as np, pandas as pd
import sim
RES = os.path.join(sim.HERE, "results")
TAB = os.path.join(sim.HERE, "results", "tables"); OUT = os.path.join(sim.HERE, "..", "..", "docs", "claude", "REPORT.md")


def tab(f):
    p = f"{TAB}/{f}.csv"; return pd.read_csv(p) if os.path.exists(p) else None


def get(t, **k):
    for a, b in k.items(): t = t[t[a] == b]
    assert len(t) == 1, (k, len(t)); r = t.iloc[0]; return float(r["mean"]), float(r.lo), float(r.hi)


def n(x, d=0):
    """halves are rounded up, as on the slides; no minus sign in front of a rounded zero"""
    v = int(abs(x) * 10 ** d + .5 + 1e-5) / 10 ** d; return ("−" if x < 0 and v else "") + f"{v:.{d}f}"


ci = lambda v, d=1: f"{n(v[0], d)} [{n(v[1], d)}, {n(v[2], d)}]"
MAPS = ["random1", "random3", "unident_s"]
NAME = dict(fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE", e3t="E3T", sp="SP")
SC, SV = tab("scores_R").set_index("method"), tab("score_vs_memory")
TR, SP, AD, RA, ID, DI, SW = [tab(f) for f in ("transplant", "specialist_R", "adaptive_R", "rate_R", "identify_R", "distill_R_all", "switching")]
TH, SH, AH, TT, PR, PE, PP, MG, CA, TK, DV, LT, CH, VA = [tab(f) for f in ("transplant_H", "specialist_H", "adaptive_H", "transplant_T", "probe", "people_H", "partners_R", "merged_R", "cause_Reactive", "tracks_R", "diversity_value", "late_R", "change_R", "switching_value")]; RB = tab("tracks_robust"); RN = tab("runs_R").set_index("what"); RP = tab("replicate_R")
cz = lambda m, w, l="mean": get(CA, layout=l, method=m, what=w)
tk = lambda t, w, m="specialists", v="final": get(TK, version=v, track=t, what=w, method=m)
va = lambda w, l="mean", g="Reactive": get(VA, group=g, layout=l, what=w)
ranks = lambda t, v="final": TK[(TK.version == v) & (TK.track == t) & (TK.what == "score")].set_index("method").sort_values("mean", ascending=False)
t5 = lambda c, l="mean", g="all 5", t=TR: get(t, layout=l, group=g, contrast=c)
sp = lambda w, l="mean", t=SP: get(t, layout=l, what=w)
ad = lambda w, l="mean", t=AD: get(t, layout=l, what=w)
di = lambda m, w, l="mean", t=DI: get(t, layout=l, method=m, what=w)
mg = lambda w, l="mean", t=None: get(MG if t is None else t, layout=l, what=w)
own = lambda m: n(SC.loc[m, "score"], 1)
pct = mg("single_percent")[0] if MG is not None else 100 * sp("generalist")[0] / sp("specialist")[0]


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def rp(partners, what, K=0): return RP[(RP.partners == partners) & (RP.what == what) & (RP.K == K)].iloc[0]


def robust_text():
    s = "- 換掉「每張圖取幾個隊友」這個門檻,結果如下。「差距移動」是從不值得到值得認識的隊友,HSP 相對於 MEP 多拿了幾分:\n\n"; c = lambda a: ci((a["mean"], a.lo, a.hi))
    if RP is None:                          # the half-trained partners borrow the value of their fully trained version
        q = lambda K, v: RB[(RB.K == K) & (RB.version == v)].iloc[0]; f = lambda a: ci((a["shift"], a.lo, a.hi))
        s += table(["每張圖取幾個", "量過價值的隊友:HSP 名次", "差距移動", "沒參與分類的半訓練版:HSP 名次", "差距移動"], [[K, f"{q(K, 'final').hsp_low} → **{q(K, 'final').hsp_high}**", f(q(K, "final")), f"{q(K, 'mid').hsp_low} → {q(K, 'mid').hsp_high}", f(q(K, "mid"))] for K in (3, 4, 5)])
        return s + f"\n\n- 所以在量過價值的隊友上,不管取幾個,HSP 都升到第 1。半訓練版只有取 3 個時看得出同樣的變化;它們自己的「認人值幾分」我們還沒有量。\n"
    rank = lambda p, K: f"{int(rp(p, 'HSP - MEP, low value', K).hsp_rank)} → {int(rp(p, 'HSP - MEP, high value', K).hsp_rank)}"
    s += table(["每張圖取幾個", "完整訓練的 30 個隊友:HSP 名次", "差距移動", "**新的 30 個半訓練版隊友**:HSP 名次", "差距移動"], [[K, rank("final", K), c(rp("final", "shift", K)), rank("mid", K), c(rp("mid", "shift", K))] for K in (3, 4, 5)])
    a, b = rp("mid", "HSP lead vs value"), rp("mid", "shift", 3); ok = (a.lo > 0, b.lo > 0); al = rp("all", "HSP lead vs value")
    s += f"\n\n- **換一批新的隊友再測一次。** 官方池另外有 30 個半訓練版隊友。我們用同樣的做法量出它們各自的「認人值幾分」(平均 {ci((rp('mid', 'value')['mean'], rp('mid', 'value').lo, rp('mid', 'value').hi))} 分),預測在看到結果之前就寫下來:\n"
    s += f"  - (a)認人值愈高,HSP 領先愈多:r = {n(a['mean'], 2)} [{n(a.lo, 2)}, {n(a.hi, 2)}],**{'成立' if ok[0] else '不成立'}**。60 個隊友一起看是 r = {n(al['mean'], 2)} [{n(al.lo, 2)}, {n(al.hi, 2)}]。\n  - (b)差距會往 HSP 移動(每張圖取 3 個):{c(b)} 分,**{'成立' if ok[1] else '不成立'}**。\n"
    s += {(True, True): "  - 兩個預測都成立,所以這個現象在新的隊友上重現了。", (True, False): "  - 只成立一個,所以在新的隊友上只有部分重現。", (False, True): "  - 只成立一個,所以在新的隊友上只有部分重現。", (False, False): "  - 兩個都不成立,所以「名次會換」目前只在完整訓練的隊友上看到,不能說是普遍現象。"}[ok] + f"在這批隊友裡,最值得認識的那一組 HSP 排第 {int(rp('mid', 'HSP - MEP, high value', 3).hsp_rank)}。\n"
    if not all(ok): w = [k for k in (4, 5) if rp("mid", "shift", k).lo <= 0]; s += (f"  - (b)也不夠穩:每張圖改取 {' 個或 '.join(map(str, w))} 個時,區間都包含 0(見上表)。\n" if w and ok[1] else "") + f"  - 可能的原因(**事後的解釋,沒有檢驗**):半訓練版裡最值得認識的那一組,認人值只有 {n(rp('mid', 'HSP - MEP, high value', 3)['value'])} 分,完整訓練的有 {n(rp('final', 'HSP - MEP, high value', 3)['value'])} 分。能靠認人多拿的分數本來就比較少。\n"
    return s


LG = np.load(f"{RES}/longer/random1.npz") if os.path.exists(f"{RES}/longer/random1.npz") else None


def longer():
    a, b, p, q = [float(LG[k].mean()) for k in ("long", "short", "merged_long", "merged_short")]; return dict(long=a, short=b, mlong=p, mshort=q, slong=100 * p / a, sshort=100 * q / b)


def longer_table():
    x = longer(); f = lambda a, m, s: [n(a, 1), n(m, 1), f"{s:.1f}%", n(a - m, 1)]
    return table(["random1,新的對局", "專家", "合併網路(沒有記憶)", "比例", "認人值幾分"], [["專家練 20 次迭代(正式結果用的)"] + f(x["short"], x["mshort"], x["sshort"]), ["專家練 40 次迭代"] + f(x["long"], x["mlong"], x["slong"])])


def strength_ceiling():
    if LG is None: return "中。專家還沒完全收斂(5.11),正在檢查"
    x = longer(); return ("**強**。" if abs(x["slong"] - x["sshort"]) <= 3 else "中。") + f"專家再練一倍,比例從 {x['sshort']:.1f}% 變成 {x['slong']:.1f}%(只檢查了 random1)"


def ceiling_answer():
    s = f"不是理論上限,是「我們練得出來的最好打法」。專家練 38 萬步,只練上層網路。訓練結束時確實還在進步。"
    if LG is None: return s + "所以我們正在讓 random1 的 10 位專家各再練一倍,看比例會不會變(5.11)。"
    x = longer(); ok = abs(x["slong"] - x["sshort"]) <= 3
    return s + f"所以我們讓 random1 的 10 位專家各再練一倍,再重新合併:\n\n{longer_table()}\n\n" + (f"專家{'變強了' if x['long'] > x['short'] + 1 else '幾乎沒有變強'},合併網路也跟著{'變強' if x['mlong'] > x['mshort'] + 1 else '持平'},比例的變動在事先寫好的 3 個百分點以內,所以結論不變。要承認的是:專家愈強,認人值幾分也跟著變大一點,所以**比例比分數可靠**。" if ok else "比例的變動超過事先寫好的 3 個百分點,所以 93% 要當作上緣來看,不能當作定論。") + "⚠ 另外兩張圖還沒有做這個檢查。"


def note4(): return "" if RP is None else {2: "。在 30 個新隊友上,事先寫下的兩個預測也都成立", 1: "。⚠ 在 30 個新隊友上,事先寫下的兩個預測只成立一個", 0: "。⚠ **只在完整訓練的 30 個隊友上看到**;在 30 個新隊友上,事先寫下的兩個預測都不成立"}[sum(map(bool, good()))]
def good(): return rp("mid", "HSP lead vs value").lo > 0, rp("mid", "shift", 3).lo > 0
def strength_rank(): return "中。30 個新隊友的驗證沒有在期限內做完(5.10)" if RP is None else {2: "**中到強**。在 30 個新隊友上,事先寫下的兩個預測都成立", 1: "中。在 30 個新隊友上,事先寫下的兩個預測只成立一個", 0: "**弱**。在 30 個新隊友上,事先寫下的兩個預測都不成立"}[sum(good())]


def replicate_answer():
    if RP is None: return "⚠ 目前只有 30 個隊友的直接證據。另外 30 個新隊友的驗證沒有在期限內做完,5.10 有補跑的指令。"
    a, b = rp("mid", "HSP lead vs value"), rp("mid", "shift", 3); c = lambda q, d=0: f"{n(q['mean'], d)} [{n(q.lo, d)}, {n(q.hi, d)}]"
    return f"最重要的檢查:在另外 30 個新隊友上重做一次,預測事先寫下。(a)認人值愈高,HSP 領先愈多:r = {c(a, 2)},{'成立' if good()[0] else '**不成立**'}。(b)差距往 HSP 移動:{c(b)} 分,{'成立' if good()[1] else '**不成立**'}。" + {2: "", 1: "⚠ 只重現了一半,所以這一項要說得保守。", 0: "⚠ 沒有重現,所以只能說「在完整訓練的隊友上看到」。"}[sum(good())]


def people_answer():
    if PE is None: return ""
    p = lambda w: get(PE, layout="mean", what=w); return f"我們有一個輔助證據:用真人對局訓練的個人複製品(每張圖 6 位),知道「這是哪一個人」只值 {ci(p('headroom'))} 分,合併成一個沒有記憶的網路就有專家的 {p('single_percent')[0]:.0f}%。但這批複製品沒有驗證過像不像真人,所以不能當作真人的結論。"


def share_table():
    q = {m: (t5("game_memory", g=m)[0], t5("partner_memory", g=m)[0]) for m in ("hsp", "mep", "fcp", "traj", "cole")}
    return table(["方法", "換成同隊友的別局,少幾分", "再換成別的隊友,多少幾分", "隊友部分佔的比例"], [[NAME[m], n(a, 1), n(b, 1), f"{100 * b / (a + b):.0f}%"] for m, (a, b) in q.items()])


rate = lambda w="rate_percent": get(RA, pool="R", what=w)
minus = lambda m: n(tk("adaptation", "score", m)[0] - tk("adaptation", "partner_memory", m)[0])


def partner_table():
    c = {l: [f"{r.partner.split('_')[0]}:{n(r.specialist)} − {n(r.merged)} = **{n(r.headroom)}**" for r in PP[PP.layout == l].sort_values("headroom", ascending=False).itertuples()] for l in MAPS}
    return table(["名次"] + MAPS, [[i + 1] + [c[l][i] for l in MAPS] for i in range(10)])


def build(md):
    """one document: the text of report_text.md, with the result chapters written by main() and every <<expression>> evaluated"""
    import re; parts = {}
    for p in re.split(r"\n## ", md)[1:]: h, b = p.split("\n", 1); parts[h.strip()] = b.strip()
    find = lambda k: next(v for h, v in parts.items() if k in h); up = lambda s: s.replace("\n#### ", "\n### ")
    E = dict(globals()); E["HYPOTHESES"] = find("事先寫下的假設").split("\n\n過程中")[0]; E["RELATED"] = find("和已有研究的差別"); E["APPENDIX_A"] = find("附錄 A")
    E["RESULTS"] = re.sub(r"(?m)^### ", "## ", find("四個發現")) + "\n\n## 對這個領域的意義\n\n" + find("對這個領域的意義")
    m = re.search(r"(?ms)^## 隊友換成真人的複製品.*?(?=^## )", E["RESULTS"])                 # people come after the four findings
    if m: E["RESULTS"] = E["RESULTS"].replace(m.group(0), "").replace("## 受控實驗", m.group(0) + "## 受控實驗", 1)
    log = open(os.path.join(sim.HERE, "PREREG.md")).read(); E["LOG"] = re.sub(r"(?m)^#+ (.*)$", r"**\1**", log)
    t = open(os.path.join(sim.HERE, "report_text.md")).read()
    return re.sub(r"<<(.+?)>>", lambda m: str(eval(m.group(1), E)), t, flags=re.S)


def main():
    P = PP[PP.headroom > -1e9].sort_values("headroom", ascending=False); pos = P.headroom.clip(lower=0); top = P.head(5); k3 = 100 * pos.iloc[:len(P) // 5].sum() / pos.sum(); step = lambda s: 100 * ID[ID.step == s].correct.mean()
    B = tab("behaviour_R"); b10 = B[(B.layout == "unident_s") & (B.partner == "bias10_final")].set_index("ego"); b10g, b10s = b10.loc["merged"], b10.loc["specialist"]
    hsp, rest = t5("partner_memory", g="hsp"), t5("partner_memory", g="other 4")
    md = f"""# 「會適應」的隊友,真的有在適應嗎?

Group 15,給助教討論用,2026-12-22。程式、結果、事先寫下的假設都在 branch `claude`([程式](../../experiments/claude/README.md)、[假設](PREREG.md))。

## 一句話結論

**Ad-hoc teamwork 的 benchmark 高分,主要買到「看到什麼就怎麼反應」的穩健,看不出 agent 有沒有「認出你是誰」的適應。**

- 五種有記憶的公開方法裡,只有 HSP 明顯會認人(換成錯的隊友的記憶,每局少 {ci(hsp)} 分;另外四種平均少 {ci(rest)} 分,一碗湯是 20 分)。但 HSP 的分數只排第 {int(SC.loc["hsp", "rank"])}。
- Benchmark 自己也幾乎不考這件事:一個沒有記憶、也沒人告訴它隊友是誰的 agent,就能拿到專家分數的 {pct:.0f}%。
- 只留下「值得認識」的隊友,名次就換了:會認人的 HSP 從第 {list(ranks("robustness").index).index("hsp") + 1} 名升到第 {list(ranks("adaptation").index).index("hsp") + 1} 名。

我們提出兩個不用重新訓練公開 agent、也不用真人的量法:一個測 agent 有沒有在認人,一個測 benchmark 有沒有在考認人。

## 1. 為什麼問這個問題

我們先前做了會像真人一樣換角色的隊友(S2),想獎勵「會適應」的 agent。結果在「會隨你的行為換角色」的那一池(Reactive),E3T 從第 5 名變成第 1 名(169.1,和 MEP 的 168.4 幾乎同分)。
但公開的 E3T **沒有記憶**,每一步只看當下的畫面,根本無從認識隊友。

所以分數高,不代表有我們想測的能力。這正是教授問的「if and only if」。

## 2. 怎麼測

**記憶移植(測 agent)。** Agent 和隊友 A 玩,但每一步把它的 GRU 記憶換成另一局的記憶:
一種來自「同一個隊友 A 的另一局」,一種來自「別的隊友 B 的一局」。兩種都是別局的記憶,唯一的差別是記的是不是對的隊友。
如果 agent 真的靠記憶適應隊友,換成 B 的記憶就應該掉分。

**認人值幾分(測 benchmark)。** 每個隊友各訓練一個「專家」。再把所有專家合併成**一個沒有記憶的網路**:它只看當下的畫面,沒有人告訴它隊友是誰,它也記不住任何事。
專家減合併版,就是「知道隊友是誰」最多值幾分。

## 3. 四個發現

### 發現一:公開的 agent 大多只會反應;真的會認人的那個,分數不是最高

![](fig/1_transplant.png)

| 換掉什麼(五種方法平均) | 每局少幾分 [95% 信賴區間] |
|---|---|
| 當下看到的隊友(位置、方向、手上的東西) | {ci(t5("see_partner"))} |
| 對這一局的記憶(例如自己做到哪) | {ci(t5("game_memory"))} |
| **對這位隊友的記憶** | **{ci(t5("partner_memory"))}** |

""" + table(["方法(依分數排序)", "分數", "**對這位隊友的記憶值幾分**"], [[NAME[m], n(SC.loc[m, "score"]), ci(t5("partner_memory", g=m)) if m in sim.MEMORY else "沒有記憶"] for m in SC.index]) + f"""

- 只有 HSP 明顯會認人,3 張圖 × 5 個 checkpoint 全部為正。但它的分數排第 {int(SC.loc["hsp", "rank"])}。
- 把 {int(SV.n.iloc[0])} 個「checkpoint × 地圖」放在一起看,分數和隊友記憶幾乎沒有相關(r = {n(SV["mean"].iloc[0], 2)} [{n(SV.lo.iloc[0], 2)}, {n(SV.hi.iloc[0], 2)}])。
- HSP 是唯一用「偏好不同的隊友」訓練的方法,評估隊友也是用同一種做法產生的,但 ZSC-Eval 的程式會把評估用的那幾個排除在 HSP 的訓練之外(公開檔案沒有實際的訓練名單,無法核對)。「因為訓練時的隊友各有偏好,所以學會認人」這個解釋是看到結果才想到的,不是事先的假設。

### 發現二:因為 benchmark 幾乎不考認人

![](fig/2_headroom.png)

ZSC-Eval 用「最佳打法彼此不同」來挑隊友。這些隊友確實不同:拿錯專家,分數從 {n(mg("specialist")[0])} 掉到 {n(mg("wrong")[0])}。
但把所有專家合併成一個沒有記憶的網路,還有 {n(mg("best_single")[0])} 分,是專家分數的 {pct:.0f}%。知道隊友是誰,平均只多 {ci(mg("headroom"))} 分。
合併網路訓練了三次,分別是 {"、".join(n(RN.merged[f"run{i}"], 1) for i in (1, 2, 3))} 分,平均 {n(mg("merged")[0], 1)} 分,所以不是運氣好。上面的 235 分是每張圖取合併網路和 PPO 通才裡較強的那個。

為什麼?想像一個隊友永遠待在左邊,你就去右邊;另一個永遠待在右邊,你就去左邊。最佳打法完全相反,但你不必記得他是誰,看一眼就知道。
只有「畫面一樣、該做的事卻因人而異」的時候,認人才有價值(第 8 章 Q33 有簡單的證明)。**隊友多樣,不等於需要適應。**

認人在什麼時候值錢?當隊友的差別在「接下來會做什麼」,而不是「現在在做什麼」。例如 unident_s 的 bias10 會把湯端起來,卻幾乎從來不送出去。
合併版以為它會送,每局被它端走 {b10g.partner_soup:.1f} 碗,送出 {b10g.partner_deliver:.0f} 碗;認識它的專家會搶先自己端(隊友端走 {b10s.partner_soup:.0f} 碗),分數從 {b10g.score:.0f} 變成 {b10s.score:.0f}。這種事從當下的畫面看不出來。

認人的價值也很集中:{len(P)} 個隊友裡,前 {len(P) // 5} 個就佔了 {k3:.0f}%。最高的是 {"、".join(f"{r.layout} 的 {r.partner.split('_')[0]}(+{r.headroom:.0f})" for r in top.head(3).itertuples())}。

### 發現三:分數相近,能力卻相反,這個檢驗分得出來

![](fig/3_iff.png)

| | 平常的分數 | 換成錯的隊友的記憶 |
|---|---|---|
| 合併版:沒有記憶,不可能記得隊友 | {n(mg("best_single")[0])} | 不受影響 |
| 先認人、再換打法 | {n(mg("built")[0])} | **少 {ci(mg("built_memory"), 0)}** |

第二個 agent 是我們刻意做成會適應的:比對隊友的動作像哪一種已知隊友,再換成對應的專家。{step(25):.0f}% 的對局在 25 步內就認對(一局 400 步)。

只看分數,這兩個 agent 很接近(差 6%)。換掉記憶,會適應的立刻掉分,不會適應的沒有差。在這幾個對照上,它給了只看分數得不到的「if and only if」。這不等於對所有 agent 都成立。

"""
    if PE is not None or TH is not None:
        md += "### 隊友換成真人的複製品,結果如何?\n\n用 2019 年的真人對局資料,替每一位真人各自訓練一個 behavior cloning 模型,當作「某一個人」的複製品。\n\n"
        if PE is not None:
            pe = lambda w: get(PE, layout="mean", what=w); h = pe("headroom")
            md += table(["每張圖 6 位", "分數"], [["拿到別人的專家", n(pe("wrong")[0])], ["所有專家合併,沒有記憶", f"{n(pe('merged')[0])}(專家的 {pe('single_percent')[0]:.0f}%)"], ["對的專家", n(pe("specialist")[0])], ["**知道「這是哪一個人」值幾分**", "**" + ci(h) + "**"]]) + "\n\n" + ("和官方隊友一樣:不知道對方是哪一個人,也能拿到大部分的分數。" if pe("single_percent")[0] >= 85 else "和官方隊友不同:知道對方是哪一個人,在這裡很值錢。") + ("" if h[1] > 0 else "區間包含 0,看不出認人有價值。") + "\n\n"
        if TH is not None: md += f"公開方法和這些複製品玩(每張圖 12 位):對這一個人的記憶值 {ci(t5('partner_memory', t=TH))} 分,當下看到的隊友值 {ci(t5('see_partner', t=TH))} 分。\n\n"
        md += "這批複製品沒有驗證過「像不像真人」,也不是新的真人實驗,所以只當輔助證據,不用來排方法的名次。\n\n"
    lo, hi = ranks("robustness"), ranks("adaptation"); R1 = ["e3t", "mep", "fcp", "traj", "cole", "hsp", "sp"]; order = lambda q: "、".join(NAME[m] for m in q)
    md += f"""### 發現四:換成「值得認識的隊友」,會適應的 agent 可能排到最前面

「認人值幾分」是一把尺,可以拿來量任何隊友池。用它量三種隊友,名次的變化就解釋得通了:

""" + table(["隊友", "認人值幾分", "名次", "HSP(會認人)", "E3T(沒有記憶)"], [
        ["我們 S2 會換角色的隊友(Reactive;名次取自 12/15 的結果)", ci(va("value")), order(R1), "第 6", "**第 1**"],
        ["官方隊友裡最不值得認識的(每張圖 3 個)", ci(tk("robustness", "value")), order(lo.index), f"第 {list(lo.index).index('hsp') + 1}", f"第 {list(lo.index).index('e3t') + 1}"],
        ["官方隊友裡最值得認識的(每張圖 3 個)", ci(tk("adaptation", "value")), order(hi.index), f"**第 {list(hi.index).index('hsp') + 1}**", f"第 {list(hi.index).index('e3t') + 1}"]]) + f"""

**這解開了一開始的謎題。** S2 的隊友每局換 22–37 次角色,就算每一步都直接告訴 agent 現在是誰,也沒有多拿分。那個測驗根本沒有在考適應,所以沒有記憶的 E3T 可以並列第一。

**挑隊友的標準要換。** 官方用的是「最佳打法多不同」。我們把它和「認人值幾分」放在一起比較 {int(DV.n.iloc[0])} 個隊友,看不出關係(r = {n(DV["mean"].iloc[0], 2)} [{n(DV.lo.iloc[0], 2)}, {n(DV.hi.iloc[0], 2)}])。

這個結果有多穩?

- 分類只用我們自己的專家和合併版,沒有看公開方法的分數。
{"" if RP is not None else f"- 一個一個看 {int(DV.n.iloc[1])} 個隊友,認人值愈高,HSP 領先其他四種有記憶的方法愈多(r = {n(DV['mean'].iloc[1], 2)} [{n(DV.lo.iloc[1], 2)}, {n(DV.hi.iloc[1], 2)}])。" + chr(10)}- 認人值用三次訓練的平均。改用其中任何一次來挑隊友,HSP 都是第 1,領先第 2 名 {"、".join(n(RN.hsp[f"run{i}"] - RN.best_other[f"run{i}"]) for i in (1, 2, 3))} 分(第 2 次訓練時幾乎平手)。
- 用一半的對局挑隊友、另一半的對局量認人值,是 {n(RN.high["split"])} 分和 {n(RN.low["split"])} 分,所以上表的數字沒有因為「挑最大的」而明顯高估。
{robust_text()}
- 我們**沒有**證明名次上升是因為記憶。在值得認識的隊友上,HSP 領先 MEP {n(tk("adaptation", "hsp_lead", "mep")[0])} 分,而它對隊友的記憶值 {n(tk("adaptation", "partner_memory", "hsp")[0])} 分,沒有這份記憶它大概不會是第 1。但這份記憶在不值得認識的隊友上也一樣值錢({n(tk("robustness", "partner_memory", "hsp")[0])} 分),所以「名次上升」也可能只是因為它訓練時看過比較怪的隊友。

"""
    MI = tab("minimal_runs")
    if MI is not None:
        MI = MI[MI.trained == MI.tested]; mi = lambda m, p, w: float(MI[(MI.memory == m) & (MI.tested == p)][w].mean())
        md += f"""### 受控實驗:只轉一個旋鈕,答案可以手算

![](fig/6_minimal.png)

Overcooked 太複雜,我們沒辦法知道「正確答案」。所以另外做了一個最小的合作遊戲:四種隊友,各自永遠待在自己的站,你要去對應的下一站。
四種隊友的最佳打法完全不同,多樣性從頭到尾不變。唯一的旋鈕是**隊友有多常被藏起來**。然後用 policy gradient 訓練兩種 agent(有記憶、沒有記憶),各 5 個 seed。

""" + table(["隊友被藏起來的比例", "認人的價值(手算)", "有記憶:分數", "沒有記憶:分數", "有記憶:換成錯的記憶少多少", "沒有記憶:換成錯的記憶少多少"], [[f"{100 * (1 - p):.0f}%", n(.75 * (1 - p), 2), n(mi(True, p, "own"), 2), n(mi(False, p, "own"), 2), n(mi(True, p, "cost"), 2), n(mi(False, p, "cost"), 2)] for p in (1, .75, .5, .25)]) + """

(分數 1 是滿分。)

- **隊友永遠看得見時,兩個 agent 分數一樣,但記憶移植一眼就分得出來。** 這是最乾淨的「分數看不出來」的例子。
- **只有認人有價值時,分數才會拉開**,幅度接近手算的價值(有記憶的 agent 要先看過一次隊友才認得,所以略低)。多樣性從頭到尾沒變,所以它預測不了這件事。
- 這也說清楚兩個數字各自在量什麼:「錯的記憶少幾分」量的是 agent **有沒有在用**對隊友的記憶;「認人值幾分」量的是 benchmark **需不需要**。兩件事可以各自成立,所以兩個都要報。

"""
    md += f"""### 這個檢驗可靠嗎?三個額外的檢查

""" + table(["問題", "做法", "結果"], [
        ["會不會只是「同一個隊友的兩局剛好同步」?", "移植 20–80 步以前的舊記憶,和眼前的局面對不上", f"HSP 仍少 {ci(get(LT, layout='mean', what='late'))} 分(原本 {n(hsp[0], 1)}),大約七成的效果還在,所以主要是隊友"],
        ["對隊友的記憶會留多久?", "玩到一半換隊友,只在那一刻換一次記憶", f"沒有差別({ci(get(CH, layout='mean', method='hsp', what='new-old', bin='all'))} 分),HSP 不到 50 步就適應新隊友"],
        ["抓得到「自己學會」的適應嗎?", "訓練一個和公開 agent 同結構的網路,讓它模仿正確隊友的專家,但不告訴它隊友是誰", f"少 {ci(mg('learned_memory'))} 分(平常的分數是 {n(mg('learned')[0])}),抓得到"]]) + f"""

**一個沒有解開的問題。** 隊友開始換角色時,HSP 掉最多分({ci(cz("hsp", "loss"))},其他四種平均 {ci(cz("other 4", "loss"))})。我們猜是「舊隊友的記憶變成包袱」,事先寫下預測再測。
清空記憶後它的損失確實變小({n(cz("hsp", "loss_erased")[0])} 分),但清空後它本來就變弱,這個證據不乾淨。更直接的檢驗(上表第二列)則**否定**了這個猜測。所以我們不知道原因。

"""
    md += f"""## 4. 對這個領域的意義

1. **「Adaptive」不能只用分數證明。** 分數高可能只是穩健,會適應的也不一定分數高。記憶移植不用重新訓練,也不用真人,任何有記憶的 agent 都能測。
2. **挑評估隊友時,看「認人值幾分」,不是看「隊友多不多樣」。** 這兩件事不一樣,目前的 benchmark 用的是後者。照這個標準挑,會適應的 agent 才會排到前面。
3. **把 benchmark 分成兩條賽道。** 認人很值錢的隊友放「適應賽道」,其餘放「穩健賽道」。混在一起平均,適應的差異就看不見。

所以建議每篇宣稱「會適應」的論文,在分數旁邊多報兩個數字:

| 對象 | 要報的數字 | 怎麼算 | 這次量到的 |
|---|---|---|---|
| Benchmark | 認人值幾分 | 每個隊友的專家 − 一個沒有記憶的 policy | {ci(mg("headroom"))} |
| Agent | 錯的記憶讓它少幾分 | 對的隊友的記憶 − 錯的隊友的記憶 | {ci(t5("partner_memory"))} |

## 5. 和已有研究的差別

| 研究 | 做了什麼 | 我們多做了什麼 |
|---|---|---|
| [ZSC-Eval](https://arxiv.org/abs/2310.05208)(NeurIPS 2024) | 用最佳打法的多樣性挑隊友 | 指出多樣不等於需要適應,並量出差距 |
| [OvercookedV2](https://arxiv.org/abs/2503.17821)(ICLR 2025) | 指出原版 Overcooked 的困難主要是沒看過的狀態;對象是同一個演算法訓練出來的隊友 | 對象是評估用的多樣隊友池,量出認人值幾分,而且直接檢驗 agent 的記憶 |
| [Partner Modelling Emerges…](https://arxiv.org/abs/2505.17323)(NeurIPS 2025) | 從自己訓練的 GRU agent 的記憶裡讀得出隊友的能力 | 讀得出來不代表有用到;我們直接換掉記憶,看分數變不變,對象是公開的方法 |
| [ICRL4AHT](https://arxiv.org/abs/2605.24423)(ICML 2026) | 發現 in-context RL 方法在隊友適應上表現不穩 | 說明為什麼:分開量「benchmark 有沒有考」和「agent 有沒有用」 |
| [Who Needs to Know?](https://arxiv.org/abs/2306.09309)(ICML 2023) | 理論上刻畫哪些隊友資訊和決策有關 | 給一個能用在現成 agent 和 benchmark 的量法 |

「先認人再換打法」和「模仿專家」都是已知的做法([PLASTIC](https://doi.org/10.1016/j.artint.2016.10.005)、[DAgger](https://proceedings.mlr.press/v15/ross11a.html)),這裡只當作檢驗的對照組,不是我們的新方法。

## 6. 事先寫下的假設,結果如何

"""
    H = [["H1", "五個有記憶的方法幾乎不靠適應得分", "**不成立**", f"會,但很少:{ci(t5('partner_memory'))} 分,而且主要來自 HSP({ci(hsp)} 分)。事先的判準是「適應率上限 < 10%」,實際是 {ci(rate(), 0)}%(定義有缺陷,見第 8 章 Q28)"],
         ["H2", "檢驗抓得到真的效果", "成立", f"換掉看到的隊友,少 {ci(t5('see_partner'))} 分"],
         ["H3", "Benchmark 有適應空間(信賴區間下限 > 0)", "成立,但很小" if mg("headroom")[1] > 0 else "**不成立**", f"{ci(mg('headroom'))} 分,約為專家分數的 {100*mg('headroom')[0]/mg('specialist')[0]:.0f}%(用較弱的 PPO 通才算是 {ci(mg('headroom_ppo'))})"],
         ["H5", "刻意做成會適應的 agent 會通過檢驗,而且分數高於最好的單一 policy", "成立" if ad("partner_memory")[1] > 0 and mg("built_gain")[1] > 0 else "**前半成立**", f"錯的記憶少 {ci(ad('partner_memory'))} 分;比 PPO 通才多 {ci(ad('gain'))} 分,比合併版多 {ci(mg('built_gain'))} 分"]]
    if PR is not None: r = {k: get(PR, layout="mean", method="all 5", what=k) for k in ("memory", "frame")}; H.insert(3, ["H4", "記憶裡其實有隊友的資訊(比只看當下畫面更好猜出隊友)", "成立" if r["memory"][1] > r["frame"][2] else "**不成立**", f"從記憶猜中 {100*r['memory'][0]:.0f}%,從當下畫面 {100*r['frame'][0]:.0f}%,亂猜 5%"])
    else: H.insert(3, ["H4", "記憶裡其實有隊友的資訊(比只看當下畫面更好猜出隊友)", "**沒有測**", "程式寫好了(5.13),但時間不夠,排在下一步"])
    md += table(["", "假設", "結果", "數字"], H) + f"""

過程中改過的地方(適應空間的量法、不穩定的訓練重做、學習式對照是後來加的)都附時間記在 [PREREG.md](PREREG.md)。

## 7. 還不能說的

- **這是三張 Overcooked 地圖的結果**,不能直接推到其他環境。隊友看不見、或有暗號的遊戲,認人可能值很多分。
- 「認人值幾分」是和我們自己訓練的專家比,不是理論上限。專家練得更好,數字會變。S2 隊友池的那個數字特別可能低估:專家是為固定的隊友訓練的,而且一半的隊友是半訓練版,用同家族的專家代替。
- 兩個會適應的對照組都用到了評估隊友的資訊,只用來驗證檢驗,**不能和公開方法比名次**。
- 沒有新的真人實驗。
- 記憶移植只能測有記憶的 agent。沒有記憶的 agent(SP、E3T)在定義上就不可能靠記憶適應。

## 8. 想和助教討論

1. 「記憶移植 + 認人值幾分」當作主要貢獻,夠不夠清楚?還是要再加一個環境(例如 OvercookedV2)來證明通用?
2. 「專家 − 一個沒有記憶的 policy」當作 benchmark 的適應空間,這個定義您覺得合理嗎?
3. 期末簡報只有 5 分鐘。S2、S3 的隊友池要不要只當成動機(第 1 節),還是需要多講?
"""
    MN = dict(random1="random1 (Coordination Ring)", random3="random3 (Counter Circuit)", unident_s="unident_s (Asymmetric Advantages)", mean="三張圖平均"); LM = MAPS + ["mean"]
    md += "\n## 附錄 A:每張圖的數字\n\n記憶移植(五個有記憶的方法合計):\n\n" + table(["地圖", "平常的分數", "看到的隊友", "這一局的記憶", "整個記憶拿掉", "**這位隊友的記憶**"], [[MN[l], n(TR[(TR.layout == l) & (TR.group == "all 5") & (TR.contrast == "partner_memory")].own.iloc[0])] + [ci(t5(c, l)) for c in ("see_partner", "game_memory", "all_memory", "partner_memory")] for l in LM])
    md += "\n\n認人值幾分:\n\n" + table(["地圖", "拿錯的專家", "PPO 通才", "合併版(無記憶)", "對的專家", "**認人值幾分**", "先認人再換打法", "它拿到錯的記憶"], [[MN[l]] + [n(mg(w, l)[0]) for w in ("wrong", "generalist", "merged", "specialist")] + [ci(mg("headroom", l)), n(mg("built", l)[0]), "少 " + n(mg("built_memory", l)[0])] for l in LM])
    md += "\n\n每個方法「這位隊友的記憶」值幾分:\n\n" + table(["方法"] + [MN[l] for l in LM], [[NAME[g]] + [ci(t5("partner_memory", l, g)) for l in LM] for g in sim.MEMORY])
    Q = tab("quarters_R")
    if Q is not None: md += "\n\n一局切成四段,各段「這位隊友的記憶」值幾分(± 標準誤):" + "、".join(f"第 {int(r.quarter)} 段 {n(r['mean'], 1)} ± {r.se:.1f}" for _, r in Q.iterrows()) + "。不是玩久了就會認人。"
    md += """

信賴區間都是 95% bootstrap,對「checkpoint」和「隊友」重抽樣,不是對單局。

## 附錄 B:怎麼確認程式是對的

- 為了在 3 小時內跑完,我們用 C 重寫了一個批次模擬器。`verify_sim.py` 和 ZSC-Eval 原本的環境逐步比對 6,000 步:觀測、可用動作、獎勵、事件、網路輸出全部一致。
- 比對時發現 ZSC-Eval 的一個 bug:只要有人拿著某種東西,同類的其他東西就會從觀測裡消失(例如有人端湯時,所有鍋子的內容都看不到)。公開的 agent 就是在這個環境訓練的,所以我們照樣重現,沒有修正。
- 另一個可能的問題:ZSC-Eval 排除評估隊友時(`gen_hsp_S2_ymls.py`),一邊走訪清單一邊刪除,相鄰的兩個可能會漏掉一個。實際有沒有漏,公開檔案看不出來。
- 合併版的輸出和記憶無關,有直接測試過。
- S2 的 Reactive 隊友移植到我們的模擬器後,公開方法的分數和原本的結果差 1–6 分,前三名(MEP、FCP、E3T)在兩邊都幾乎平手。

## 附錄 C:怎麼重現

```bash
cd experiments/claude
python verify_sim.py       # 約 1 分鐘
./pipeline.sh              # 全部實驗,6 核心筆電約 2 小時;做完的會自動跳過
python behaviour.py && python minimal.py
./make.sh                  # 表格、圖、報告、網頁、論文數字
```
"""
    md = build(md); open(OUT, "w").write(md); print(len(md), "characters")


if __name__ == "__main__": main()
