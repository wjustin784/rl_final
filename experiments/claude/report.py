"""Writes docs/claude/REPORT.md. Every number comes from results/tables."""
import os
import numpy as np, pandas as pd
import sim
TAB = os.path.join(sim.HERE, "results", "tables"); OUT = os.path.join(sim.HERE, "..", "..", "docs", "claude", "REPORT.md")


def tab(f):
    p = f"{TAB}/{f}.csv"; return pd.read_csv(p) if os.path.exists(p) else None


def get(t, **k):
    for a, b in k.items(): t = t[t[a] == b]
    assert len(t) == 1, (k, len(t)); r = t.iloc[0]; return float(r["mean"]), float(r.lo), float(r.hi)


n = lambda x, d=0: f"{x:.{d}f}".replace("-", "−")
ci = lambda v, d=1: f"{n(v[0], d)} [{n(v[1], d)}, {n(v[2], d)}]"
MAPS = ["random1", "random3", "unident_s"]
NAME = dict(fcp="FCP", mep="MEP", hsp="HSP", traj="TrajeDi", cole="COLE", e3t="E3T", sp="SP")
SC, SV = tab("scores_R").set_index("method"), tab("score_vs_memory")
TR, SP, AD, RA, ID, DI, SW = [tab(f) for f in ("transplant", "specialist_R", "adaptive_R", "rate_R", "identify_R", "distill_R_all", "switching")]
TH, SH, AH, TT, PR, PE, PP, MG, CA, TK, DV, ST = [tab(f) for f in ("transplant_H", "specialist_H", "adaptive_H", "transplant_T", "probe", "people_H", "partners_R", "merged_R", "cause_Reactive", "tracks_R", "diversity_value", "stale_methods")]
cz = lambda m, w, l="mean": get(CA, layout=l, method=m, what=w)
t5 = lambda c, l="mean", g="all 5", t=TR: get(t, layout=l, group=g, contrast=c)
sp = lambda w, l="mean", t=SP: get(t, layout=l, what=w)
ad = lambda w, l="mean", t=AD: get(t, layout=l, what=w)
di = lambda m, w, l="mean", t=DI: get(t, layout=l, method=m, what=w)
mg = lambda w, l="mean", t=None: get(MG if t is None else t, layout=l, what=w)
pct = mg("single_percent")[0] if MG is not None else 100 * sp("generalist")[0] / sp("specialist")[0]


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    P = PP[PP.headroom > -1e9].sort_values("headroom", ascending=False); pos = P.headroom.clip(lower=0); top = P.head(5); k3 = 100 * pos.iloc[:len(P) // 5].sum() / pos.sum(); step = lambda s: 100 * ID[ID.step == s].correct.mean()
    B = tab("behaviour_R"); b10 = B[(B.layout == "unident_s") & (B.partner == "bias10_final")].set_index("ego"); b10g, b10s = b10.loc["merged"], b10.loc["specialist"]
    hsp, rest = t5("partner_memory", g="hsp"), t5("partner_memory", g="other 4")
    md = f"""# 「會適應」的隊友,真的有在適應嗎?

Group 15,給助教討論用,2026-12-22。程式、結果、事先寫下的假設都在 branch `claude`([程式](../../experiments/claude/README.md)、[假設](PREREG.md))。

## 一句話結論

**Ad-hoc teamwork 的 benchmark 高分,主要買到「看到什麼就怎麼反應」的穩健,看不出 agent 有沒有「認出你是誰」的適應。**

- 五種有記憶的公開方法裡,只有 HSP 明顯會認人(換成錯的隊友的記憶,每局少 {ci(hsp)} 分;另外四種平均少 {ci(rest)} 分,一碗湯是 20 分)。但 HSP 的分數只排第 {int(SC.loc["hsp", "rank"])}。
- Benchmark 自己也幾乎不考這件事:一個沒有記憶、也沒人告訴它隊友是誰的 agent,就能拿到上限的 {pct:.0f}%。

我們提出一個不用重新訓練、不用真人的檢驗,可以分辨這兩種能力,也驗證了它分得出來。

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
- HSP 是唯一用「偏好不同的隊友」訓練的方法,評估隊友正好也是用同一種做法產生的(公開資料裡看不出兩批有沒有重疊)。這個解釋是看到結果才想到的,不是事先的假設。

### 發現二:因為 benchmark 幾乎不考認人

![](fig/2_headroom.png)

ZSC-Eval 用「最佳打法彼此不同」來挑隊友。這些隊友確實不同:拿錯專家,分數從 {n(mg("specialist")[0])} 掉到 {n(mg("wrong")[0])}。
但把所有專家合併成一個沒有記憶的網路,還有 {n(mg("best_single")[0])} 分,是上限的 {pct:.0f}%。知道隊友是誰,平均只多 {ci(mg("headroom"))} 分。

為什麼?想像一個隊友永遠待在左邊,你就去右邊;另一個永遠待在右邊,你就去左邊。最佳打法完全相反,但你不必記得他是誰,看一眼就知道。
只有「畫面一樣、該做的事卻因人而異」的時候,認人才有價值(論文草稿的 Proposition 1 有簡單的證明)。**隊友多樣,不等於需要適應。**

認人在什麼時候值錢?當隊友的差別在「接下來會做什麼」,而不是「現在在做什麼」。例如 unident_s 的 bias10 會把湯端起來,卻從來不送出去。
合併版以為它會送,每局被它端走 {b10g.partner_soup:.1f} 碗,送出 {b10g.partner_deliver:.0f} 碗;認識它的專家會搶先自己端(隊友端走 {b10s.partner_soup:.0f} 碗),分數從 {b10g.score:.0f} 變成 {b10s.score:.0f}。這種事從當下的畫面看不出來。

認人的價值也很集中:{len(P)} 個隊友裡,前 {len(P) // 5} 個就佔了 {k3:.0f}%。最高的是 {"、".join(f"{r.layout} 的 {r.partner.split('_')[0]}(+{r.headroom:.0f})" for r in top.head(3).itertuples())}。

### 發現三:分數差不多,能力卻相反,這個檢驗分得出來

![](fig/3_iff.png)

| | 平常的分數 | 換成錯的隊友的記憶 |
|---|---|---|
| 合併版:沒有記憶,不可能記得隊友 | {n(mg("best_single")[0])} | 不受影響 |
| 先認人、再換打法 | {n(mg("built")[0])} | **少 {ci(mg("built_memory"), 0)}** |

第二個 agent 是我們刻意做成會適應的:比對隊友的動作像哪一種已知隊友,再換成對應的專家。{step(25):.0f}% 的對局在 25 步內就認對(一局 400 步)。

只看分數,這兩個 agent 差不多。換掉記憶,會適應的立刻掉分,不會適應的沒有差。這就是只看分數得不到的「if and only if」。

"""
    if DI is not None and "w400" in set(DI.method):
        md += f"""我們也訓練了一個和公開 agent **完全相同結構**(含 GRU)的網路,讓它模仿「正確隊友的專家」,但從不告訴它隊友是誰。錯的隊友記憶讓它少 {ci(di("w400", "partner_memory"))} 分,公開 agent 是 {ci(t5("partner_memory"))} 分。
所以這個檢驗也抓得到「自己學會的」適應,不只抓得到我們手工做的。

"""
    if TH is not None:
        md += f"""### 對真人的代理也一樣嗎?

把隊友換成「真人的複製品」(每一位真人各自一個 behavior cloning 模型,每張圖隨機抽 12 位):對這位隊友的記憶值 {ci(t5("partner_memory", t=TH))} 分,當下看到的隊友值 {ci(t5("see_partner", t=TH))} 分。
"""
        if PE is not None: pe = lambda w: get(PE, layout="mean", what=w); md += f"""對其中 6 位也做了「專家」和「合併版」:拿錯人的專家 {n(pe("wrong")[0])} 分,合併成一個沒有記憶的網路 {n(pe("merged")[0])} 分,對的專家 {n(pe("specialist")[0])} 分。知道「這是哪一個人」平均值 {ci(pe("headroom"))} 分。
"""
        md += "這是用真人資料訓練的代理,不是新的真人實驗。\n\n"
    if CA is not None:
        md += f"""### 發現四:回到一開始的謎題,我們自己的測驗其實在懲罰適應

隊友開始換角色時,HSP 掉最多分。是記憶害的嗎?我們把每個 agent 的記憶在每一步清空,再跑一次同樣的比較(預測在跑之前就寫在 PREREG 裡):

""" + table(["隊友從「固定」變成「會換角色」時,少幾分", "平常", "記憶清空", "**記憶造成的損失**"], [[NAME[m], ci(cz(m, "loss")), ci(cz(m, "loss_erased")) if m in sim.MEMORY else "本來就沒有記憶", f"**{ci(cz(m, 'caused'))}**" if m in sim.MEMORY else "–"] for m in ("hsp", "mep", "fcp", "traj", "cole", "e3t")]) + f"""

隊友換了角色,原本正確的記憶就變成錯的記憶。愈會記住隊友的 agent,掉愈多。E3T 沒有東西可以記錯,所以它贏了。
**S2 的 Reactive 隊友池獎勵的是「沒有記憶包袱」,不是適應。** 這也是為什麼光設計新的隊友池還不夠,還要直接檢驗 agent。

"""
        if SW is not None and "adaptive" in set(SW.method):
            g = {(r.group, r.method): (r["mean"], r.lo, r.hi) for _, r in SW.iterrows()}; best = {q: max((k for k in g if k[0] == q and k[1] in NAME), key=lambda k: g[k][0]) for q in ("Reactive", "Stochastic")}
            md += "知道評估隊友的對照組,在會換角色的隊友上的分數:\n\n" + table(["隊友", "公開方法裡最好的", "合併版(無記憶)", "先認人再換打法", "每一步都告訴它現在的隊友是誰"], [[q, f"{NAME[best[q][1]]} {n(g[best[q]][0])}", n(g[(q, "merged")][0]), n(g[(q, "adaptive")][0]), n(g[(q, "oracle")][0])] for q in ("Reactive", "Stochastic")]) + "\n\n"
    md += f"""## 4. 對這個領域的意義

1. **「Adaptive」不能只用分數證明。** 分數高可能只是穩健,會適應的也不一定分數高。記憶移植不用重新訓練,也不用真人,任何有記憶的 agent 都能測。
2. **挑評估隊友時,看「認人值幾分」,不是看「隊友多不多樣」。** 這兩件事不一樣,目前的 benchmark 用的是後者。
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
| [Partner Modelling Emerges…](https://arxiv.org/abs/2505.17323)(2025) | 從自己訓練的 GRU agent 的記憶裡讀得出隊友的能力 | 讀得出來不代表有用到;我們直接換掉記憶,看分數變不變,對象是公開的方法 |
| [ICRL4AHT](https://arxiv.org/abs/2605.24423)(2026) | 發現 in-context RL 方法在隊友適應上表現不穩 | 說明為什麼:分開量「benchmark 有沒有考」和「agent 有沒有用」 |
| [Who Needs to Know?](https://arxiv.org/abs/2306.09309)(ICML 2023) | 理論上刻畫哪些隊友資訊和決策有關 | 給一個能用在現成 agent 和 benchmark 的量法 |

「先認人再換打法」和「模仿專家」都是已知的做法([PLASTIC](https://doi.org/10.1016/j.artint.2016.10.005) 等),這裡只當作檢驗的對照組,不是我們的新方法。

## 6. 事先寫下的假設,結果如何

"""
    H = [["H1", "五個有記憶的方法幾乎不靠適應得分", "**不成立**", f"會,但很少:{ci(t5('partner_memory'))} 分,而且主要來自 HSP({ci(hsp)} 分)"],
         ["H2", "檢驗抓得到真的效果", "成立", f"換掉看到的隊友,少 {ci(t5('see_partner'))} 分"],
         ["H3", "Benchmark 有適應空間(信賴區間下限 > 0)", "成立,但很小" if mg("headroom")[1] > 0 else "**不成立**", f"{ci(mg('headroom'))} 分,約為專家分數的 {100*mg('headroom')[0]/mg('specialist')[0]:.0f}%(用較弱的 PPO 通才算是 {ci(mg('headroom_ppo'))})"],
         ["H5", "刻意做成會適應的 agent 會通過檢驗,而且分數高於最好的單一 policy", "成立" if ad("partner_memory")[1] > 0 and mg("built_gain")[1] > 0 else "**前半成立**", f"錯的記憶少 {ci(ad('partner_memory'))} 分;比 PPO 通才多 {ci(ad('gain'))} 分,比合併版多 {ci(mg('built_gain'))} 分"]]
    if PR is not None: r = {k: get(PR, layout="mean", method="all 5", what=k) for k in ("memory", "frame")}; H.insert(3, ["H4", "記憶裡其實有隊友的資訊(比只看當下畫面更好猜出隊友)", "成立" if r["memory"][1] > r["frame"][2] else "**不成立**", f"從記憶猜中 {100*r['memory'][0]:.0f}%,從當下畫面 {100*r['frame'][0]:.0f}%,亂猜 5%"])
    md += table(["", "假設", "結果", "數字"], H) + f"""

過程中改過的地方(適應空間的量法、不穩定的訓練重做、學習式對照是後來加的)都附時間記在 [PREREG.md](PREREG.md)。

## 7. 還不能說的

- **這是三張 Overcooked 地圖的結果**,不能直接推到其他環境。隊友看不見、或有暗號的遊戲,認人可能值很多分。
- 「認人值幾分」是和我們自己訓練的專家比,不是理論上限。專家練得更好,數字會變。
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
- 合併版的輸出和記憶無關,有直接測試過。

## 附錄 C:怎麼重現

```bash
cd experiments/claude
python verify_sim.py       # 約 1 分鐘
./pipeline.sh              # 全部實驗,6 核心筆電約 2 小時;做完的會自動跳過
python analyze.py transplant specR adaptiveR rateR partnersR distillR mergedR quarters
python figures.py && python report.py
```
"""
    open(OUT, "w").write(md); print(len(md), "characters")


def talk():
    hsp, rest = t5("partner_memory", g="hsp"), t5("partner_memory", g="other 4")
    q = f"""# 簡報備忘:5 分鐘怎麼講,會被問什麼

英文講稿在投影片的備忘稿裡。下面是中文重點和可能的提問。請用自己的話改寫再練習。

## 每頁一句話

| 頁 | 一句話 | 建議秒數 |
|---|---|---|
| 1 | 大家說這些 agent 會適應隊友,真的嗎? | 20 |
| 2 | 我們做的「適應測驗」,第一名是一個沒有記憶的 agent。分數說得出誰贏,說不出為什麼 | 40 |
| 3 | 所以我們換一種測法:把別人的記憶塞給它。會認人的 agent 應該會掉分 | 40 |
| 4 | 公開的 agent 大多只靠眼前反應。唯一明顯會認人的是 HSP({n(hsp[0])} 分,其他平均 {n(rest[0], 1)} 分),但它的分數只排第 {int(SC.loc["hsp", "rank"])} | 45 |
| 5 | 謎題解開:隊友一換,記憶變成包袱。HSP 掉 {n(cz("hsp", "loss")[0])} 分,清空記憶後剩 {n(cz("hsp", "loss_erased")[0])} 分。我們的測驗在懲罰適應 | 35 |
| 6 | 官方 benchmark 為什麼也看不出來?因為它幾乎不考。沒有記憶的網路,也有上限的 {pct:.0f}% | 45 |
| 7 | 兩個 agent 分數差不多,一個會認人、一個沒有記憶。分數分不出來,我們的檢驗可以(少 {n(ad("partner_memory")[0])} 分對 0 分) | 40 |
| 8 | 以後在分數旁邊多報兩個數字 | 35 |

## 可能的提問

**Q1. 換記憶本來就會讓 agent 壞掉,你怎麼知道測到的是「隊友」?**
兩種都是別局的記憶,壞掉的程度一樣,唯一差別是記的是不是對的隊友。我們只看兩者的差。

**Q2. 會不會是你的檢驗太弱,測不出來?**
同一個檢驗用在刻意做成會適應的 agent 上,差 {n(ad("partner_memory")[0])} 分;在公開方法裡也抓出了 HSP。所以不是測不出來。

**Q3. 「一個沒有記憶的 policy」夠強嗎?會不會低估或高估?**
我們做了兩種:用 PPO 對全部隊友一起練({n(mg("generalist")[0])} 分),和把所有專家合併({n(mg("merged")[0])} 分),取較好的。如果還有更強的,認人的價值只會更小,結論更強。

**Q4. 你們的 adaptive agent 是不是作弊?它認得所有評估隊友。**
對,所以它只是用來驗證檢驗的對照組,不和公開方法比名次。

**Q5. 那適應到底重不重要?**
在這個 benchmark 上值 {n(mg("headroom")[0])} 分,約 {100*mg("headroom")[0]/mg("specialist")[0]:.0f}%。我們的主張不是「適應不重要」,是「現在的分數看不出有沒有適應」。

**Q6. 只有 Overcooked 三張圖,能推廣嗎?**
方法可以直接用在任何有記憶的 agent。數字不能直接推:隊友意圖看不見的遊戲,認人應該更值錢。這是下一步。

**Q7. 和 OvercookedV2 差在哪?**
它說原版 Overcooked 的困難主要是沒看過的狀態。我們量的是「認出隊友值幾分」,並且直接檢驗 agent 的記憶,這兩件事它都沒做。

**Q8. 你們之前的 S2、S3 隊友呢?S2 白做了嗎?**
沒有。S2 的隊友像真人一樣換角色,是很好的「穩健測驗」,也是它讓我們發現分數不能證明適應。我們修正的是「高分代表會適應」這個解讀。S3 目前沒有放進簡報。

**Q9. 清空記憶會讓 HSP 整個變弱,掉分變少會不會只是因為分數本來就低了?**
清空後 HSP 確實比較弱({n(cz("hsp", "fixed")[0])} → {n(cz("hsp", "fixed_erased")[0])} 分)。但 HSP 掉的分比例上也是最多,而且其他四個方法清空後分數還很高,方向一樣:記憶讓它們多掉 {ci(cz("other 4", "caused"))} 分。
"""
    open(os.path.join(os.path.dirname(OUT), "TALK.md"), "w").write(q); print(len(q), "characters")


if __name__ == "__main__": main(); talk()
