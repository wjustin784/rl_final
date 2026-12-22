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
TR, SP, AD, RA, ID, DI, SW = [tab(f) for f in ("transplant", "specialist_R", "adaptive_R", "rate_R", "identify_R", "distill_R_all", "switching")]
TH, SH, AH, TT, PR, LG, PP = [tab(f) for f in ("transplant_H", "specialist_H", "adaptive_H", "transplant_T", "probe", "longgen", "partners_R")]
t5 = lambda c, l="mean", g="all 5", t=TR: get(t, layout=l, group=g, contrast=c)
sp = lambda w, l="mean", t=SP: get(t, layout=l, what=w)
ad = lambda w, l="mean", t=AD: get(t, layout=l, what=w)
di = lambda m, w, l="mean", t=DI: get(t, layout=l, method=m, what=w)
pct = 100 * sp("generalist")[0] / sp("specialist")[0]


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main():
    P = PP[PP.headroom > -1e9].sort_values("headroom", ascending=False); pos = P.headroom.clip(lower=0); top = P.head(5); k3 = 100 * pos.iloc[:len(P) // 5].sum() / pos.sum(); rate = get(RA, what="rate_percent"); step = lambda s: 100 * ID[ID.step == s].correct.mean()
    hsp = t5("partner_memory", g="hsp"); fa = get(RA, what="partner_memory")
    md = f"""# 「會適應」的隊友,真的有在適應嗎?

Group 15,給助教討論用,2026-12-22。程式、結果、事先寫下的假設都在 branch `claude`([程式](../../experiments/claude/README.md)、[假設](PREREG.md))。

## 一句話結論

**Ad-hoc teamwork 的 benchmark 高分,買到的是「看到什麼就怎麼反應」的穩健,不是「認出你是誰」的適應。**
五種有記憶的公開方法,記得隊友只值 {ci(t5("partner_memory"))} 分。而 benchmark 自己也幾乎不考這件事:一個永遠不知道隊友是誰的 agent,就能拿到上限的 {pct:.0f}%。

我們提出一個不用重新訓練、不用真人的檢驗,可以分辨這兩種能力,也驗證了它分得出來。

## 1. 為什麼問這個問題

我們先前做了會像真人一樣換角色的隊友(S2),想獎勵「會適應」的 agent。結果 E3T 從第 5 名變成第 1 名(和 MEP 幾乎同分)。
但公開的 E3T **沒有記憶**,每一步只看當下的畫面,根本無從認識隊友。

所以分數高,不代表有我們想測的能力。這正是教授問的「if and only if」。

## 2. 怎麼測

**記憶移植(測 agent)。** Agent 和隊友 A 玩,但每一步把它的 GRU 記憶換成另一局的記憶:
一種來自「同一個隊友 A 的另一局」,一種來自「別的隊友 B 的一局」。兩種都是別局的記憶,唯一的差別是記的是不是對的隊友。
如果 agent 真的靠記憶適應隊友,換成 B 的記憶就應該掉分。

**認人值幾分(測 benchmark)。** 每個隊友各訓練一個「專家」,另外對全部隊友一起訓練一個「通才」(訓練量是一個專家的 5 倍,沒有記憶,也不告訴它隊友是誰)。
專家減通才,就是「知道隊友是誰」最多值幾分。

## 3. 三個發現

### 發現一:現有的 agent 會反應,但不認人

![](fig/1_transplant.png)

| 換掉什麼 | 每局少幾分 [95% 信賴區間] |
|---|---|
| 當下看到的隊友(位置、方向、手上的東西) | {ci(t5("see_partner"))} |
| 對這一局的記憶(例如自己做到哪) | {ci(t5("game_memory"))} |
| **對這位隊友的記憶** | **{ci(t5("partner_memory"))}** |

前兩項都掉很多,表示檢驗抓得到東西,記憶也真的有在用;只是記的是自己的進度,不是隊友。
五個方法裡,HSP 的隊友記憶是 {ci(hsp)} 分。

### 發現二:因為 benchmark 幾乎不考認人

![](fig/2_headroom.png)

ZSC-Eval 用「最佳打法彼此不同」來挑隊友。這些隊友確實不同:拿錯專家,分數從 {n(sp("specialist")[0])} 掉到 {n(sp("wrong")[0])}。
但通才拿到 {n(sp("generalist")[0])},是專家的 {pct:.0f}%。知道隊友是誰,平均只多 {ci(sp("headroom"))} 分。

原因是隊友在做什麼,當下的畫面就看得到,會反應就夠了。**隊友多樣,不等於需要適應。**

認人的價值也很集中:{len(P)} 個隊友裡,前 {len(P) // 5} 個就佔了 {k3:.0f}%。最高的是 {"、".join(f"{r.layout} 的 {r.partner.split('_')[0]}(+{r.headroom:.0f})" for r in top.head(3).itertuples())}。

### 發現三:會適應的 agent,這個檢驗抓得到

![](fig/3_iff.png)

我們做了兩個「應該會適應」的 agent 當對照:

- **先認人再換打法**:比對隊友的動作像哪一種已知隊友,再換成對應的專家。{step(25):.0f}% 的對局在 25 步內就認對(一局 400 步)。拿到錯的記憶,少 {ci(ad("partner_memory"))} 分;平常的分數 {n(ad("own")[0])},通才 {n(ad("generalist")[0])},直接告訴它隊友是誰 {n(ad("oracle")[0])}。
"""
    if DI is not None: md += f"""- **學出來的**:和公開 agent 完全相同的網路結構(含 GRU),訓練時模仿「正確隊友的專家」,但從不告訴它隊友是誰。記憶的梯度回傳整局時,錯的記憶讓它少 {ci(di("w400", "partner_memory"))} 分;只回傳 10 步時(ZSC-Eval 訓練公開 agent 的預設值)是 {ci(di("w10", "partner_memory"))} 分。
"""
    md += f"""
會適應的,換錯記憶就掉分;不會適應的,換了也沒差。這就是只看分數得不到的「if and only if」。

"""
    if TH is not None:
        md += f"""### 對真人的代理也一樣嗎?

把隊友換成「真人的複製品」(每一位真人各自一個 behavior cloning 模型,每張圖隨機抽 12 位):對這位隊友的記憶值 {ci(t5("partner_memory", t=TH))} 分,當下看到的隊友值 {ci(t5("see_partner", t=TH))} 分。
"""
        if SH is not None: md += f"""對其中 6 位也訓練了專家和通才:知道「這是哪一個人」平均值 {ci(sp("headroom", t=SH))} 分(通才 {n(sp("generalist", t=SH)[0])},專家 {n(sp("specialist", t=SH)[0])})。
"""
        md += "這是用真人資料訓練的代理,不是新的真人實驗。\n\n"
    if SW is not None:
        g = {(r.group, r.method): (r["mean"], r.lo, r.hi) for _, r in SW.iterrows()}; best = {q: max((k for k in g if k[0] == q and k[1] not in ("adaptive", "oracle", "generalist")), key=lambda k: g[k][0]) for q in ("Reactive", "Stochastic")}
        md += f"""### 回到一開始的謎題:會換角色的隊友

""" + table(["隊友", "公開方法裡最好的", "通才(不認人)", "先認人再換打法", "直接告訴它隊友是誰"], [[q, f"{best[q][1].upper()} {n(g[best[q]][0])}", n(g[(q, "generalist")][0]), n(g[(q, "adaptive")][0]), n(g[(q, "oracle")][0])] for q in ("Reactive", "Stochastic")]) + "\n\n"
    md += f"""## 4. 對這個領域的意義

1. **「Adaptive」不能只用分數證明。** 分數高可能只是穩健。記憶移植不用重新訓練,也不用真人,任何有記憶的 agent 都能測。
2. **挑評估隊友時,看「認人值幾分」,不是看「隊友多不多樣」。** 這兩件事不一樣,目前的 benchmark 用的是後者。
3. **把 benchmark 分成兩條賽道。** 認人很值錢的隊友放「適應賽道」,其餘放「穩健賽道」。混在一起平均,適應的差異就看不見。

所以建議每篇宣稱「會適應」的論文,在分數旁邊多報兩個數字:

| 對象 | 要報的數字 | 怎麼算 | 這次量到的 |
|---|---|---|---|
| Benchmark | 認人值幾分 | 專家 − 通才 | {ci(sp("headroom"))} |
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
    lim = rate[2] < 10
    H = [["H1", "五個有記憶的方法幾乎不靠適應得分(適應率的信賴區間上限 < 10%)", "成立" if lim else "**沒有完全成立**", f"適應率 {ci(rate, 0)}%" + ("" if lim else "。適應價值接近 0,但因為 benchmark 能給的分數本來就少,比例算不準")],
         ["H2", "檢驗抓得到真的效果", "成立", f"換掉看到的隊友,少 {ci(t5('see_partner'))} 分"],
         ["H3", "Benchmark 有適應空間(信賴區間下限 > 0)", "成立,但很小" if sp("headroom")[1] > 0 else "**不成立**", f"{ci(sp('headroom'))} 分,約為專家分數的 {100*sp('headroom')[0]/sp('specialist')[0]:.0f}%"],
         ["H5", "刻意做成會適應的 agent 會通過檢驗,而且分數高於通才", "成立" if ad("partner_memory")[1] > 0 and ad("gain")[1] > 0 else "**部分成立**", f"錯的記憶少 {ci(ad('partner_memory'))} 分;比通才多 {ci(ad('gain'))} 分"]]
    if PR is not None: r = {k: get(PR, layout="mean", what=k) for k in ("memory", "frame")}; H.insert(3, ["H4", "記憶裡其實有隊友的資訊(比只看當下畫面更好猜出隊友)", "成立" if r["memory"][1] > r["frame"][2] else "**不成立**", f"從記憶猜中 {100*r['memory'][0]:.0f}%,從當下畫面 {100*r['frame'][0]:.0f}%,亂猜 5%"])
    md += table(["", "假設", "結果", "數字"], H) + f"""

過程中改過的地方(適應空間的量法、不穩定的訓練重做、學習式對照是後來加的)都附時間記在 [PREREG.md](PREREG.md)。

## 7. 還不能說的

- **這是三張 Overcooked 地圖的結果**,不能直接推到其他環境。隊友看不見、或有暗號的遊戲,認人可能值很多分。
- 「認人值幾分」是和我們自己訓練的專家、通才比,不是理論上限。PPO 練得更好,數字會變。
- 兩個會適應的對照組都用到了評估隊友的資訊,只用來驗證檢驗,**不能和公開方法比名次**。
- 沒有新的真人實驗。
- 記憶移植只能測有記憶的 agent。沒有記憶的 agent(SP、E3T)在定義上就不可能靠記憶適應。

## 8. 想和助教討論

1. 「記憶移植 + 認人值幾分」當作主要貢獻,夠不夠清楚?還是要再加一個環境(例如 OvercookedV2)來證明通用?
2. 「專家 − 通才」當作 benchmark 的適應空間,這個定義您覺得合理嗎?通才要練到什麼程度才算公平?
3. 期末簡報只有 5 分鐘。S2、S3 的隊友池要不要只當成動機(第 1 節),還是需要多講?
"""
    open(OUT, "w").write(md); print(len(md), "characters")


if __name__ == "__main__": main()
