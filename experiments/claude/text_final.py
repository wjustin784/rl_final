"""Final text of docs/claude/TA_RERUN.md: first page, sections 2.1-2.3 and 2.11, and the rows of the later chapters that depend on the longer training (budget.py).
`g` = the names of rerun_report.py. Which sentence is used follows the rule in PREREG.md (verdict)."""
import numpy as np, pandas as pd
A2, A4, Z = "gen 2x", "gen 4x", "spec 2x - gen 4x"


def ok(r): return r["lo"] > 0 and all(float(x) > 0 for x in str(r["runs"]).split("/"))
F4 = "oracle 2x - generalist 4x"
def verdict(g): BU = g["BU"]; a, b = ok(BU.loc[("all", "spec 2x - gen 2x")]), ok(BU.loc[("all", Z)]); return "yes" if a and b else "length"
def load(g):
    TB = g["TB"]; g.update(BS=g["ix"](TB("budget_s2"), "mode", "what"), SL=TB("split_long"), SL1=TB("split_long1"), WR2=TB("wrong").iloc[0], B1=TB("budget1")); return g
def full(g, k, p="all"): r = g["BU"].loc[(p, k)]; return f"{g['pm'](r)} {g['iv'](r['lo'], r['hi'])}"
def same_top(g): B1, H = g["B1"].set_index(["layout", "partner"]), g["HP"].set_index(["layout", "partner"]); a, b = H.v if "v" in H else H[["spec1", "spec2", "spec3"]].mean(axis=1) - H[["gen1", "gen2", "gen3"]].mean(axis=1), B1["spec 2x"] - B1["gen 4x"]; return sum(len(set(a[l].nlargest(5).index) & set(b[l].nlargest(5).index)) for l in g["L3"])
def rank3(g, side="high", col="rank", m="hsp"): SL = g["SL"]; return [int(SL[(SL.K == k) & (SL.side == side) & (SL.method == m)][col].iloc[0]) for k in (3, 4, 5)]
def lead_hsp(g): return "、".join(g["n"](g["SL1"][(g["SL1"].K == k) & (g["SL1"].method == "hsp")].iloc[0].high) for k in (3, 4, 5))


def first(g):
    n, ci, pm, iv, BU, V, XE, BS = (g[k] for k in ("n", "ci", "pm", "iv", "BU", "V", "XE", "BS")); h, hi, lo = BU.loc[("all", Z)], BU.loc[("high, chosen with two runs", Z)], BU.loc[("low, chosen with two runs", Z)]; yes = verdict(g) == "yes"; r = rank3(g); worth = all(BU.loc[("high", k)]["lo"] > 0 for k in ("spec 2x - gen 2x", Z))
    head = f"""**「適應有用」可以講,但數字要換成下面的。** 下午 2:30 的版本說先不要講,因為 PPO Generalist 還沒練夠。現在兩邊都練更久了:和每個隊友都玩 1,920 局時,差距是 {pm(h)} 分,三次訓練都大於 0(2.1、2.11)。""" if yes else f"""**不要講「適應平均有用」,差距會隨訓練量改變。** 兩邊都練兩倍時差 {pm(BU.loc[("all", "spec 2x - gen 2x")])} 分。但 PPO Generalist 練到和 Specialist 一樣多局之後,只差 {full(g, Z)} 分(2.1、2.11)。"""
    half = f"一半的隊友值 {pm(hi)} 分,另一半是 {pm(lo)} 分" + ("(等於沒有差別)" if abs(lo["mean"]) < 1 else "")
    one = [f"**1. 適應平均有用,但{'只在一半的隊友身上' if abs(lo['mean']) < 1 else '主要在一半的隊友身上'}**" if yes else "**1. 練得一樣多時,看不出認識隊友平均有用**", f"兩邊和每個隊友都玩 1,920 局。知道隊友是誰的 Specialist 拿 {pm(BU.loc[('all', 'spec 2x')])} 分,不知道的 PPO Generalist 拿 {pm(BU.loc[('all', 'gen 4x')])} 分,差 {full(g, Z)} 分。{half}", "ta_1、ta_7"]
    return f"""{head}

## 可以講的四個結論

{g['table'](["結論", "數字", "圖"], [one,
["**2. 公開的 agent 主要看眼前,很少用記憶**", f"眼前的隊友換錯,少 {ci(V.loc[('all 5', 'see_now')])} 分。只有記憶裡的隊友換錯,少 {ci(V.loc[('all 5', 'memory')])} 分", "ta_5、ta_6"],
["**3. 只看 BR-Prox,看不出誰會用記憶**", f"HSP 的 BR-Prox 和 MEP、FCP 差 {ci(br_all(g, 'MEP'))}、{ci(br_all(g, 'FCP'))} 個百分點,都在誤差內。但它從對隊友的記憶多拿 {ci(w_mem(g, 'MEP'))}、{ci(w_mem(g, 'FCP'))} 分", "ta_2、ta_5"],
["**4. S2 改變名次,主要是因為隊友會換**", f"E3T 相對 MEP 的分數,因為隊友會換多 {ci(XE.loc[('e3t - mep', 'effect of switching')])} 分。S2 換人太快,知道隊友是誰也沒有多拿分:{n(BS['mean'][4, F4])} {iv(BS.lo[4, F4], BS.hi[4, F4])} 分", "ta_4、ta_3"]])}

另外兩個可以放備用頁:用 PPO 直接練,GRU 沒有學會記住隊友(2.13);和自己玩得好,不代表和別人玩得好(2.15)。

## 不要講的五句話

{g['table'](["不要講", "原因", "改成"], [
["HSP 在值得認識的隊友上比 MEP、FCP 好", (f"看分數,它在 High 都是第 1,但只領先 MEP {lead_hsp(g)} 分,在誤差內。看 BR-Prox,它是第 {rank3(g, 'high', 'br_rank')[0]}、{rank3(g, 'high', 'br_rank')[1]}、{rank3(g, 'high', 'br_rank')[2]} 名(K = 3、4、5)" if r == [1, 1, 1] else f"換成練更久的網路重新分組,K = 3、4、5 時它是第 {r[0]}、{r[1]}、{r[2]},差距都在誤差內"), "MEP、FCP、HSP 在兩種隊友上都分不出高下"],
["這個 benchmark 幾乎不需要適應(93%)" if yes else "認識隊友平均值 20 分", f"平均的差距不大,但不是 0,而且有一半的隊友值 {n(hi['mean'], 0)} 分,所以要分開講。93% 是以 0 分為基準,也不好解釋" if yes else "那是 PPO Generalist 練得比較少的結果", "適應平均有用,但空間不大,而且只在一半的隊友身上" if yes else "練得一樣多時,平均看不出差別"],
["認識隊友平均值 20 分", "那是早上的版本,PPO Generalist 練得比 Specialist 少", f"練得一樣多時是 {n(h['mean'], 0)} 分"],
["S2 的 Headroom 是 −5.3 分", "那個測試有一半的隊友配錯 Specialist", f"隊友換得越快,認識他越不值錢:從不換的 {n(BS['mean'][0, 'oracle 2x - generalist 4x'])} 分,到 S2 的 {n(BS['mean'][4, 'oracle 2x - generalist 4x'])} 分"],
["黑箱測試證明 agent 沒有用記憶", f"這個測試不夠靈敏。確定會用記憶的 GRU,改良之後也只有 {ci(g['TG'].loc[('high', 'first_half', 'gru')])} 分(2.16)", "黑箱測試沒有看到 agent 把記憶帶到下一局"]])}"""


def w_mem(g, m): W = g["WHO"]; return W[(W.part == "wrong partner only in the memory") & (W.what == f"HSP - {m}")].iloc[0]
def br_all(g, m): W = g["WHO"]; y = [x for x in W.yardstick.dropna().unique() if "longest" in x][0]; return W[(W.yardstick == y) & (W.K == 5) & (W.part == "BR-Prox all") & (W.what == f"HSP - {m}")].iloc[0]
def hidden(g): ci = g["ci"]; return g["table"](["", "BR-Prox 全部,差幾個百分點", "記憶裡的隊友換錯,多少幾分"], [[f"HSP − {m}", ci(br_all(g, m)), f"**{ci(w_mem(g, m))}**"] for m in ("MEP", "FCP", "TrajeDi")])


def core(g):
    n, ci, pm, iv, table, BU, BS, SL, SL1, W, B1, NAME, ALL = (g[k] for k in ("n", "ci", "pm", "iv", "table", "BU", "BS", "SL", "SL1", "WR2", "B1", "NAME", "ALL")); yes = verdict(g) == "yes"; h, hi, lo = BU.loc[("all", Z)], BU.loc[("high, chosen with two runs", Z)], BU.loc[("low, chosen with two runs", Z)]; s, a = BU.loc[("all", "spec 2x")], BU.loc[("all", "gen 4x")]; r = rank3(g)
    run = lambda x: [n(float(v)) for v in str(x["runs"]).split("/")]; row = lambda lab, x: [lab, *run(x), pm(x), iv(x["lo"], x["hi"]) if x.get("lo", np.nan) == x.get("lo", np.nan) else ""]; rk = lambda k, w, m: SL[(SL.K == k) & (SL.side == w) & (SL.method == m)].iloc[0]; sh = lambda k: SL1[(SL1.K == k) & (SL1.method == "hsp")].iloc[0]; F = "oracle 2x - generalist 4x"; pct = [(float(x) - float(w)) / (float(y) - float(w)) * 100 for x, y, w in zip(str(a["runs"]).split("/"), str(s["runs"]).split("/"), str(W["runs"]).split("/"))]; e = B1[(B1.layout == "unident_s") & (B1.partner == "bias10_final")].iloc[0]; lead = {w: [rk(k, w, "mep")["rank"] for k in (3, 4, 5)] for w in ("low", "high")}
    say = f"「和每個隊友玩一樣多局時,知道隊友是誰平均多拿 {n(h['mean'], 0)} 分,三次訓練都是正的。這些分數幾乎都來自一半的隊友:他們值 {n(hi['mean'], 0)} 分,另一半{'看不出差別' if abs(lo['mean']) < 1 else '只值 ' + n(lo['mean'], 0) + ' 分'}。」" if yes else f"「一開始我們量到 20 分,但那是因為 PPO Generalist 練得比較少。練到和每個隊友玩一樣多局之後,平均只差 {n(h['mean'], 0)} 分,看不出明顯的差別。」"
    s2 = BS.loc[(4, F)]; end = "知道隊友是誰反而比較差" if s2["hi"] < 0 else "就看不出差別" if s2["lo"] <= 0 else "還是有一點用"
    return f"""## 2.1 Specialist 和 PPO Generalist 各練 3 次(第 13 頁)

**助教的要求:** 至少 3 個 seeds、要有 std,基準用 PPO Generalist,不要用 Merge。

**練多久:** 早上的 PPO Generalist 還沒練夠,所以下午兩邊都練得更久。下表是練最久的版本,兩邊和每個隊友都玩 1,920 局。早上的數字在 2.11。

{table(["", "第 1 次", "第 2 次", "第 3 次", "平均 ± std", "95% 區間"], [row("Specialist(拿對)", s), row("PPO Generalist", a), row("Specialist(拿錯)", W), row("**Headroom = 拿對 − PPO Generalist**", h), *[row(f"Headroom({l} 這張圖)", BU.loc[(l, Z)]) for l in ("random1", "random3", "unident_s")], row("值得認識的一半隊友", hi), row("另一半隊友", lo)])}

![](fig/ta_1_headroom.png)

**怎麼講:** {say}

**注意:**
- 兩半的隊友是用兩次訓練分組、用第三次量的,所以不是挑出來的運氣。
- 兩邊的分數都還在上升,所以這是「練這麼久時」的差距,不是理論上限。
- 平均的差距不大:拿錯 Specialist 當 0%、拿對當 100%,PPO Generalist 已經在 {n(np.mean(pct))} ± {n(np.std(pct, ddof=1))}%。所以說「有用」,不要說「很需要」。
- 單一隊友的數字不穩。要舉例就用 unident_s 的 bias10:拿對 {n(e['spec 2x'], 0)} 分,PPO Generalist {n(e['gen 4x'], 0)} 分,差 {n(e['spec 2x'] - e['gen 4x'], 0)} ± {n(e[Z + ' sd'], 0)}。

## 2.2 切成 Low／High Headroom 再比(第 17 頁,助教建議的主軸)

**做法:** 每張圖有 10 個練完的隊友,依 2.1 的 Headroom 排序,最高的 K 個是 High,最低的 K 個是 Low。下表是 K = 5,所有隊友都用到。

{table(["方法", "Low:分數(名次)", "High:分數(名次)", "BR-Prox 全部", "BR-Prox Low", "BR-Prox High"], [[NAME[m], f"{pm(rk(5, 'low', m))}({rk(5, 'low', m)['rank']})", f"{pm(rk(5, 'high', m))}({rk(5, 'high', m)['rank']})", *[f"{n(rk(5, w, m).brprox)}% ± {n(rk(5, w, m).br_sd)}" for w in ("all", "low", "high")]] for m in ALL])}

BR-Prox 是「拿到最佳搭檔分數的幾 %」。這裡的最佳搭檔是我們練兩倍的 Specialist(3 次平均),不是 ZSC-Eval 官方的。

{table(["HSP − MEP(分)", "HSP 的名次:Low → High", "Low", "High", "High − Low"], [[f"K = {k}", f"第 {rk(k, 'low', 'hsp')['rank']} → 第 {rk(k, 'high', 'hsp')['rank']}", f"{n(sh(k).low)} {iv(sh(k).l_lo, sh(k).l_hi)}", f"{n(sh(k).high)} {iv(sh(k).h_lo, sh(k).h_hi)}", f"{n(sh(k)['shift'])} {iv(sh(k).lo, sh(k).hi)}"] for k in (3, 4, 5)])}

![](fig/ta_2_low_high.png)

**助教要的結論:只看 BR-Prox,少看了什麼?**

{hidden(g)}

**怎麼講:** 「BR-Prox 看起來,HSP 和 MEP、FCP 一樣好。但 HSP 從對隊友的記憶多拿了 {n(w_mem(g, 'MEP')['mean'])} 和 {n(w_mem(g, 'FCP')['mean'])} 分。所以只看 BR-Prox,看不出誰真的有用到對隊友的記憶。」

**注意:**
- **助教期待的「HSP 在 High 很高分」,方向對,但證據不夠。** 看分數,HSP 在 High {'三種 K 都是第 1' if r == [1, 1, 1] else '是第 ' + '、'.join(map(str, r)) + ' 名(K = 3、4、5)'},但領先 MEP 只有 {lead_hsp(g)} 分,都在誤差內。看 BR-Prox,它是第 {'、'.join(map(str, rank3(g, 'high', 'br_rank')))} 名。
- 事先寫的規則是「三種 K 的 High − Low 區間都要大於 0,才能說 HSP 相對變強」,{"三種都不成立" if all(sh(k).lo <= 0 for k in (3, 4, 5)) else "沒有全部成立" if any(sh(k).lo <= 0 for k in (3, 4, 5)) else "成立"}。
- **Low／High 的分數不能用來判斷誰會適應。** 從 Low 到 High,每個方法的分數都會變,沒有記憶的 E3T 也一樣。誰會用對隊友的記憶,要看 2.4。
- 用 E3T 當基準分組的結果在 2.17。換成練更久的 Specialist 之後,那個結果也不穩。

## 2.3 S2 的 Oracle,從不換隊友開始(第 16 頁)

**助教的問題:** 第 13 頁說認識隊友有用,第 16 頁的 Oracle 卻更差,為什麼相反?

**做法:** 每張圖用同樣的 10 個隊友,只改變換人的速度。兩邊都和這 10 個隊友練過,用 2.1 練最久的網路,各 3 次。

{table(["每局換幾次人", "0", "2", "8", "20", "約 30(S2 Reactive)"], [["Specialist(永遠拿對)"] + [pm(BS.loc[(i, "oracle 2x")]) for i in range(5)], ["PPO Generalist"] + [pm(BS.loc[(i, "generalist 4x")]) for i in range(5)], ["**差距**"] + [f"**{n(BS['mean'][i, F])}** {iv(BS.lo[i, F], BS.hi[i, F])}" for i in range(5)], ["差距,PPO Generalist 只練兩倍"] + [f"{n(BS['mean'][i, 'oracle 2x - generalist 2x'])} {iv(BS.lo[i, 'oracle 2x - generalist 2x'], BS.hi[i, 'oracle 2x - generalist 2x'])}" for i in range(5)]])}

![](fig/ta_3_switching.png)

**怎麼回答:** 「兩頁沒有矛盾。不換人的時候,這裡量到 {n(BS['mean'][0, F])} 分,和第 13 頁的 {n(h['mean'])} 分一致。換得越快,認識隊友越不值錢,到 S2 的速度{end}。」

**之前為什麼是負的:** S2 的 20 個隊友有一半是練到一半的版本,之前給的是同一個隊友「練完」版本的 Specialist,等於拿錯。用全部 20 個隊友重做的結果在 2.12。

**可能的原因(還沒驗證):** Specialist 是和不會換的隊友練的。它的打法要隊友持續配合好幾步才有用,隊友太快換掉就用不上。"""


def sec_211(g):
    n, pm, BU, table = g["n"], g["pm"], g["BU"], g["table"]; yes = verdict(g) == "yes"; c = lambda k: pm(BU.loc[("all", k)]); r2 = BU.loc[("all", "spec 1x - gen 2x")]; h = BU.loc[("all", Z)]; R = lambda k: BU.loc[("all", k)]
    return f"""## 2.11 練多久會影響差距嗎(第 13 頁的備用)

**為什麼要查:** 早上的 PPO Generalist 停止訓練時,分數還在上升。所以差距可能只是因為它沒練夠。

{table(["兩邊練多久", "每個隊友玩幾局:Specialist／PPO Generalist", "Specialist", "PPO Generalist", "差距"], [["早上的版本", "960／480", c("spec 1x"), c("gen 1x"), full(g, "spec 1x - gen 1x")], ["只有 PPO Generalist 兩倍", "960／960", c("spec 1x"), c("gen 2x"), full(g, "spec 1x - gen 2x")], ["兩邊都兩倍", "1,920／960", c("spec 2x"), c("gen 2x"), full(g, "spec 2x - gen 2x")], ["**Specialist 兩倍,PPO Generalist 四倍**", "1,920／1,920", c("spec 2x"), c("gen 4x"), f"**{full(g, Z)}**"]])}

![](fig/ta_7_training_length.png)

**怎麼看:**
- 第 2 列和第 4 列最公平,兩邊和每個隊友玩的局數一樣多。各玩 960 局時差 {n(r2['mean'])} 分,{"看不出差別" if r2["lo"] <= 0 else "大於 0"}。各玩 1,920 局時差 {n(h['mean'])} 分,{"區間和三次訓練都大於 0" if ok(h) else "區間包含 0" if h["lo"] <= 0 else "區間大於 0,但不是三次都大於 0"}。
- 值得認識的隊友大致相同:每張圖差距最大的 5 個,三張圖共 15 個,練更久之後有 {same_top(g)} 個沒有變。每個隊友的差距,早上和練最久的版本相關 {n(BU.loc[("all", "correlation over partners with the first training: " + Z), "mean"], 2)}。
- 差距也和練法有關。2.13 的「關掉記憶」那組也是沒有記憶的網路,練兩倍就有 {c("gen 2x (rl0)")} 分,比這裡的兩倍高。和練兩倍的 Specialist 比,差 {full(g, "spec 2x - gen 2x (rl0)")} 分。

**事先寫的規則:** 「兩邊都兩倍」和「兩倍對四倍」的區間都大於 0,而且三次都大於 0,才能說適應平均有用。**{"成立" if yes else "不成立"}。**"""


def slide_13(g): BU, W, pm = g["BU"], g["WR2"], g["pm"]; return f"練最久的版本:拿錯 {pm(W)}、PPO Generalist {pm(BU.loc[('all', 'gen 4x')])}、拿掉 Merge、拿對 {pm(BU.loc[('all', 'spec 2x')])};差 {pm(BU.loc[('all', Z)])} 分"
def slide_16(g): BS, n = g["BS"], g["n"]; return f"換成 ta_3:不換人 {n(BS['mean'][0, 'oracle 2x - generalist 4x'])} 分,換得越快越低,到 S2 是 {n(BS['mean'][4, 'oracle 2x - generalist 4x'])} 分"
def slide_20(g): return f"{g['n'](g['BU'].loc[('all', Z), 'mean'])} 分"
def note_212(g): return "**注意:** 這裡的兩邊是早上的訓練量,沒有練更久。2.3 用練更久的網路做 10 個隊友,方向相同,到 S2 的速度是看不出差別。所以對外說「在 S2 的速度下,認識隊友沒有好處」就好,不要說「有壞處」。"


def qa(g):
    BU, pm = g["BU"], g["pm"]; yes = verdict(g) == "yes"
    return f"""**PPO Generalist 練夠了嗎?** 早上的版本沒有,所以我們又把它練到四倍,從 {pm(BU.loc[('all', 'gen 1x')])} 進步到 {pm(BU.loc[('all', 'gen 4x')])} 分。Specialist 也練到兩倍,這樣兩邊和每個隊友玩的局數一樣多。{"差距還在" if yes else "這時平均看不出明顯的差別"}:{full(g, Z)} 分。兩邊的分數都還在慢慢上升,所以我們只說「練這麼久時」的差距。"""


def talk(g):
    n, BU, BS = g["n"], g["BU"], g["BS"]; yes = verdict(g) == "yes"; h, hi, lo = (BU.loc[(p, Z), "mean"] for p in ("all", "high, chosen with two runs", "low, chosen with two runs"))
    return g["table"](["順序", "時間", "講什麼", "圖"], [
        ["1", "40 秒", "S2 的疑問:沒有記憶的 E3T 和 MEP 並列第一,那 S2 考的到底是什麼?", "原本的 S2 表"],
        ["2", "30 秒", "兩個問題和我們原本的預期:agent 有沒有用到隊友的過去?benchmark 有多獎勵適應?", "無"],
        ["3", "80 秒", f"agent 主要看眼前,很少用記憶。HSP、MEP、FCP 的 BR-Prox 一樣好,但只有 HSP 明顯會用對隊友的記憶(多 {n(w_mem(g, 'MEP')['mean'], 0)} 分左右)", "ta_5"],
        ["4", "70 秒", f"認識隊友平均值 {n(h, 0)} 分,幾乎都來自一半的隊友:他們值 {n(hi, 0)} 分,另一半{'看不出差別' if abs(lo) < 1 else '只值 ' + n(lo, 0) + ' 分'}" if yes else f"練得一樣多時,認識隊友平均只差 {n(h, 0)} 分,看不出明顯的差別。所以這個 benchmark 很少獎勵適應", "ta_1,備用 ta_7" if yes else "ta_7,備用 ta_1"],
        ["5", "50 秒", f"回答 S2:它考的是應付換人。換得越快,認識隊友越不值錢,從 {n(BS['mean'][0, 'oracle 2x - generalist 4x'])} 分降到 {n(BS['mean'][4, 'oracle 2x - generalist 4x'])} 分", "ta_4、ta_3"],
        ["6", "30 秒", "結論:只看總分,看不出 agent 會不會適應。要分開量兩件事:agent 有沒有用到記憶,隊友值不值得認識", "無"]])


def often(g):
    SL1 = g["SL1"]; f = lambda k: next(x for x in SL1[(SL1.K == k)].method if x.startswith("how often")).split(": ")[1].replace("%", " %"); return ";".join(f"K = {k} 時在 High 排第 1 的比例是 {f(k)}" for k in (3, 4, 5)).replace(", ", "、").replace(" %", "%")
def first_rule(g): return "成立,但差距在誤差內" if rank3(g) == [1, 1, 1] else "早上的版本成立,用練更久的網路重新分組之後**不成立**"


def rules(g):
    BU, BS = g["BU"], g["BS"]; hi = [BU.loc[("high", k)]["lo"] > 0 for k in ("spec 2x - gen 2x", Z)]; m = [BS["mean"][i, "oracle 2x - generalist 4x"] for i in range(5)]
    return [["2.11 練更久", "兩倍對兩倍、兩倍對四倍的區間和三次都大於 0,才說適應平均有用", "成立" if verdict(g) == "yes" else "**不成立**"], ["2.11 練更久", "早上最值得認識的 5 個隊友,兩種比較的區間都大於 0,才說有些隊友真的值得認識", "成立" if all(hi) else "**不成立**"],
            ["2.3 練更久的 S2", "不換人時和 2.1 差不到 5 分", f"{'成立' if abs(m[0] - BU.loc[('all', Z), 'mean']) < 5 else '**不成立**'},差 {g['n'](abs(m[0] - BU.loc[('all', Z), 'mean']))} 分"],
            ["2.3 練更久的 S2", "換得越快,認識隊友越不值錢", "成立" if all(x >= y - 1 for x, y in zip(m, m[1:])) else "大致成立,但不是每一步都下降"]]
