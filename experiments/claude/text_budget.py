"""Text of the parts of docs/claude/TA_RERUN.md that were added on the afternoon of 12/23: the first page and sections 2.11 to 2.17. `g` = the names of rerun_report.py"""
W5 = ["0", "2", "8", "20", "約 30(S2 Reactive)"]


def cmp_(g, part, a, b):
    k = (part, f"{a} - {b}")
    if k not in g["BU"].index: return "正在跑"
    r = g["BU"].loc[k]; return f"{g['pm'](r)} {g['iv'](r['lo'], r['hi'])}"


def first(g):
    n, iv, ci, BU, V, XE, NA, S = (g[k] for k in ("n", "iv", "ci", "BU", "V", "XE", "NA", "SP_")); g2 = BU.loc[("all", "gen 2x (rl0)")]; T_ = g["TR_"]
    return f"""**原本的結論 1「適應有用,值 20 分」先不要講。** 沒有記憶的 PPO Generalist 多練一倍之後,從 230.6 分進步到 {g['pm'](g2)} 分,和 Specialist 的 250.4 ± 1.8 分差不多。所以那 20 分裡,有一部分只是因為 PPO Generalist 還沒練夠。「一半的隊友值 30 分、另一半值 10 分」也有同樣的問題。兩邊都練更久的檢查正在跑,下午 4 點左右會有結果(2.11)。

## 不受影響、可以先做成投影片的四個結論

{g['table'](["結論", "數字", "圖"], [
["**1. 公開的 agent 主要看眼前,很少用記憶**", f"眼前的隊友換錯,少 {ci(V.loc[('all 5', 'see_now')])} 分。只有記憶裡的隊友換錯,少 {ci(V.loc[('all 5', 'memory')])} 分。HSP 用得最多:{ci(V.loc[('hsp', 'memory')])} 分", "ta_5、ta_6"],
["**2. S2 改變名次,主要是因為隊友會換**", f"E3T 相對 MEP 的分數:「隊友會換」讓它多 {ci(XE.loc[('e3t - mep', 'effect of switching')])} 分,「隊友值得認識」只多 {ci(XE.loc[('e3t - mep', 'effect of high headroom')])} 分", "ta_4、ta_3"],
["**3. 用 PPO 直接練,GRU 沒有學會記住隊友**", f"Same − Other 是 {ci(NA.loc[(T_, 'rl', 'same_other')])} 分。記憶打開或關掉,分數也差不多:{ci(NA.loc[(T_, 'rl - rl0', 'own')])} 分(2.13)", "無"],
["**4. 和自己玩得好,不代表和別人玩得好**", f"COLE 和自己的複製品玩是第 1,和官方隊友玩是第 6。SP 是第 2 和第 7(2.15)", "無"]])}

## 不要講的四句話

{g['table'](["不要講", "原因", "改成"], [
["認識隊友平均值 20 分", "PPO Generalist 還沒練夠(2.11)", "等 2.11 的結果"],
["HSP 在 High Headroom 贏過 MEP", f"三種切法它都是第 1,但差距都在誤差內,最大的一次是 {n(g['sh'](g['S'], 3).high)} {iv(g['sh'](g['S'], 3).h_lo, g['sh'](g['S'], 3).h_hi)}", "HSP 從第 3 升到第 1,但前三名分不出高下"],
["S2 的 Headroom 是 −5.3 分", "那個測試有一半的隊友配錯 Specialist", f"用 2.12 的新數字:換得越快,認識隊友越不值錢,到 S2 的速度是 {ci(g['S2'].loc[(4, 'headroom')])} 分"],
["黑箱測試證明 agent 沒有用記憶", f"這個測試不夠靈敏。確定會用記憶的 GRU,改良之後也只有 {ci(g['TG'].loc[('high', 'first_half', 'gru')])} 分(2.16)", "黑箱測試沒有看到 agent 把記憶帶到下一局"]])}"""


def note_21(g): return "先不要講這個數字:這裡的 PPO Generalist 還沒練夠,看 2.11。"


def sections(g):
    n, iv, ci, pm, BU, NA, NR, S2, TG, S, SC, table, T_ = (g[k] for k in ("n", "iv", "ci", "pm", "BU", "NA", "NR", "S2", "TG", "SP_", "SC", "table", "TR_")); NAME, MEM = g["NAME"], g["MEM"]; so = lambda k: ci(NA.loc[(T_, k, "same_other")]); G = g["G"]; rk = lambda c, m: f"{n(S[c][m])} ± {n(S[c + '_sd'][m])}({int(S[c + '_rank'][m])})"; pc = lambda c, m: f"{n(S[c][m])}% ± {n(S[c + '_sd'][m])}({int(S[c + '_rank'][m])})"
    return f"""## 2.11 PPO Generalist 練夠了嗎(影響 2.1、2.2、2.3)

**怎麼發現的:** 做 2.13 時,我們把 PPO Generalist 再練一倍久。它沒有記憶,也不知道隊友是誰,分數卻追上了 Specialist。

{table(["比較", "每個隊友玩幾局:Specialist／PPO Generalist", "Specialist − PPO Generalist"], [["原本", "960／480", cmp_(g, "all", "spec 1x", "gen 1x")], ["PPO Generalist 多練一倍", "960／960", cmp_(g, "all", "spec 1x", "gen 2x (rl0)")], ["兩邊都多練一倍", "1,920／960", cmp_(g, "all", "spec 2x", "gen 2x")], ["Specialist 兩倍,PPO Generalist 四倍", "1,920／1,920", cmp_(g, "all", "spec 2x", "gen 4x")]])}

**為什麼還不能說「認識隊友沒有用」:** Specialist 也還沒練夠。random1 的 Specialist 多練一倍,從 255 進步到 277 分。要兩邊都練更久才能比。

**少數隊友可能還是值得認識:** 例如 unident_s 的 bias10,PPO Generalist 多練一倍之後還是差 65 分(138 對 73)。

**事先寫的規則:** 後面兩種比較的區間都大於 0,而且三次都大於 0,才能繼續說「適應平均有用」。

## 2.12 S2 用全部 20 個隊友(第 16 頁)

**做法:** 2.3 只用了 10 個隊友。這次 PPO Generalist 也和全部 20 個隊友練過,兩邊看過的隊友一樣,各 3 次。

{table(["每局換幾次人", *W5], [["Specialist(永遠拿對)"] + [pm(S2.loc[(i, "oracle")]) for i in range(5)], ["PPO Generalist"] + [pm(S2.loc[(i, "generalist_RM")]) for i in range(5)], ["**差距**"] + [f"**{n(S2['mean'][i, 'headroom'])}** {iv(S2.lo[i, 'headroom'], S2.hi[i, 'headroom'])}" for i in range(5)]])}

**怎麼講:** 「隊友換得越快,認識他越不值錢。到 S2 的速度,知道隊友是誰反而少 {n(-S2['mean'][4, 'headroom'])} 分,三次都是負的。」

**可能的原因(還沒驗證):** Specialist 只和不會換的隊友練過,隊友中途換人,它就遇到沒看過的局面。

**注意:** 這裡的 PPO Generalist 也還沒練夠,所以「不換人時值 {n(S2['mean'][0, 'headroom'])} 分」先不要講。

## 2.13 記憶移植用在別的有記憶的 agent(第 14 頁)

**問題:** 這個測法之前只在 Bayesian 和一種 GRU 上確認過。換一種練法,還準嗎?

{table(["網路(各 3 次)", "怎麼練的", "Own", "Same", "Other", "記憶清空", "Same − Other"], [["GRU,有老師教(2.5)", "模仿 10 個 Specialist", g["gr"]("own"), g["gr"]("same"), g["gr"]("other"), g["gr"]("wipe"), ci(G.loc[("trained", "memory")])], *[[a, b, *[g["nr"](k, c) for c in ("own", "same", "other", "wipe")], so(k)] for k, a, b in (("neg", "GRU,沒有東西可記", "模仿 PPO Generalist,它對誰都一樣"), ("rl", "GRU,用 PPO 直接練", "從 PPO Generalist 接著練,打開記憶"), ("rl0", "同上,關掉記憶", "其他都相同"))]])}

- **測法沒有誤判。** 沒有東西可記的 GRU,Same − Other 是 {so("neg")} 分,區間包含 0。
- **用 PPO 直接練,沒有學會記住隊友。** 區間也包含 0,而且記憶打開或關掉,分數差不多({ci(NA.loc[(T_, "rl - rl0", "own")])} 分)。

**怎麼講:** 「同樣是 GRU,有老師示範怎麼對付每個隊友,就學得會認人。用 PPO 直接練就沒有學會,但分數沒有比較低。」

**注意:** 只多練了 192 萬步,而且只試一種網路大小,所以要說「在這個訓練量下沒有學會」,不要說「學不會」。

{hsp(g)}

## 2.15 會玩,和會合作,是兩回事

**助教的建議:** 總分把「會玩」和「會合作」混在一起,要分開看。

**做法:** 35 個公開的 agent 各和自己的複製品玩,每張圖 160 局。這時隊友完全配合,所以量到的是「會玩」。再和 Low、High Headroom 隊友上的 BR-Prox 比。

{table(["方法", "會玩:和自己玩(名次)", "會合作:Low BR-Prox(名次)", "會適應:High BR-Prox(名次)", "全部官方隊友的分數(名次)"], [[NAME[m], rk("selfplay", m), pc("brprox_low", m), pc("brprox_high", m), rk("score_all", m)] for m in S.index])}

**怎麼講:** 「COLE 和 SP 和自己玩是前兩名,和官方隊友玩卻是最後兩名。會玩,不代表會合作。」

- 35 個 agent 的名次相關是 {n(SC.rank_correlation["self-play vs score_all", "35 agents"], 2)} [{n(SC.lo["self-play vs score_all", "35 agents"], 2)}, {n(SC.hi["self-play vs score_all", "35 agents"], 2)}]。拿掉 SP 之後是 {n(SC.rank_correlation["self-play vs score_all", "without SP (30)"], 2)} [{n(SC.lo["self-play vs score_all", "without SP (30)"], 2)}, {n(SC.hi["self-play vs score_all", "without SP (30)"], 2)}],看不出關係。
- E3T 和自己玩有 {n(S.stuck["e3t"])}% 的對局只拿 40 分以下,其他方法都不到 1%。

**注意:** 這三個定義是我們自己訂的,你們同意才能用。「會合作」和「會適應」的名次幾乎一樣,所以分開這兩個沒有多看到什麼。

## 2.16 改良的黑箱測試

**做法:** 和 2.8 一樣連玩兩局,但多了一個確定會適應的 Bayesian 對照組,並且只看第二局的前 200 步、High Headroom 的隊友。

{table(["", "Bayesian", "我們練的 GRU", "公開的五種平均", "其中 HSP"], [["同一人 − 不同人", *[ci(TG.loc[("high", "first_half", m)]) for m in ("bayes", "gru", "all 5", "hsp")]]])}

**結果:** 照事先寫的規則,兩個對照組都要大於 0,這個測試才能用來判斷單一 agent。只有 Bayesian 做到,所以**還是不能用**。

**為什麼這麼小:** Bayesian 在 25 步內就能重新認出隊友,所以帶著上一局的記憶,最多只省下這 25 步。

## 2.17 兩個補算

- **用 E3T 當分組的基準(助教的建議):** HSP 在 Low 是第 4,在 High 是第 1。K = 3、4、5 時,它相對 MEP 變強 30.8 [7.8, 54.2]、25.1 [1.4, 48.9]、23.4 [2.8, 45.0] 分,區間都大於 0。但 E3T 沒和這些隊友練過,差距也包含它本來就不熟,所以只能當輔助。
- **PPO Generalist 配沒練過的隊友:** 原本是 161.3 ± 1.3 分,多練一倍之後是 {g["n"](NR["own mean"]["half-trained partners", "rl0"])} ± {g["n"](NR["own sd"]["half-trained partners", "rl0"])} 分,MEP 是 174.1 分。所以多練之後,沒有記憶的網路在沒看過的隊友上也追上了公開方法的第一名。"""


def hsp(g):
    n, ci, WR, WY, NAME = g["n"], g["ci"], g["WR"], g["WY"], g["NAME"]; M5 = [m for m in g["ALL"] if m != "sp"]; ch = lambda m, v, d=1: n(WR.loc[(f"mode 4: change {m}", v), "mean"], d); rel = lambda v: WR.loc[("mode 4: HSP change - mean change of the other five without SP", v)]; sgn = lambda x: ("+" if x > 0 else "") + n(x)
    loss = lambda m, w: n(WR.loc[(f"mode 4: {m} loss, memory {w}", "score"), "mean"]) if (f"mode 4: {m} loss, memory {w}", "score") in WR.index else "無"
    rows = [[NAME[m], n(-WR.loc[(f"mode 4: change {m}", "score"), "mean"]), loss(m, "erased at every change"), *[sgn(WR.loc[(f"mode 4: change {m}", v), "mean"]) for v in ("same_job", "still", "ego_pot", "ego_deliver")]] for m in ("hsp", "fcp", "mep", "traj", "cole", "e3t")]
    r = {v: rel(v) for v in ("same_job", "still", "pause", "ego_pot", "ego_deliver")}; steps = [n(WR.loc[(f"mode {i}: hsp loss, memory kept", "score"), "mean"]) for i in (1, 2, 3, 4)]; er = WR.loc[("mode 4: hsp erased - kept", "score")]
    return f"""## 2.14 HSP 為什麼在 S2 掉最多

**做法:** 每種方法都和 20 個隊友玩,換人的速度從不換到 S2,記下兩個人各做了什麼。有記憶的方法另外跑一個版本:隊友一換,就清空記憶。下表是「S2 減掉不換」的變化。

{g["table"](["方法", "掉幾分", "清空記憶後掉幾分", "兩人做同一份工作的時間(百分點)", "站著不動(步)", "放進鍋子的洋蔥(個)", "送出的湯(碗)"], rows)}

- **不是因為記得舊的隊友。** 一換人就清空記憶,HSP 反而多掉 {n(-er["mean"])} 分 {g["iv"](-er["hi"], -er["lo"])}。
- **看不出是搶同一份工作。** 這個時間的變化,HSP 和其他五種方法(不含 SP)差 {ci(r["same_job"])} 個百分點。
- **可能是在等隊友,但只能解釋一小部分。** HSP 是唯一站著不動變多的方法,比那五種多 {ci(r["still"])} 步。HSP 平均 58 步才送出一碗湯,所以這只值 4 分左右。
- **看得到的是 HSP 自己做的事變少。** 和那五種比,它少放 {n(-r["ego_pot"]["mean"])} 個洋蔥、少送 {n(-r["ego_deliver"]["mean"])} 碗湯。

**怎麼講:** 「HSP 在 S2 掉最多,不是因為還記得舊的隊友。換得越快它掉越多,每局換 2、8、20 次和 S2 依序掉 {"、".join(steps)} 分。原因我們還不知道。」

**注意:** 「站著不動」第一次算錯了,把走路也當成做事。修正後用同樣的亂數重跑,分數完全相同。"""


def status(g): return "" if g["FINAL"] else "\n\n**還在跑的只有 2.11 的訓練量檢查,下午 4 點左右有結果。**"


def note_22(g): return "- 這裡的 Low／High 是用 2.1 的 Headroom 分的。改用多練一倍的 PPO Generalist 重新分組,HSP 在 High 還是三種 K 都第 1,領先 MEP 3.3、0.3、6.5 分,也還是在誤差內。"


def slide_13(g): return "先不要換,等 2.11 的結果"


def slide_20(g): return "Headroom 等 2.11"


def qa(g):
    n, BU = g["n"], g["BU"]
    return f"""**PPO Generalist 練夠了嗎?** 還沒有。它停止訓練時分數還在上升,多練一倍就從 230.6 進步到 {n(BU['mean']['all', 'gen 2x (rl0)'])} 分,追上 Specialist。Specialist 也還沒練夠,所以我們正在把兩邊都練更久再比(2.11)。"""


def talk(g):
    n, V, S2, NA = g["n"], g["V"], g["S2"], g["NA"]
    return g["table"](["順序", "時間", "講什麼", "圖"], [
        ["1", "40 秒", "S2 的疑問:沒有記憶的 E3T 和 MEP 並列第一,那 S2 考的到底是什麼?", "原本的 S2 表"],
        ["2", "30 秒", "兩個問題和我們原本的預期:agent 有沒有用到隊友的過去?benchmark 有多獎勵適應?", "無"],
        ["3", "70 秒", "agent 主要看眼前,很少用記憶,HSP 用得最多", "ta_5"],
        ["4", "60 秒", "benchmark 有多獎勵適應:**等 2.11 的結果再定。** 現在就能講的是:用 PPO 直接練的 GRU 沒有學會記住隊友,分數也沒有比較低", "2.13 的表"],
        ["5", "50 秒", f"回答 S2:名次改變是因為隊友會換。換得越快,認識隊友越不值錢,從 {n(S2['mean'][0, 'headroom'])} 分降到 {n(S2['mean'][4, 'headroom'])} 分", "ta_4,備用 2.12 的表"],
        ["6", "50 秒", "結論:只看總分,看不出 agent 會不會適應。例如 COLE 和自己玩第 1,和官方隊友玩第 6", "2.15 的表"]])


def rules(g):
    return [["2.12 S2 用 20 個隊友", "區間和三次都大於 0,才說那個速度下認識隊友有用", "不換、每局 2 次成立,8 次以上不成立"], ["2.12 S2 用 20 個隊友", "換得越快,認識隊友越不值錢", "成立"],
            ["2.13 沒有東西可記的 GRU", "Same − Other 的區間包含 0", "成立"], ["2.13 用 PPO 練的 GRU", "區間大於 0,才說另一種練法也量得到", "**不成立**,它沒有學會記住隊友"],
            *hsp_rules(g),
            ["2.15 會玩和會合作", "名次不同,才說總分混在一起", "會玩和另外兩個不同,但會合作和會適應幾乎一樣"], ["2.16 改良的黑箱測試", "兩個對照組都大於 0,才能用來判斷單一 agent", "**不成立**,只有 Bayesian 大於 0"],
            ["2.11 訓練量", "兩倍對兩倍、兩倍對四倍的區間和三次都大於 0,才說適應平均有用", "正在跑"]]


def hsp_rules(g):
    r = lambda v: g["WR"].loc[("mode 4: HSP change - mean change of the other five without SP", v)]; both = r("still")["lo"] > 0 and r("pause")["lo"] > 0
    return [["2.14 HSP 的掉分", "清空記憶後少掉一半以上,才說是舊記憶造成的", "**不成立**,反而多掉"], ["2.14 HSP 的掉分", "做同一份工作的時間,增加得比其他方法多", "**不成立**" if r("same_job")["lo"] <= 0 else "成立"],
            ["2.14 HSP 的掉分", "站著不動、兩人都沒做事的時間,增加得比其他方法多", f"成立,但只多約 {r('still')['mean']:.0f} 步" if both else "**一半**,只有一項的區間大於 0" if r("still")["lo"] > 0 or r("pause")["lo"] > 0 else "**不成立**"]]
