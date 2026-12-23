"""Writes docs/claude/TA_RERUN.md. Numbers come from results/tables/ta_*.csv (rerun_numbers.py), figures from rerun_figures.py."""
import analyze as A
import os, re
import numpy as np, pandas as pd
from rerun_numbers import NAME
T = lambda f, **k: pd.read_csv(f"{A.RES}/tables/ta_{f}.csv", **k); MEM = ["mep", "fcp", "traj", "hsp", "cole"]; ALL = ["mep", "fcp", "hsp", "traj", "e3t", "cole", "sp"]; L3 = ["random1", "random3", "unident_s"]
n = lambda x, d=1: f"{x:.{d}f}".replace("-", "−")
pm = lambda r, d=1: f"{n(r['mean'], d)} ± {n(r['sd'], d)}"
iv = lambda lo, hi: f"[{n(lo)}, {n(hi)}]"
ci = lambda r: f"{n(r['mean'] if abs(r['mean']) >= .05 else 0)} {iv(r['lo'], r['hi'])}"
def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows])
def ix(t, *k): return t.drop_duplicates(list(k)).set_index(list(k) if len(k) > 1 else k[0])

H, HM, HP = ix(T("headroom_R"), "what"), ix(T("headroom_M"), "what"), T("headroom_R1"); K, S = T("ranking_R"), T("ranking_R1"); KM, SM = T("ranking_M"), T("ranking_M1"); KA, SA = T("ranking_RM"), T("ranking_RM1"); O = ix(T("s2"), "tag", "what")
V, VR = ix(T("view1"), "group", "what"), T("view", header=[0, 1], index_col=0); G = ix(T("gru1"), "partners", "what"); LT, CH, W = ix(T("late1"), "group", "what"), ix(T("change1"), "group", "what"), ix(T("warm1"), "group", "what"); X, XE = ix(T("cross").rename(columns={"std": "sd"}), "side", "mode", "method"), ix(T("cross1"), "pair", "what"); P = ix(T("probe"), "method")
GR = T("gru", header=[0, 1]); GR = GR[GR.iloc[:, 1 if "level" not in str(GR.columns[0]) else 0].astype(str).str.contains("trained")].iloc[0]; gr = lambda c: f"{n(float(GR[(c, 'mean')]))} ± {n(float(GR[(c, 'sd')]))}"
rk = lambda t, k, side, m: t[(t.K == k) & (t.side == side) & (t.method == m)].iloc[0]; sh = lambda t, k, m="hsp": t[(t.K == k) & (t.method == m)].iloc[0]
runs = lambda r: str(r["runs"]).split("/"); HP["sd"] = np.std(HP[["spec1", "spec2", "spec3"]].to_numpy() - HP[["gen1", "gen2", "gen3"]].to_numpy(), axis=1, ddof=1); F = [f"s2final{i}" for i in range(5)]
MD = f"""# 助教會議後的重跑結果

給 Group 15 組員:做 12/24 投影片、回答助教用。2026-12-23 上午整理。

會議後列出的 9 項重跑全部跑完,沒有失敗:新訓練 141 個網路,新跑約 29 萬局。每一項「怎樣才算成立」都在開跑前寫好,對照在 6.4 節。

- **±** 是 std:公開的 agent 是 5 個 checkpoint,我們自己練的網路是 3 次訓練。
- **[ ]** 是 95% 區間:checkpoint(或訓練次數)和隊友一起重抽。
- 頁碼是 12/22 給助教看的那份簡報。

# 1. 先看這一頁

## 可以講的四個結論

{table(["結論", "數字", "圖"], [
["**1. 適應有用,但空間有限**", f"知道隊友是誰的 Specialist 拿 {pm(H.loc['specialist'])} 分,不知道的 PPO Generalist 拿 {pm(H.loc['PPO generalist'])} 分。差 {pm(H.loc['headroom'])} 分 {iv(H.lo['headroom'], H.hi['headroom'])},三次訓練都大於 0", "ta_1"],
["**2. 值不值得認識,看隊友是誰**", f"一半的隊友值 {pm(H.loc['high partners, chosen with two runs, measured with the third'])} 分,另一半只值 {pm(H.loc['low partners, chosen with two runs, measured with the third'])} 分", "ta_1"],
["**3. 公開的 agent 主要看眼前,很少用記憶**", f"眼前的隊友換錯,少 {ci(V.loc[('all 5', 'see_now')])} 分。只有記憶裡的隊友換錯,少 {ci(V.loc[('all 5', 'memory')])} 分。HSP 用得最多:{ci(V.loc[('hsp', 'memory')])} 分", "ta_5、ta_6"],
["**4. S2 改變名次,主要是因為隊友會換**", f"E3T 相對 MEP 的分數:「隊友會換」讓它多 {ci(XE.loc[('e3t - mep', 'effect of switching')])} 分,「隊友值得認識」只多 {ci(XE.loc[('e3t - mep', 'effect of high headroom')])} 分", "ta_4、ta_3"]])}

## 不要講的四句話

{table(["不要講", "原因", "改成"], [
["HSP 在 High Headroom 贏過 MEP", f"三種切法它都是第 1,但差距都在誤差內,最大的一次是 {n(sh(S, 3).high)} {iv(sh(S, 3).h_lo, sh(S, 3).h_hi)}", "HSP 從第 3 升到第 1,但前三名分不出高下"],
["這個 benchmark 幾乎不需要適應(93%)", f"{n(H['mean']['headroom'])} 分明顯大於 0。93% 是以 0 分為基準,會讓差距看起來很小", f"適應有用,但空間有限。拿錯 Specialist 當 0%、拿對當 100%,PPO Generalist 在 {pm(H.loc['% from wrong to right'])}%"],
["在 S2 知道隊友是誰反而更差(−5.3 分)", f"舊的測試有一半的隊友配錯 Specialist,又用 Merge 當基準。修好之後是 {ci(O.loc[(F[4], 'oracle - generalist')])} 分,看不出差別", f"隊友換得越快,認識他越不值錢:{n(O['mean'][F[0], 'oracle - generalist'])} → {n(O['mean'][F[1], 'oracle - generalist'])} → 約 0 分"],
["黑箱測試證明 agent 沒有用記憶", f"我們自己練的 GRU 確定會用記憶,這個測試也只量到 {ci(W.loc[('gru', 'known_unknown')])} 分,代表它不夠靈敏", "黑箱測試沒有看到 agent 把記憶帶到下一局"]])}

# 2. 每一項的結果

## 2.1 Specialist 和 PPO Generalist 各練 3 次(第 13 頁)

**助教的要求:** 至少 3 個 seeds、要有 std,基準用 PPO Generalist,不要用 Merge。

{table(["", "第 1 次", "第 2 次", "第 3 次", "平均 ± std", "95% 區間"], [[lab, *map(lambda v: n(float(v)), runs(H.loc[k])), pm(H.loc[k]), iv(H.lo[k], H.hi[k])] for k, lab in (("specialist", "Specialist(拿對)"), ("PPO generalist", "PPO Generalist"), ("wrong specialist", "Specialist(拿錯)"), ("headroom", "**Headroom = 拿對 − PPO Generalist**"), ("headroom random1", "Headroom(random1 這張圖)"), ("headroom random3", "Headroom(random3 這張圖)"), ("headroom unident_s", "Headroom(unident_s 這張圖)"))])}

![](fig/ta_1_headroom.png)

**怎麼講:** 「知道隊友是誰,平均多拿 {n(H['mean']['headroom'], 0)} 分。三次訓練都是正的,所以適應有用。但這些分數集中在一部分隊友身上。」

**注意:**
- 「一半 {n(H['mean']['high partners, chosen with two runs, measured with the third'], 0)} 分、一半 {n(H['mean']['low partners, chosen with two runs, measured with the third'], 0)} 分」是用兩次訓練分組、用第三次量的,所以不是挑出來的運氣。
- 單一隊友的數字不穩,例如 random1 的 bias1 是 58 ± 52。要舉例就用 unident_s 的 bias10,它是 88 ± 3 分(拿對 138,PPO Generalist 50),三次都很接近。

## 2.2 切成 Low／High Headroom 再比(第 17 頁,助教建議的主軸)

**做法:** 每張圖有 10 個練完的隊友,依 Headroom 排序,最高的 K 個是 High,最低的 K 個是 Low。下表是 K = 5,所有隊友都用到。

{table(["方法", "Low:分數(名次)", "High:分數(名次)", "BR-Prox 全部", "BR-Prox Low", "BR-Prox High"], [[NAME[m], f"{pm(rk(K, 5, 'low', m))}({rk(K, 5, 'low', m)['rank']})", f"{pm(rk(K, 5, 'high', m))}({rk(K, 5, 'high', m)['rank']})", *[f"{n(rk(K, 5, w, m).brprox)}% ± {n(rk(K, 5, w, m).br_sd)}" for w in ("all", "low", "high")]] for m in ALL])}

BR-Prox 是「拿到最佳搭檔分數的幾 %」。這裡的最佳搭檔是我們練的 Specialist(3 次平均),不是 ZSC-Eval 官方的。

{table(["HSP − MEP(分)", "Low", "High", "High − Low"], [[f"K = {k}", f"{n(sh(S, k).low)} {iv(sh(S, k).l_lo, sh(S, k).l_hi)}", f"{n(sh(S, k).high)} {iv(sh(S, k).h_lo, sh(S, k).h_hi)}", f"{n(sh(S, k)['shift'])} {iv(sh(S, k).lo, sh(S, k).hi)}"] for k in (3, 4, 5)] + [["全部 20 個隊友,各取 10 個", f"{n(sh(SA, 10).low)} {iv(sh(SA, 10).l_lo, sh(SA, 10).l_hi)}", f"{n(sh(SA, 10).high)} {iv(sh(SA, 10).h_lo, sh(SA, 10).h_hi)}", f"{n(sh(SA, 10)['shift'])} {iv(sh(SA, 10).lo, sh(SA, 10).hi)}"]])}

![](fig/ta_2_low_high.png)

**怎麼講:** 「只看平均,MEP 第 1。把隊友分開之後,它在不太需要適應的隊友上還是第 1,在值得認識的隊友上就和 HSP、FCP 分不出高下。只看總分會漏掉這件事。」

**最能支持助教說法的一列是最後一列。** 把練到一半的隊友也放進來,HSP 在 Low 明顯輸 MEP {n(-sh(SA, 10).low)} 分,在 High 只差 {n(-sh(SA, 10).high)} 分。但這是看到結果後才加的分析,而且 Low 的 30 個隊友裡有 19 個是練到一半的,講的時候要說明。

**注意:**
- MEP 在 Low 的領先,K = 3 到 5 也都在誤差內。只有把 20 個隊友都放進來時才明顯。
- 事先寫的規則是「三種 K 的 High − Low 區間都要大於 0,才能說 HSP 相對變強」,只有 K = 3 成立,所以**不能說 HSP 相對變強**。
- 12/22 晚上的整理說大多數區間不含 0,那時只重抽 checkpoint。照規則連隊友一起重抽,區間就變寬了。

## 2.3 S2 的 Oracle,從不換隊友開始(第 16 頁)

**助教的問題:** 第 13 頁說認識隊友有用,第 16 頁的 Oracle 卻更差,為什麼相反?

**做法:** 每張圖用同樣的 10 個隊友,只改變換人的速度。兩邊都和這 10 個隊友練過,各練 3 次。

{table(["每局換幾次人", "0", "2", "8", "20", "30(S2 Reactive)"], [["Specialist(永遠拿對)"] + [pm(O.loc[(t, 'oracle')]) for t in F], ["PPO Generalist"] + [pm(O.loc[(t, 'generalist')]) for t in F], ["**差距**"] + [f"**{n(O['mean'][t, 'oracle - generalist'])}** {iv(O.lo[t, 'oracle - generalist'], O.hi[t, 'oracle - generalist'])}" for t in F]])}

![](fig/ta_3_switching.png)

**怎麼回答:** 「兩頁沒有矛盾。不換人的時候,這裡量到 {n(O['mean'][F[0], 'oracle - generalist'])} 分,和第 13 頁的 {n(H['mean']['headroom'])} 分一致。換得越快,認識隊友越不值錢,到 S2 的速度就看不出差別。」

**之前為什麼是負的:**
- S2 的 20 個隊友有一半是練到一半的版本,之前給的是同一個隊友「練完」版本的 Specialist,等於拿錯。
- 全部 20 個隊友都拿對之後,Oracle 多 {ci(O.loc[('s2all4', 'oracle - generalist')])} 分。但這個比較只用第 1 次訓練,而且不公平,因為 PPO Generalist 沒有和練到一半的隊友練過。所以主要看上面那張表。

**可能的原因(還沒驗證):** Specialist 是和不會換的隊友練的。它的打法要隊友持續配合好幾步才有用,隊友太快換掉就用不上。

## 2.4 把 Ghost 拆開(第 7–9 頁)

**助教說得對:** 舊的 Ghost 讓 agent 看到錯的隊友,這個畫面也會寫進記憶,所以兩個都錯了。這次分開換:
- **只有眼前錯:** 做決定時看到錯的隊友,寫進記憶的是真的畫面。
- **只有記憶錯:** 做決定時看到真的隊友,寫進記憶的隊友是錯的。對照組寫進同一位隊友在另一局的樣子,兩者相減。agent 自己、鍋子和檯面在記憶裡都是對的。

{table(["方法", "只有眼前錯,少幾分", "只有記憶錯,少幾分", "舊 Ghost(兩個都錯)"], [[NAME[m] if m in NAME else m, ci(V.loc[(m, "see_now")]), ci(V.loc[(m, "memory")]), ci(V.loc[(m, "old_ghost")])] for m in MEM] + [["**五種平均**", *[f"**{ci(V.loc[('all 5', w)])}**" for w in ("see_now", "memory", "old_ghost")]], ["我們練的 GRU", *[ci(V.loc[("gru", w)]) for w in ("see_now", "memory", "old_ghost")]], ["E3T(沒有記憶)", ci(V.loc[("e3t", "see_now")]), "無", "無"]])}

![](fig/ta_5_view_or_memory.png)

**怎麼講:** 「agent 主要對眼前的隊友做反應。記憶裡的隊友影響很小,HSP 最多。」這和舊的 Same − Other(平均 4.8 分,HSP 13.7 分)結論相同,但更乾淨。

**注意:** 我事先預測只有 HSP 會明顯大於 0,不完全對。FCP、TrajeDi、COLE 的區間也剛好大於 0,只是都不到 5 分。所以說「很少」,不要說「沒有」。

## 2.5 一般的 GRU 學得會認隊友嗎(第 14 頁)

**助教的問題:** Bayesian 的對照組太特別,一般的 GRU 能不能做到?

{table(["我們練的 GRU(3 次)", "Own", "Same", "Other", "記憶清空", "Same − Other"], [["和練過的隊友", gr("own"), gr("same"), gr("other"), gr("wipe"), f"{pm(G.loc[('trained', 'memory')])} {iv(G.lo['trained', 'memory'], G.hi['trained', 'memory'])}"]])}

**怎麼講:** 「可以。三次訓練的 Same − Other 是 {'、'.join(runs(G.loc[('trained', 'memory')]))} 分,都大於 0。用同樣方法訓練、但沒有記憶的網路,比它少 7.5 分 [3.0, 12.2]。」

拆開的測試(2.4)也看得到:只有記憶裡的隊友換錯,少 {ci(G.loc[('trained', 'view_memory')])} 分。

**弱點要先想好:** 把它的記憶清空,只少 {ci(G.loc[('trained', 'all_memory')])} 分,看不出差別。所以它會用記憶,但不太靠記憶,這也符合「適應的空間有限」。

## 2.6 舊記憶,和中途只換一次記憶(第 10、19 頁)

**助教的質疑:** Same − Other 會不會只是「別人的記憶會弄壞 agent」?

{table(["方法", "Same − Other(原本)", "改用 20–80 步前的記憶", "中途只換一次記憶"], [[NAME.get(m, "HSP 以外四種平均"), ci(LT.loc[(m, "normal")]), ci(LT.loc[(m, "late")]), ci(CH.loc[(m, "new_old")])] for m in MEM + ["other 4"]])}

![](fig/ta_6_memory_tests.png)

**怎麼講:** 「Same 和 Other 都是別人的記憶,差別只有隊友是不是同一個。就算記憶是 20–80 步前的,HSP 還是差 {n(LT['mean']['hsp', 'late'])} 分,所以不是因為兩局剛好同步。」

**注意:** 記憶只換一次,五種方法都沒有影響,包括 HSP。最可能的原因是記憶很快就被這一局的畫面蓋過去。

## 2.7 會不會換 × 值不值得認識(第 16、17 頁)

助教說這是兩個獨立的軸,可以疊加。這次用新的對局把四種組合都跑了一遍。

{table(["方法(名次)", "Low,不換", "Low,會換", "High,不換", "High,會換"], [[NAME[m], *[f"{pm(X.loc[(s, o, m)])}({int(X['rank'][s, o, m])})" for s in ("low", "high") for o in ("fixed", "s2")]] for m in ALL])}

下表是和 MEP 的差距被哪一個軸改變:

{table(["", "隊友會換的影響", "隊友值得認識的影響"], [[lab, ci(XE.loc[(k, "effect of switching")]), ci(XE.loc[(k, "effect of high headroom")])] for k, lab in (("e3t - mep", "E3T − MEP"), ("hsp - mep", "HSP − MEP"), ("fcp - mep", "FCP − MEP"), ("oracle - generalist", "Specialist − PPO Generalist"))])}

![](fig/ta_4_two_by_two.png)

**怎麼講:** 「S2 把 E3T 推上來、把 HSP 拉下去,主要都是因為隊友會換。所以 S2 考的是能不能應付換人,不是認不認識隊友。」

**E3T 為什麼上升:** 隊友固定時,E3T 有 22–23% 的對局只拿 40 分以下(最多兩碗湯),等於整局卡住,MEP 是 5–17%。隊友會換之後,兩個都降到 4% 以下。換人讓 E3T 不會整局卡在同一個隊友身上。這是看到結果後才查的,只能當作可能的解釋。

## 2.8 黑箱測試:連玩兩局

**做法:** 完全不打開 agent。先玩一局,再玩第二局,比較第一局的隊友是同一個還是不同人。如果 agent 會認識隊友,同一個人應該比較高分。

{table(["", "MEP", "FCP", "TrajeDi", "HSP", "COLE", "五種平均", "我們練的 GRU"], [["同一人 − 不同人", *[ci(W.loc[(m, "known_unknown")]) for m in MEM + ["all 5", "gru"]]]])}

**怎麼講:** 「公開的五種方法都看不出差別。」

**注意:** 這個測試不夠靈敏。我們的 GRU 確定會用記憶,也只量到 {n(W['mean']['gru', 'known_unknown'])} 分,而且區間碰到 0。所以它只能當輔助,不能當主要證據。

## 2.9 30 個練到一半的隊友(第 18 頁)

{table(["", "數字"], [["Headroom(3 次)", f"{pm(HM.loc['headroom'])} {iv(HM.lo['headroom'], HM.hi['headroom'])},三次是 {'、'.join(runs(HM.loc['headroom']))}"]] + [[f"HSP − MEP,K = {k}", f"Low {n(sh(SM, k).low)},High {n(sh(SM, k).high)},相差 {n(sh(SM, k)['shift'])} {iv(sh(SM, k).lo, sh(SM, k).hi)};HSP 第 {rk(KM, k, 'low', 'hsp')['rank']} → 第 {rk(KM, k, 'high', 'hsp')['rank']}"] for k in (3, 4, 5)])}

**怎麼講:** 「換一批隊友,適應還是有用,但只有一半大。HSP 和 MEP 的差距在 High 都比較小,方向相同,但不顯著,HSP 也沒有變成第 1。」

## 2.10 從記憶猜隊友是誰

用每個 agent 的記憶猜現在是 20 個隊友裡的哪一個,再和「只看當下畫面」比。亂猜是 5%。

{table(["", "MEP", "FCP", "TrajeDi", "HSP", "COLE", "五種平均"], [["用記憶猜對", *[f"{n(P.memory[m])}%" for m in MEM + ["all 5"]]], ["只看當下猜對", *[f"{n(P.frame[m])}%" for m in MEM + ["all 5"]]], ["差距(百分點)", *[f"{n(P['diff'][m])} {iv(P.lo[m], P.hi[m])}" for m in MEM + ["all 5"]]]])}

**怎麼講:** 「公開的 agent 的記憶裡,幾乎沒有『隊友是誰』的資訊。記憶比當下畫面多出來的部分,HSP 最多,和它最會用記憶一致。」這補上了之前沒測的一塊:看起來不是記住了不用,而是大多沒有記下來。資訊其實是有的,我們的 Bayesian 對照組比對隊友的動作,98% 的對局在 25 步內就認出來。

**注意:** 這裡用的是線性分類器。它讀不出來,不代表記憶裡完全沒有。

# 3. 投影片上要換掉的數字

{table(["頁", "原本", "換成"], [
["7–8", "Ghost 只說換掉隊友的畫面", "說明舊的 Ghost 連記憶也錯,改用拆開的版本(2.4)"],
["9", "只有差值:45.1、30.0、4.8", "先放四根 bar 的原始分數和 std(ta_0,下圖),再放拆開的結果(ta_5)"],
["10", "舊記憶的檢查只有 HSP", "五種方法都有(2.6)"],
["11–12", "基準是 Merge 和 PPO 取較高的", "只用 PPO Generalist"],
["13", "106、229、235、253;17.5 分;93%", f"{pm(H.loc['wrong specialist'])}、{pm(H.loc['PPO generalist'])}、拿掉 Merge、{pm(H.loc['specialist'])};{pm(H.loc['headroom'])} 分;{pm(H.loc['% from wrong to right'])}%"],
["14", "GRU 只練 1 次:243、228、206", f"練 3 次:{gr('own')}、{gr('same')}、{gr('other')}"],
["16", "S2 的 Headroom 是 −5.3", "換成 ta_3 那條線"],
["17", "HSP 第 4 → 第 1,只有名次", "HSP 第 3 → 第 1,附分數、std,並說明差距在誤差內(ta_2)"],
["18", "HSP − MEP 的差距 +9.2 [1.8, 16.4],成立", f"{ci(dict(mean=sh(SM, 3)['shift'], lo=sh(SM, 3).lo, hi=sh(SM, 3).hi))},方向相同但不顯著"],
["20", "4.8 分、17.5 分", f"{n(V['mean']['all 5', 'memory'])} 分、{n(H['mean']['headroom'])} 分"]])}

![](fig/ta_0_raw_scores.png)

# 4. 助教問過的問題

**分數是什麼?** 兩個人一起拿的總分,一碗湯 20 分,一局 400 步。

**State 裡有什麼?Ghost 換掉哪些?** 有兩個人的位置、方向和手上的東西,還有鍋子和檯面。Ghost 只換隊友的位置、方向和手上的東西。

**Ego agent 怎麼來的?** ZSC-Eval 公開的 7 種方法,各 5 個 checkpoint。我們沒有重訓。

**Headroom 和 BR-Prox 差在哪?** BR-Prox 評 agent:它拿到最佳搭檔分數的幾 %。Headroom 評隊友:認識他能多拿幾分。兩個可以一起用:先用 Headroom 把隊友分組,再看每個方法在兩組的 BR-Prox。

**Specialist 有記憶嗎?** 沒有,會議上講錯了。它和 PPO Generalist 是同一種網路、同一個起點(E3T)。差別是 Specialist 只和一個隊友練,PPO Generalist 和 10 個隊友練,步數是 Specialist 的 5 倍。

**PPO Generalist 為什麼比所有 ego agent 都高分?** 它和這 10 個隊友練過,ego agent 沒有。換成大家都沒練過的隊友,PPO Generalist 是 160 分(只測了第 1 次訓練的),MEP 是 174 分。

**HSP 在 High 比較好,是因為它會用記憶嗎?** 還沒有證明。HSP 訓練時就和有隱藏偏好的隊友練過,官方隊友也是用類似的方法做出來的,這也可能是原因。

**為什麼拿掉 Merge?** 它是跟著 Specialist 學的(DAgger),不是一般的 RL 訓練。現在只把它當成 GRU 對照組的「沒有記憶」版本。

**Bayesian 是哪一篇?** 我們引用的是 PLASTIC(Barrett et al., 2017)。它知道每種隊友會怎麼做,才算得出機率,所以只用來確認我們的測試抓得到會適應的 agent,不是我們提出的方法。

**信賴區間怎麼算?** 重抽 2,000 次,每次重新抽 checkpoint(或訓練次數)和隊友,取中間 95%。S2 的 Oracle 和 2 × 2 那兩項重抽 1,000 次,抽的是訓練次數(或 checkpoint)和對局。

**S2 的隊友,兩邊都沒看過嗎?** 20 個裡有 10 個兩邊都練過,另外 10 個兩邊都沒練過。這次主要的比較只用兩邊都練過的 10 個。

**總共跑了多少?** 記憶移植 87,000 局(會議上寫的 1,700 是錯的)。這次重跑約 29 萬局、141 次訓練。

**這些結論的範圍?** 三張圖、官方的隊友、我們練的 Specialist。Headroom 是用這些 Specialist 估的,不是理論上限。

# 5. 五分鐘簡報的建議順序

{table(["順序", "時間", "講什麼", "圖"], [
["1", "40 秒", "S2 的疑問:沒有記憶的 E3T 和 MEP 並列第一,那 S2 考的到底是什麼?", "原本的 S2 表"],
["2", "30 秒", "兩個問題和我們原本的預期:agent 有沒有用到隊友的過去?benchmark 有多獎勵適應?", "無"],
["3", "70 秒", "agent 主要看眼前,很少用記憶,HSP 用得最多", "ta_5"],
["4", "60 秒", "認識隊友值 20 分,但一半的隊友值 30 分,另一半只值 10 分", "ta_1"],
["5", "50 秒", "所以要分開評分:在值得認識的隊友上,MEP 不再領先,HSP 升到第 1,但差距在誤差內", "ta_2"],
["6", "50 秒", "回答 S2:它考的是應付換人,不是認識隊友", "ta_4,備用 ta_3"]])}

其他的圖和表當備用頁。

# 6. 附錄

## 6.1 K = 3 和 K = 4 的分數

{table(["方法", "K = 3,Low", "K = 3,High", "K = 4,Low", "K = 4,High"], [[NAME[m], *[f"{pm(rk(K, k, w, m))}({rk(K, k, w, m)['rank']})" for k in (3, 4) for w in ("low", "high")]] for m in ALL])}

重抽 2,000 次,HSP 在 High 排第 1 的比例:K = 3 是 92%,K = 4 是 82%,K = 5 是 50%。

## 6.2 拆開 Ghost 的原始分數

{table(["方法", "Own", "只有眼前錯", "只有記憶錯", "對照:記憶是同一位隊友的另一局", "兩個都錯"], [[NAME[m], *[f"{n(VR.loc[m, (c, 'mean')])} ± {n(VR.loc[m, (c, 'sd')])}" if not np.isnan(VR.loc[m, (c, "mean")]) else "無" for c in ("own", "now", "mother", "msame", "both")]] for m in MEM + ["gru", "e3t", "sp"]])}

## 6.3 每個隊友的 Headroom(3 次平均 ± std)

{chr(10).join(f"- **{l}:** " + "、".join(f"{r.partner.split('_')[0]} {n(r.v, 0)} ± {n(r.sd, 0)}" for r in HP[HP.layout == l].sort_values("v", ascending=False).itertuples()) for l in L3)}

## 6.4 和事先寫的規則對照

{table(["項目", "事先寫的", "結果"], [
["1. Headroom", "區間和三次訓練都大於 0,才說適應有用", "成立"],
["2. Low／High", "三種 K 的 HSP 都第 1,才說第 1", "成立,但差距在誤差內"],
["2. Low／High", "三種 K 的區間都大於 0,才說 HSP 相對變強", "**不成立**,只有 K = 3"],
["3. S2 的 Oracle", "不換人時和第 1 項差不到 5 分", f"成立,差 {n(abs(O['mean'][F[0], 'oracle - generalist'] - H['mean']['headroom']))} 分"],
["3. S2 的 Oracle", "換得越快,認識隊友越不值錢", "成立"],
["4. 拆開 Ghost", "眼前的影響遠大於記憶", "成立"],
["4. 拆開 Ghost", "只有 HSP 的記憶明顯大於 0", "**一半**,FCP、TrajeDi、COLE 也略大於 0"],
["5. GRU 對照組", "三次的 Same − Other 都大於 0", "成立"],
["6. 舊記憶", "HSP 以外四種都不到 5 分", "成立"],
["7. 2 × 2", "沒有預測方向", "名次主要被「會換」改變"],
["8. 黑箱測試", "公開的五種接近 0", "成立"],
["8. 黑箱測試", "GRU 對照組大於 0", "**不成立**,區間碰到 0"],
["9. 練到一半的隊友", "適應有用:區間和三次都大於 0", "成立"],
["9. 練到一半的隊友", "HSP 相對變強、第 1", "**不成立**"],
["10. 從記憶猜隊友", "記憶比當下畫面猜得準", f"成立,但只多 {n(P['diff']['all 5'])} 個百分點"]])}

## 6.5 檔案位置

- 圖:`docs/claude/fig/ta_0` 到 `ta_6`,一張對應一頁投影片。
- 表格:`experiments/claude/results/tables/ta_*.csv`。
- 程式:`experiments/claude/rerun.py`(模擬)、`rerun_numbers.py`(統計)、`rerun_figures.py`(畫圖)、`rerun_report.py`(這份文件)。
- 事先寫的規則:`docs/claude/PREREG.md` 最後一節。
- `REPORT.pdf`(36 頁)和 12/22 的簡報還是舊的數字。有衝突時,以這份文件為準。
"""


def zh(t):
    """full-width punctuation in Chinese text; code, pictures, thousands and intervals stay as they are"""
    C = "\u4e00-\u9fff"; out = []
    for i, p in enumerate(re.split(r"(`[^`]*`|!\[\]\([^)]*\))", t)):
        if i % 2 == 0:
            p = re.sub(r",(?!\s)(?!\d{3}(?!\d))", "，", p); p = re.sub(r";(?!\s)", "；", p); p = re.sub(rf"\(([^()\n]*[{C}][^()\n]*)\)", r"（\1）", p)
            p = re.sub(rf"(?<=[{C}」』）%]):|:(?=[{C}「])", "：", p); p = re.sub(rf"(?<=[{C}」%])\?|\?(?=[{C}*])", "？", p)
        out.append(p)
    return "".join(out)


MD = zh(MD); open(os.path.join(A.RES, "..", "..", "..", "docs", "claude", "TA_RERUN.md"), "w", encoding="utf-8").write(MD); print(len(MD), "characters")
