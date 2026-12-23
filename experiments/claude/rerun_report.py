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
TB = lambda f: pd.read_csv(f"{A.RES}/tables/tb_{f}.csv"); BU = ix(TB("budget"), "partners", "what"); TG = ix(TB("twogames")[lambda q: q.what == "known_unknown"], "partners", "part", "group"); SP_, SC = ix(TB("selfplay"), "method"), ix(TB("selfplay1"), "pair", "agents"); NA, NR = ix(TB("newagents"), "partners", "group", "what"), ix(TB("newagents1"), "partners", "method"); S2 = ix(TB("s2all"), "mode", "what"); WY, WR = ix(TB("why"), "mode", "reset", "method"), ix(TB("why1"), "what", "value"); TR_ = "trained partners"
nr = lambda k, c: f"{n(NR[c + ' mean'][TR_, k])} ± {n(NR[c + ' sd'][TR_, k])}"; loss = lambda m, w: ci(WR.loc[(f"mode 4: {m} loss, memory {w}", "score")])
import text_budget as TX, text_final as TF
WHO = TB("who")
TF.load(globals())
MD = f"""# 助教會議後的重跑結果

給 Group 15 組員:做 12/24 投影片、回答助教用。2026-12-23 傍晚更新:2.1 到 2.3 換成練更久的數字,並加入 2.11 到 2.17。

會議後列出的 9 項重跑,和 12/23 白天補做的 5 項,都跑完了,沒有失敗。每一項「怎樣才算成立」都在開跑前寫好,對照在 6.4 節。

- **±** 是 std:公開的 agent 是 5 個 checkpoint,我們自己練的網路是 3 次訓練。
- **[ ]** 是 95% 區間:checkpoint(或訓練次數)和隊友一起重抽。
- 頁碼是 12/22 給助教看的那份簡報。

# 1. 先看這一頁

{TF.first(globals())}

# 2. 每一項的結果

{TF.core(globals())}

## 2.4 把 Ghost 拆開(第 7–9 頁)

**助教說得對:** 舊的 Ghost 讓 agent 看到錯的隊友,這個畫面也會寫進記憶,所以兩個都錯了。這次分開換:
- **只有眼前錯:** 做決定時看到錯的隊友,寫進記憶的是真的畫面。
- **只有記憶錯:** 做決定時看到真的隊友,寫進記憶的隊友是錯的。對照組寫進同一位隊友在另一局的樣子,兩者相減。agent 自己、鍋子和檯面在記憶裡都是對的。

{table(["方法", "只有眼前錯,少幾分", "只有記憶錯,少幾分", "舊 Ghost(兩個都錯)"], [[NAME[m] if m in NAME else m, ci(V.loc[(m, "see_now")]), ci(V.loc[(m, "memory")]), ci(V.loc[(m, "old_ghost")])] for m in MEM] + [["**五種平均**", *[f"**{ci(V.loc[('all 5', w)])}**" for w in ("see_now", "memory", "old_ghost")]], ["我們練的 GRU", *[ci(V.loc[("gru", w)]) for w in ("see_now", "memory", "old_ghost")]], ["E3T(沒有記憶)", ci(V.loc[("e3t", "see_now")]), "無", "無"]])}

![](fig/ta_5_view_or_memory.png)

**怎麼講:** 「agent 主要對眼前的隊友做反應。記憶裡的隊友影響很小,HSP 最多。」這和舊的 Same − Other(平均 4.8 分,HSP 13.7 分)結論相同,但更乾淨。

**記憶真的沒有被弄錯嗎?** 有檢查過(`verify_ghost.py`)。五種方法、三張圖、每局 400 步,「只有眼前錯」的記憶和只看真畫面時完全相同,差 0;「只有記憶錯」做決定時看到的畫面也和真的完全相同。兩種都只動到隊友的位置、方向和手上的東西。

**Ghost 沒有換隊友,也沒有改他的動作。** 真的隊友照常玩,換掉的是 agent 看到的隊友。E3T 和 SP 沒有記憶,所以要和它們比,就用「只有眼前錯」。

**注意:** 我事先預測只有 HSP 會明顯大於 0,不完全對。FCP、TrajeDi、COLE 的區間也剛好大於 0,只是都不到 5 分。所以說「很少」,不要說「沒有」。

## 2.5 一般的 GRU 學得會認隊友嗎(第 14 頁)

**助教的問題:** Bayesian 的對照組太特別,一般的 GRU 能不能做到?

{table(["我們練的 GRU(3 次)", "Own", "Same", "Other", "記憶清空", "Same − Other"], [["和練過的隊友", gr("own"), gr("same"), gr("other"), gr("wipe"), f"{pm(G.loc[('trained', 'memory')])} {iv(G.lo['trained', 'memory'], G.hi['trained', 'memory'])}"]])}

**怎麼講:** 「可以。三次訓練的 Same − Other 是 {'、'.join(runs(G.loc[('trained', 'memory')]))} 分,都大於 0。用同樣方法訓練、但沒有記憶的網路,比它少 7.5 分 [3.0, 12.2]。」

拆開的測試(2.4)也看得到:只有記憶裡的隊友換錯,少 {ci(G.loc[('trained', 'view_memory')])} 分。

**弱點要先想好:** 把它的記憶清空,只少 {ci(G.loc[('trained', 'all_memory')])} 分,看不出差別。所以它會用記憶,但不太靠記憶。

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

**注意:** Low／High 用早上的 Headroom 分組,沒有用練更久的版本重跑。「隊友會換的影響」是兩組一起平均,所以幾乎不受分組影響。最後一列的 Specialist 和 PPO Generalist 也是早上的訓練量。

**E3T 為什麼上升:** 隊友固定時,E3T 有 22–23% 的對局只拿 40 分以下(最多兩碗湯),等於整局卡住,MEP 是 5–17%。隊友會換之後,兩個都降到 4% 以下。換人讓 E3T 不會整局卡在同一個隊友身上。這是看到結果後才查的,只能當作可能的解釋。

## 2.8 黑箱測試:連玩兩局

**做法:** 完全不打開 agent。先玩一局,再玩第二局,比較第一局的隊友是同一個還是不同人。如果 agent 會認識隊友,同一個人應該比較高分。

{table(["", "MEP", "FCP", "TrajeDi", "HSP", "COLE", "五種平均", "我們練的 GRU"], [["同一人 − 不同人", *[ci(W.loc[(m, "known_unknown")]) for m in MEM + ["all 5", "gru"]]]])}

**怎麼講:** 「公開的五種方法都看不出差別。」

**注意:** 這個測試不夠靈敏。我們的 GRU 確定會用記憶,也只量到 {n(W['mean']['gru', 'known_unknown'])} 分,而且區間碰到 0。所以它只能當輔助,不能當主要證據。

## 2.9 30 個練到一半的隊友(第 18 頁)

{table(["", "數字"], [["Headroom(3 次)", f"{pm(HM.loc['headroom'])} {iv(HM.lo['headroom'], HM.hi['headroom'])},三次是 {'、'.join(runs(HM.loc['headroom']))}"]] + [[f"HSP − MEP,K = {k}", f"Low {n(sh(SM, k).low)},High {n(sh(SM, k).high)},相差 {n(sh(SM, k)['shift'])} {iv(sh(SM, k).lo, sh(SM, k).hi)};HSP 第 {rk(KM, k, 'low', 'hsp')['rank']} → 第 {rk(KM, k, 'high', 'hsp')['rank']}"] for k in (3, 4, 5)])}

**怎麼講:** 「換一批隊友,HSP 和 MEP 的差距在 High 都比較小,方向相同,但不顯著,HSP 也沒有變成第 1。」

**注意:** 這裡的 Headroom 也受訓練量影響(2.11),而且這批隊友沒有做更久的訓練,所以 {n(HM['mean']['headroom'])} 分不要單獨拿出來講。

## 2.10 從記憶猜隊友是誰

用每個 agent 的記憶猜現在是 20 個隊友裡的哪一個,再和「只看當下畫面」比。亂猜是 5%。

{table(["", "MEP", "FCP", "TrajeDi", "HSP", "COLE", "五種平均"], [["用記憶猜對", *[f"{n(P.memory[m])}%" for m in MEM + ["all 5"]]], ["只看當下猜對", *[f"{n(P.frame[m])}%" for m in MEM + ["all 5"]]], ["差距(百分點)", *[f"{n(P['diff'][m])} {iv(P.lo[m], P.hi[m])}" for m in MEM + ["all 5"]]]])}

**怎麼講:** 「公開的 agent 的記憶裡,幾乎沒有『隊友是誰』的資訊。記憶比當下畫面多出來的部分,HSP 最多,和它最會用記憶一致。」這補上了之前沒測的一塊:看起來不是記住了不用,而是大多沒有記下來。資訊其實是有的,我們的 Bayesian 對照組比對隊友的動作,98% 的對局在 25 步內就認出來。

**注意:** 這裡用的是線性分類器。它讀不出來,不代表記憶裡完全沒有。

{TX.sections(globals())}

# 3. 投影片上要換掉的數字

{table(["頁", "原本", "換成"], [
["7–8", "Ghost 只說換掉隊友的畫面", "說明舊的 Ghost 連記憶也錯,改用拆開的版本(2.4)"],
["9", "只有差值:45.1、30.0、4.8", "先放四根 bar 的原始分數和 std(ta_0,下圖),再放拆開的結果(ta_5)"],
["10", "舊記憶的檢查只有 HSP", "五種方法都有(2.6)"],
["11–12", "基準是 Merge 和 PPO 取較高的", "只用 PPO Generalist,並寫出兩邊各練多久"],
["13", "106、229、235、253;17.5 分;93%", TF.slide_13(globals())],
["14", "GRU 只練 1 次:243、228、206", f"練 3 次:{gr('own')}、{gr('same')}、{gr('other')}"],
["16", "S2 的 Headroom 是 −5.3", TF.slide_16(globals())],
["17", "HSP 第 4 → 第 1,只有名次", "附分數、std 和 BR-Prox(ta_2)。HSP 在 High 的分數還是第 1,但領先在誤差內,所以說「MEP、FCP、HSP 分不出高下」。要講 HSP 會用記憶,證據放 ta_5"],
["18", "HSP − MEP 的差距 +9.2 [1.8, 16.4],成立", f"{ci(dict(mean=sh(SM, 3)['shift'], lo=sh(SM, 3).lo, hi=sh(SM, 3).hi))},方向相同但不顯著"],
["20", "4.8 分、17.5 分", f"{n(V['mean']['all 5', 'memory'])} 分;{TF.slide_20(globals())}"]])}

![](fig/ta_0_raw_scores.png)

# 4. 助教問過的問題

**分數是什麼?** 兩個人一起拿的總分,一碗湯 20 分,一局 400 步。

**State 裡有什麼?Ghost 換掉哪些?** 有兩個人的位置、方向和手上的東西,還有鍋子和檯面。Ghost 只換隊友的位置、方向和手上的東西。

**Ego agent 怎麼來的?** ZSC-Eval 公開的 7 種方法,各 5 個 checkpoint。我們沒有重訓。

**E3T 的論文不是有預測隊友的模組嗎?** 有,原論文用隊友的歷史預測他的下一步。但我們測的是 ZSC-Eval 重做的版本,15 個 checkpoint 都只有看畫面和選動作兩部分,沒有 GRU,也沒有這個模組。所以要說「ZSC-Eval 釋出的 E3T 沒有記憶」,不要說「E3T 這個方法沒有記憶」。

**Headroom 和 BR-Prox 差在哪?** BR-Prox 評 agent:它拿到最佳搭檔分數的幾 %。Headroom 評隊友:認識他能多拿幾分。兩個可以一起用:先用 Headroom 把隊友分組,再看每個方法在兩組的 BR-Prox。

{TF.qa(globals())}

**Specialist 有記憶嗎?** 沒有,會議上講錯了。它和 PPO Generalist 是同一種網路、同一個起點(E3T)。差別是 Specialist 只和一個隊友練,PPO Generalist 和 10 個隊友練。兩邊和每個隊友玩的局數一樣多(1,920 局),所以 PPO Generalist 的總局數是單一 Specialist 的 10 倍。

**PPO Generalist 為什麼比所有 ego agent 都高分?** 它和這 10 個隊友練過,ego agent 沒有。換成大家都沒練過的隊友,早上的 PPO Generalist 是 161.3 ± 1.3 分,MEP 是 174.1 分。多練一倍之後是 {n(NR['own mean']['half-trained partners', 'rl0'])} 分,追上 MEP。

**HSP 在值得認識的隊友上比較好嗎?** 方向是,但證據不夠。它在 High 的分數是第 1,只領先 MEP {TF.lead_hsp(globals())} 分(K = 3、4、5),都在誤差內,看 BR-Prox 兩個幾乎一樣。而且 HSP 訓練時就和有隱藏偏好的隊友練過,官方隊友也是用類似的方法做出來的,所以就算它比較好,也不能說是因為會用記憶。

**那要怎麼說哪些方法會適應?** 用記憶測試(2.4),不用 Low／High 的分數。HSP 明顯會用對隊友的記憶,FCP、TrajeDi 用得很少,MEP、COLE 在這個測試看不出來,E3T 和 SP 沒有記憶。沒有記憶的 E3T,BR-Prox 從 Low 到 High 掉得比 HSP 還少(K = 3、4、5 都是),所以 Low／High 的分數不能拿來判斷誰會適應。

**為什麼拿掉 Merge?** 它是跟著 Specialist 學的(DAgger),不是一般的 RL 訓練。現在只把它當成 GRU 對照組的「沒有記憶」版本。

**Bayesian 是哪一篇?** 我們引用的是 PLASTIC(Barrett et al., 2017)。它知道每種隊友會怎麼做,才算得出機率,所以只用來確認我們的測試抓得到會適應的 agent,不是我們提出的方法。

**信賴區間怎麼算?** 重抽 2,000 次,每次重新抽 checkpoint(或訓練次數)和隊友,取中間 95%。S2 的 Oracle 和 2 × 2 那兩項重抽 1,000 次,抽的是訓練次數(或 checkpoint)和對局。

**S2 的隊友,兩邊都沒看過嗎?** 20 個裡有 10 個兩邊都練過,另外 10 個兩邊都沒練過。2.3 只用兩邊都練過的 10 個。2.12 把兩邊都和全部 20 個練過,再比一次。

**總共跑了多少?** 記憶移植 87,000 局(會議上寫的 1,700 是錯的)。晚上的重跑約 29 萬局、141 次訓練。白天補做的另外算在資料包裡。

**這些結論的範圍?** 三張圖、官方的隊友、我們練的 Specialist。Headroom 是用這些 Specialist 估的,不是理論上限。

# 5. 五分鐘簡報的建議順序

{TF.talk(globals())}

其他的圖和表當備用頁。

# 6. 附錄

## 6.1 K = 3 和 K = 4 的分數

{table(["方法", "K = 3,Low", "K = 3,High", "K = 4,Low", "K = 4,High"], [[NAME[m], *[f"{pm(rk(SL, k, w, m))}({rk(SL, k, w, m)['rank']})" for k in (3, 4) for w in ("low", "high")]] for m in ALL])}

用練最久的網路分組。重抽 2,000 次,{TF.often(globals())}。

## 6.2 拆開 Ghost 的原始分數

{table(["方法", "Own", "只有眼前錯", "只有記憶錯", "對照:記憶是同一位隊友的另一局", "兩個都錯"], [[NAME[m], *[f"{n(VR.loc[m, (c, 'mean')])} ± {n(VR.loc[m, (c, 'sd')])}" if not np.isnan(VR.loc[m, (c, "mean")]) else "無" for c in ("own", "now", "mother", "msame", "both")]] for m in MEM + ["gru", "e3t", "sp"]])}

## 6.3 每個隊友的 Headroom(練最久的版本,3 次平均 ± std)

{chr(10).join(f"- **{l}:** " + "、".join(f"{r['partner'].split('_')[0]} {n(r['spec 2x'] - r['gen 4x'], 0)} ± {n(r['spec 2x - gen 4x sd'], 0)}" for _, r in B1[B1.layout == l].assign(v=B1["spec 2x"] - B1["gen 4x"]).sort_values("v", ascending=False).iterrows()) for l in L3)}

## 6.4 和事先寫的規則對照

{table(["項目", "事先寫的", "結果"], [
["1. Headroom", "區間和三次訓練都大於 0,才說適應有用", "早上的版本成立。練更久的結果在最後四列"],
["2. Low／High", "三種 K 的 HSP 都第 1,才說第 1", TF.first_rule(globals())],
["2. Low／High", "三種 K 的區間都大於 0,才說 HSP 相對變強", "**不成立**"],
["3. S2 的 Oracle", "不換人時和第 1 項差不到 5 分", f"成立,差 {n(abs(O['mean'][F[0], 'oracle - generalist'] - H['mean']['headroom']))} 分"],
["3. S2 的 Oracle", "換得越快,認識隊友越不值錢", "成立"],
["4. 拆開 Ghost", "眼前的影響遠大於記憶", "成立"],
["4. 拆開 Ghost", "只有 HSP 的記憶明顯大於 0", "**一半**,FCP、TrajeDi、COLE 也略大於 0"],
["5. GRU 對照組", "三次的 Same − Other 都大於 0", "成立"],
["6. 舊記憶", "HSP 以外四種都不到 5 分", "成立"],
["7. 2 × 2", "沒有預測方向", "名次主要被「會換」改變"],
["8. 黑箱測試", "公開的五種接近 0", "成立"],
["8. 黑箱測試", "GRU 對照組大於 0", "**不成立**,區間碰到 0"],
["9. 練到一半的隊友", "適應有用:區間和三次都大於 0", "照規則成立,但同樣受訓練量影響"],
["9. 練到一半的隊友", "HSP 相對變強、第 1", "**不成立**"],
["10. 從記憶猜隊友", "記憶比當下畫面猜得準", f"成立,但只多 {n(P['diff']['all 5'])} 個百分點"], *TX.rules(globals())])}

## 6.5 檔案位置

- 圖:`docs/claude/fig/ta_0` 到 `ta_7`。
- 每局的原始數據、每個實驗的目的和設計:`data_package/README.md`,或直接打開 `Group15_data_package.zip`。
- 表格:`experiments/claude/results/tables/`,`ta_` 開頭是晚上重跑的,`tb_` 開頭是白天補做的。
- 程式:`experiments/claude/rerun.py`、`rerun2.py`、`budget.py`(模擬),`rerun_numbers.py`、`rerun2_numbers.py`(統計),`rerun_figures.py`(畫圖),`rerun_report.py`、`text_final.py`、`text_budget.py`(這份文件),`verify_ghost.py`(檢查 Ghost 的記憶)。
- 事先寫的規則:`docs/claude/PREREG.md` 最後三節。
- `REPORT.pdf`(36 頁)和 12/22 的簡報還是舊的數字。有衝突時,以這份文件為準。

## 6.6 參考了哪些論文

**直接用到的**

{table(["用在哪裡", "論文", "用了什麼"], [
["小遊戲以外的全部實驗", "[ZSC-Eval](https://proceedings.neurips.cc/paper_files/paper/2024/hash/54a7139c548c88e288aa0fcd2bcbeceb-Abstract-Datasets_and_Benchmarks_Track.html)(Wang et al., NeurIPS 2024)", "環境、官方隊友 R、7 種方法的公開權重、BR-Prox。S2 的隊友也是用 R 組成的"],
["受測的 agent", "FCP(Strouse et al., NeurIPS 2021)、MEP(Zhao et al., AAAI 2023)、TrajeDi(Lupu et al., ICML 2021)、HSP(Yu et al., ICLR 2023)、COLE(Li et al., ICML 2023)、[E3T](https://proceedings.neurips.cc/paper_files/paper/2023/hash/07a363fd2263091c2063998e0034999c-Abstract.html)(Yan et al., NeurIPS 2023)", "直接測 ZSC-Eval 釋出的權重,沒有重練"],
["S2「像不像真人」、真人的複製品", "Carroll et al.(NeurIPS 2019)", "Overcooked 環境、2019 年的真人對局、模仿真人的做法"],
["Bayesian 對照組(第 14 頁、2.16)", "[PLASTIC](https://doi.org/10.1016/j.artint.2016.10.005)(Barrett et al., Artificial Intelligence 2017)", "先認出隊友是哪一種,再換打法"],
["GRU 對照組、Merge(2.5、2.13)", "[DAgger](https://proceedings.mlr.press/v15/ross11a.html)(Ross et al., AISTATS 2011)", "讓網路跟著 Specialist 學"],
["記憶移植的想法(2.4 到 2.6)", "Vig et al.(NeurIPS 2020)、Geiger et al.(NeurIPS 2021)", "換掉網路內部的狀態,看輸出怎麼變。他們用在語言模型"]])}

**概念相近,但不是照著做的**

- [Who Needs to Know?](https://proceedings.mlr.press/v202/lauffer23a.html)(Lauffer et al., ICML 2023):用理論分析哪些隊友資訊會影響決策,和 Headroom 相近。
- [Partner Modelling Emerges in Recurrent Agents](https://proceedings.neurips.cc/paper_files/paper/2025/hash/0b8e8bfc40184226888e821620b216c9-Abstract-Conference.html)(Mon-Williams et al., NeurIPS 2025):從 GRU 的記憶讀出隊友的能力,和 2.10 相近。
- [OvercookedV2](https://arxiv.org/abs/2503.17821)(Gessler et al., ICLR 2025):檢討原版 Overcooked 這個 benchmark。
- [ICRL4AHT](https://proceedings.mlr.press/v306/jing26d.html)(Jing et al., ICML 2026):發現 in-context RL 方法不太會適應隊友。

**我們自己設計的:** S2 的隊友池、Same 對 Other 這組對照、每個隊友的 Headroom、「會不會換 × 值不值得認識」的四種組合、算得出答案的小遊戲。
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
