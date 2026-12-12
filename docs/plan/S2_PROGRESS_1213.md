# S2 進度報告（12/13）：partner 有多像 human？量現有 partner，並做出新的 bias-switching partner

> 給組員討論用。背景先看 `S2_NEXT_PLAN.md`（計畫）和 `S2_PARTNER_VALIDATION.md`（指標和門檻）。
> **這次完全沒有跑 6 個方法的 ranking 實驗**，照助教的意見，partner 還沒通過驗證前不跑。

---

## 0. 一頁摘要

**這次做了什麼**
1. **Phase B，量現有的 partner。** 把 R、RL agents、上週的 scripted bot（包括 S4 用的「第 200 步換角色」bot），用和 human 完全相同的指標量一遍，算每個指標離 human 多遠。
2. **驗證指標本身。** 用一個「確定會看隊友補位」的 agent，測試「會不會回應隊友」這個指標量不量得出來。
3. **Phase C，做出新的 partner。** 讓 R 的 bias agents 隨機互相切換（**bias-switching partner**）。只調一個參數（切換速率 hazard），而且只看換邊率 SR 來調。
4. **驗證。** 用沒參與校準的 ego、新的對局，量其他所有指標。

**四個主要結果**

| # | 結果 | 一句話 |
|---|---|---|
| 1 | **新的 bias-switching partner 比 R 像 human** | 在 6 個可比較的驗證指標 × 3 張圖中，通過 12/18 格，R 只有 6/18。S2 最核心的分工程度（SI）和連續做同一邊多久（dwell），新 partner 6/6 全過，R 0/6 |
| 2 | **「human 換邊不看隊友」這個結論要收回** | 確定會看隊友補位的 agent，這個指標只在 1/3 張圖量得出來；完全不看隊友的 bot，反而被量成「很會回應」。指標被隊友（ego）的反應污染了 |
| 3 | **閒置和互動比例，所有 agent 都不能直接和 human 比** | 所有 partner 都超出門檻 3.5–5 倍，因為 human 是即時遊戲，沒按鍵就記成 stay。改用「非 stay 步數」標準化後就能比較，但這是新定義，要助教同意 |
| 4 | **S4 的「固定時間換一次」bot 很不像 human** | dwell 超出門檻 2.7 倍、react 超出 3–4 倍。隨機時間換（hazard）比固定時間換像 human 得多，這對合併後的 S4 子元件設計有參考價值 |

**還沒解決的**
- 沒有任何 partner 通過所有指標。
- 新 partner 在 random1 的換邊率仍不夠高：R 在 random1 裡沒有偏送餐的成員，怎麼切換都達不到 human 的換邊率。
- 隊友每秒能做的事比 human 多，所以每局做的湯數仍比 human 多。

---

## 1. 這次怎麼量 partner

**配對方式**
- human 的資料是 human 配 human，partner 的行為也要「和某個隊友一起玩」才量得到。
- 所以每個 partner 配 12 個 RL ego（6 個方法 × seed 1、2），兩個位置各一局，每張圖 24 局。
- 這不是在比較方法，ego 只是「陪玩的隊友」，看的是 partner 自己的行為。

**指標：和 human 用同一支程式**
- harness 新增逐步記錄（`run_pair(..., log=True)`），記下每一步誰做了什麼事件（拿洋蔥、放鍋、拿盤子、盛湯、送餐），以及動作類型（stay、move、interact）。
- 再把 agent 的動作轉成 human 資料的格式，直接呼叫 `human_likeness.py` 的 `seg_metrics()`，保證兩邊的定義完全一致。

**「像不像」的判斷**（和上次一樣，事先定好）
- ratio = d(partner, human) / noise ceiling p95。
- ratio ≤ 1 表示「和 human 分不出來」：partner 和 human 的差距，不超過 human 自己分兩半時的差距。

**指標分組**
- **校準（calibration）：** SR（換邊率）。只用來調參數。
- **驗證（validation）：** SI（分工程度）、dwell（連續做同一邊多久）、react、sw_same、sw_diff（是否回應隊友）、idle、interact（閒置、互動比例）、soups（每局湯數）。不參與調參。

---

## 2. Phase B：現有的 partner 有多像 human？

三張圖平均的 ratio，≤ 1 表示在 human 雜訊內：

| partner | SR | SI | dwell | react | sw_same | sw_diff | idle | interact | soups |
|---|---|---|---|---|---|---|---|---|---|
| R（20 個 bias agents） | 1.96 | 2.02 | 2.23 | 0.63 | 1.66 | 1.17 | 3.55 | 2.53 | 1.19 |
| RL agents（6 方法 seed 5） | 1.66 | **0.72** | 1.20 | 0.80 | 1.22 | 0.70 | 4.29 | 5.08 | 3.61 |
| fluid_q0.45（上週的 S2 bot） | **0.78** | **0.72** | **0.98** | 1.44 | 2.06 | 1.17 | 5.05 | 3.08 | 1.97 |
| ComplementAgent（看隊友補位） | 1.75 | 1.15 | 0.62 | 0.88 | 1.63 | 0.75 | 5.09 | 4.89 | 2.79 |
| S4：第 200 步 洋蔥→送餐 | 2.27 | 0.86 | 2.82 | 3.24 | 2.80 | 2.27 | 5.07 | 3.12 | 2.13 |
| S4：第 200 步 送餐→洋蔥 | 2.32 | 1.15 | 2.65 | 4.43 | 3.02 | 2.17 | 5.07 | 2.93 | 1.78 |
| 只做洋蔥 / 只送餐的 bot | 3.2 | 4.3 | 9.2 / 2.9 | ~1 | 3.4 | 2.6 | 5.1 | 2.6–3.3 | 1.2–2.6 |

完整的逐圖數字在 `results/analysis/s2_likeness/phaseB_distance.csv`。

**怎麼解讀**
- **R 缺的正是 S2 要測的東西：** SR、SI、dwell 都超出門檻約 2 倍。R 裡的 agent 多半是「從頭到尾只做一邊」的專職者，human 會換。這是 (b)「R 缺少這個面向」的量化版本。
- **RL agents 換得太少：** SR 是 1.66，但分工程度在 human 範圍內。
- **上週的 fluid bot** 用 SR 校準過，SI 和 dwell 也剛好在範圍內。但它是 script，sw_same 不像 human。
- **閒置和互動比例，所有人都差 3.5–5 倍**，見第 4 節。
- **S4 的固定時間換邊 bot 最不像 human：** 一局只換一次，換之前、換之後都做很久同一邊，所以 dwell 很長；而 ego 會在第 200 步跟著補位，所以 react 很高。

---

## 3. 「human 換邊不看隊友」這個結論要收回

上次用 human 資料得到「human 換邊和隊友在做什麼無關」，但當時就說過，還沒用確定會回應的 agent 驗證這個指標。這次驗證了，**結果是指標不可靠**：

| partner | 實際會不會看隊友 | react（95% CI 不含 0 的圖數） | sw_same − sw_diff |
|---|---|---|---|
| ComplementAgent | **會**（依隊友拿的東西選工作） | 1/3 張圖顯著為正 | random1 不顯著；random3 **顯著為負**；unident_s 顯著為正 |
| 第 200 步換邊 bot | **不會** | 3/3 張圖顯著為正（0.08–0.44） | 都 ≈ 0 |
| fluid_q0.45 | **不會** | 2/3 張圖顯著為正 | random1 顯著為負 |

**為什麼會這樣**
- react 量的是「這一對玩家是否互補」，不是「誰在回應誰」。
- 如果 ego 會看 partner 補位，就算 partner 完全不看 ego，兩人看起來仍然互補，被量成「partner 很會回應」。
- sw_same − sw_diff 也會受隊友影響，只是比較輕微。
- 只看觀察資料，無法分辨是誰在回應誰；要分辨，需要能操控其中一方，而 human 資料做不到。

**保留下來的部分**
- 這兩個指標仍可當作「描述 human 行為的分布」，用來比較像不像，但**不能再解讀成「human 是 non-stationary 而不是 reactive」**。
- 有一個描述性的差異還在：
  - human 的 sw_same − sw_diff 在三張圖都略為負（−0.025、−0.036、−0.028）；
  - RL agents 是正的（+0.03、+0.02、+0.14）；
  - 在 unident_s，兩者的 CI 完全分開。

**對 S2 / S4 合併的影響**
- 「human 換邊不看隊友，所以用隨機切換」這條理由不成立了。
- 但選隨機切換（hazard），本來就有另一個理由：它是**最簡單、參數最少**的 non-stationary 模型，只有 1 個參數。
- 「會看隊友才換」的 reactive 版本，可以列為下一個子元件，再看哪個更像 human。

---

## 4. 閒置和互動比例：human 資料不能直接比

**問題**
- human 每步大約 0.15 秒，沒按鍵就記成 stay，所以 human 有 53–58% 的步數是 stay。agent 只有 0–23%。
- 所以 idle 和 interact 對所有 partner 都超出門檻 3.5–5 倍。這不是 partner 的問題，是時間尺度不同。

**候選的修正：用「非 stay 的步數」當分母**（對所有 partner 一視同仁，不是為了讓某個 partner 通過）

| 指標 | random1 human | R | RL agents |
|---|---|---|---|
| interact_active = interact / (1 − idle) | 0.129 | 0.134 | 0.194 |
| ev_per_active = 事件數 / 非 stay 步數 | 0.113 | 0.071 | 0.157 |

- 標準化之後，ratio 大多落在 0.8–2 之間，不再是 3.5–5 倍，可以比較了。
- **這是事後才改的定義，要先請助教同意**，所以目前不算進通過數。
- soups（每局湯數）也有同樣的問題：human 比較慢。目前保留在驗證指標裡，但要一起討論。

---

## 5. 從 bias reward 看行為？反推權重失敗

助教提到「從 bias reward 看出變化的快慢」，所以我試著從 ZSC-Eval 的訓練腳本，反推每個 bias agent 的 reward 權重。腳本是 `train_bias_agents.sh` 加上 `train_bias_agent.py`，用 seed 決定權重組合。

**結果**
- 反推出的權重和實際行為幾乎無關：「洋蔥權重 − 送餐權重」對洋蔥比例的 Spearman ρ = 0.14。
- 用 ZSC-Eval 官方自己的評估紀錄（每張圖 176 個 agent）再驗證一次，ρ 仍是 −0.06 到 0.06；stay 權重對 stay 次數也一樣。
- 試遍所有 offset 和候選清單，最好的 ρ 也只有約 0.2，和多重比較產生的雜訊差不多。

**結論**
- 公開的程式碼無法還原 policy pool 裡每個 agent 的實際權重。
- 所以我改用**實測行為**挑選和描述 partner：洋蔥比例、SI、SR，都在 `bias_weights_behavior.csv`。
- 實測時發現：random1 和 random3 的 R 裡，**沒有有能力的送餐專職者**。有的不是只做洋蔥，就是兩邊都做；偏送餐的那幾個幾乎不做事。

---

## 6. Human 換角色的時間間隔

這部分是為了替 hazard 模型找根據。spell 定義為「連續做同一邊」的一段，長度從這段第一個事件，算到下一段第一個事件。

| layout | spell 數 | 平均（步） | 中位數 | CV | 每步 hazard = 1/平均 | 洋蔥邊 / 送餐邊平均 |
|---|---|---|---|---|---|---|
| random1 | 467 | 71 | 52 | 0.96 | 0.014 | 94 / 46 |
| random3 | 369 | 90 | 65 | 0.83 | 0.011 | 120 / 58 |
| unident_s | 625 | 52 | 41 | 0.87 | 0.019 | 56 / 47 |

- **接近指數分布，但不完全是：** CV 接近 1（指數分布的 CV = 1），但 KS 檢定拒絕指數分布。可能是因為一段工作至少要花幾步才做得完。所以 hazard 模型是一個合理的近似，不是完美的模型。
- **洋蔥邊做得比送餐邊久**，在 random1 和 random3 大約是 2 倍。下一版 partner 可以考慮讓兩邊用不同的 hazard。

---

## 7. Phase C：bias-switching partner

**設計**（程式在 `harness.py` 的 `BiasSwitchPolicy`）
- 手上同時有多個 R 的 bias agent，**每一步以機率 h 換成另一個**。
- 每一段都是有能力的 RL policy；和 R 的唯一差別是「會換」。
- 兩個版本：
  - **bsw_all：** 20 個 R agent 互相切換。
  - **bsw_pair：** 只在「最偏洋蔥」和「最偏送餐」兩個 R agent 之間切換，而且兩者都要能真的做事。
- **成員只從 R 挑。** ZSC-Eval 在 `bias_agent_vars.py` 裡，刻意把這 10 個 seed 排除在 HSP 的訓練之外；如果從 R 以外補成員，可能用到 HSP 訓練時見過的 agent，對其他方法不公平。

**校準**（只看 SR；用 seed 1–2 的 ego；h 測 7 個值，每格 96 局）

| layout | human SR | bsw_all 的 SR，h = 0 → 0.08 | bsw_pair 的 SR，h = 0 → 0.08 | 選定的 h（all / pair） |
|---|---|---|---|---|
| random1 | 0.49 | 0.22 → 0.28 | 0.15 → 0.33（最高 0.37） | 0.04 / 0.02 |
| random3 | 0.44 | 0.24 → 0.43 | 不會上升 | 0.08 / **失敗** |
| unident_s | 0.38 | 0.06 → 0.29 | 0.00 → 0.30（最高 0.34） | 0.08 / 0.02 |

- **SR 有上限。** 在 random1 和 bsw_pair，h 超過約 0.02（平均每 50 步換一次）後，SR 就不再上升，因為換得比 50 步的窗格還快時，效果會互相抵消。random3 和 unident_s 的 bsw_all 會一直上升到 h = 0.08。
- random1 的 SR 上限低於 human，原因是 R 裡沒有偏送餐的成員。
- 選 h 時，先對 SR 做單調平滑（isotonic），再選最接近 human 的那個 h；直接取最小值，會選到雜訊。

**附帶觀察：partner 換得越快，團隊分數越低**（12 個 ego 平均）
- unident_s：bsw_pair 從 278 降到 216（−22%），bsw_all 從 279 降到 230（−18%）。
- random1：bsw_pair 從 172 降到 154（−10%）。
- random3 幾乎不變。

這證明 partner 的 non-stationarity 確實造成了合作困難（manipulation check），**但這不是方法排名**，也還沒拆開看是哪些方法受影響。

---

## 8. 驗證：新 partner 通不通過？

**條件**
- 用沒參與校準的 ego（seed 3–4）和新的對局，每個 partner 每張圖 96 局。
- 下表的 R、RL agents、fluid bot、ComplementAgent 是 Phase B 的數字，配的是 seed 1–2 的 ego，當作對照。

**各組通過的格數**（ratio ≤ 1 的指標 × layout 格數）

| partner | 6 個可比較的驗證指標（不含 idle、interact） | 核心：SI + dwell | 校準：SR |
|---|---|---|---|
| **bsw_all** | **12 / 18** | **6 / 6** | 2 / 3 |
| RL agents | 11 / 18 | 4 / 6 | 0 / 3 |
| ComplementAgent | 10 / 18 | 4 / 6 | 0 / 3 |
| bsw_pair | 9 / 18 | 4 / 6 | 2 / 3 |
| fluid_q0.45（上週的 S2） | 7 / 18 | 5 / 6 | 3 / 3 |
| **R** | **6 / 18** | **0 / 6** | 0 / 3 |
| fluid_q0.1 | 1 / 18 | 0 / 6 | 0 / 3 |

**bsw_all 逐圖的 ratio**

| layout | SR | SI | dwell | react | sw_same | sw_diff | soups |
|---|---|---|---|---|---|---|---|
| random1 | 1.34 ✗ | 0.84 | 0.54 | 0.60 | 0.70 | 0.86 | 1.17 ✗ |
| random3 | 0.52 | 0.71 | 0.84 | 0.54 | 1.00 | 1.08 ✗ | 0.44 |
| unident_s | 0.61 | 0.99 | 0.54 | 1.38 ✗ | 1.33 ✗ | 0.68 | 1.25 ✗ |

**結論**
- **bsw_all 是目前最像 human 的 partner。** 和 R 相比，它把 R 在分工上的缺陷（SI、dwell）全部補上，其他指標也沒有變差。這支持「S2 partner = R + 隨機切換」的設計。
- **但它還沒通過全部指標，所以還不能跑 ranking。** 剩下的問題：
  1. random1 的 SR 不夠高（R 沒有偏送餐的成員）；
  2. unident_s 的 react 和 sw_same 超出門檻；
  3. soups 太多（agent 比 human 快）；
  4. idle 和 interact 需要改定義（第 4 節）。
- **bsw_pair 在 random3 校準失敗：** SR 不會隨 h 上升，所以選到的 h = 0，等於不切換。每局只用其中一個成員，結果 SI 和 dwell 都超出門檻很多（3.2 倍、6.1 倍）。

---

## 9. 對 S2 + S4 合併的意義（要和組員討論）

合併後的 pool 由子元件組成，每個子元件只改一個面向。這次的數據提供了第一批子元件的比較：

| 子元件 | 代表 partner | 像 human 嗎 |
|---|---|---|
| 隨機時間換角色（S2，hazard） | bsw_all | 目前最好，12/18 |
| 固定時間換一次（S4 原本的設計） | role_switch_*（第 200 步） | 很差：dwell 2.7 倍、react 3–4 倍 |
| 看隊友才換（reactive） | ComplementAgent | 中等，10/18 |
| 從不換（專職） | R、只做洋蔥 / 只送餐的 bot | 差：SI、dwell 都不像 |

**建議和 S4 組員討論的事**
1. S4 的子元件要不要也改成**隨機時間**？例如 bias agent 以某個 hazard 換「偏好」，而不是固定在第 200 步換。
2. 「是否回應隊友」的指標被證實有問題（第 3 節），兩邊都不要用它來主張「human 是 non-stationary」。
3. 共用同一套指標程式：`human_likeness.py`、`partner_likeness.py`、`likeness_analyze.py`。S4 的新 partner 只要放進 `phase_b_partners()`，就能用同一張表比較。

---

## 10. 下一步（依優先順序）

1. **請助教確認：**
   - idle、interact 改用「非 stay 步數」標準化，可不可以（第 4 節）；
   - soups 要不要保留；
   - react、sw_same、sw_diff 只當描述性指標，可不可以（第 3 節）；
   - 「通過」的標準：全部通過？還是事先選定的核心指標全部通過、其他多數通過？
2. **補上 random1 的 SR：** 在不用 HSP 訓練過的 agent 的前提下，可以：
   - 洋蔥邊和送餐邊用不同的 hazard（human 的洋蔥邊做得比較久，第 6 節）；
   - 改成「換角色」而不是「換 agent」，例如在 bias agent 和 scripted 送餐 bot 之間切換，但這樣會重新引入 script。
3. **reactive 子元件：** 做一個「看隊友才換」的 bias-switching 版本，和 hazard 版本比較誰更像 human。
4. **以上都通過之後**，才跑 Phase D：6 個方法 × 通過驗證的 partner pool。

---

## 11. 限制
- human 資料少（每張圖 18 局，約 108 個 player-segment），門檻比較寬，「通過」的意義也比較弱。
- partner 是配 RL ego 量的，human 是配 human；配 BC（S5）的版本還沒做。
- 「通過」用的是點估計（ratio ≤ 1 的中位數），沒有考慮 ratio 本身的不確定性。
- 每個 partner 每張圖 24 局（Phase B）或 96 局（Phase C、V）。

---

## 12. 檔案與重跑

| 檔案 | 內容 |
|---|---|
| `experiments/harness.py` | 新增 `run_pair(..., log=True)` 的逐步記錄，以及 `BiasSwitchPolicy`。只新增，沒改舊的行為 |
| `experiments/partner_likeness.py` | 跑 Phase B、C、V 的實驗（平行、可續跑） |
| `experiments/likeness_analyze.py` | 所有分析：B1–B3、H、C、V |
| `results/likeness_{B,C,V}.csv` | 每局的原始紀錄（事件、動作、切換時間） |
| `results/analysis/s2_likeness/` | `phaseB_distance.csv`、`reactivity_check.csv`、`bias_weights_behavior.csv`、`human_spells_summary.csv`、`hazard_sweep.csv`、`validation.csv`、`bsw_hazard.json`，以及 log |

```bash
cd experiments   # conda activate zsceval
python partner_likeness.py run --stage B   # ~5 分鐘
python likeness_analyze.py B H             # 產生 bsw_pairs.json
python partner_likeness.py run --stage C   # ~10 分鐘
python likeness_analyze.py C               # 產生 bsw_hazard.json
python partner_likeness.py run --stage V   # ~2 分鐘
python likeness_analyze.py V
```
