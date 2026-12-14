# S2 研究總結（早上先讀這份）

> **不熟背景的話，先讀詳細版 `S2_DETAILED_GUIDE.md`**（約 2 小時，從遊戲規則、教授要求到每個實驗的做法和數字都有說明）。這份是精簡版。

> **閱讀順序（約 1–1.5 小時）：**
> 1. 本文 §1–§3（20 分鐘）：做了什麼、結論是什麼、哪些站得住。
> 2. 投影片 https://claude.ai/artifact/DpR7geqQ3fQyzpsZjJRRrp （16 頁，每頁都有講稿，30 分鐘）。
> 3. 本文 §4（15 分鐘）：助教可能問的問題，以及建議的回答。
> 4. 不看稿自己講一遍（15–20 分鐘）。
>
> 投影片目前只有你看得到。要給組員或助教看，請用右上角的 Share 分享。

---

## 1. 一句話結論
**Human 是「兩邊都做、會隨時換工作」的通才；ZSC-Eval 的 R pool 幾乎全是「固定做一邊」的專才。**
所以 S2 從「固定分工」改成 **role fluidity**。我們照 human 數據做出一個 fluid 隊友，發現它主要影響 unident_s 上的 MEP 和 HSP（各掉 9–11%）。要證明「這個 pool 測的就是這個能力」（iff），目前只做到一部分。

## 2. 做了哪些實驗（依序）

| # | 實驗 | 規模 | 狀態 |
|---|---|---|---|
| 1 | Human vs. agents 的**分工程度 SI** | Carroll 2019 human–human，3 張圖各 16–19 局；pilot 對局 | 完成 |
| 2 | **換邊率**（每 50 步主要工作有沒有換邊） | 新跑 14,040 局（harness 加上逐步紀錄） | 完成 |
| 3 | **Human-calibrated R**：依 human 的 SI 分布重新加權 R 的 20 個 partner | 用現有資料；含 blend 曲線和 leave-one-out | 完成 |
| 4 | **S2 v2 fluid 隊友**：每 50 步以機率 q 換工作（q = 0.45 對應 human） | RL 6 方法 × 5 seeds，3,600 局 | 完成 |
| 5 | **Switching cost**：對 q = 0.1 的分數 − 對 q = 0.45 的分數 | 同上 | 完成 |
| 6 | **Probe 2×2 iff 驗證**（會不會補位 × 操作好壞） | 6 probe × 5 隊友 × 3 圖 × 60 局 = 5,400 局 | 完成，**部分通過** |

## 3. 結果，以及哪些站得住

### 站得住的（可以有信心講）
1. **Human 比 R 更像通才。**
   - 平均 SI：human 0.42–0.49，R 0.62–0.89。
   - 完全只做一邊的比例：human 12–21%，R 47–82%。
2. **Human 換邊遠比 R 頻繁。**
   - 換邊率：human 38–49%，R 6–22%，三張圖的 CI 都不重疊。
   - R 在 unident_s 上有 85% 的 partner 整局都不換。
   - 連 RL 方法互相玩（9–30%）也比 human 換得少。
3. **Fluid 隊友（q = 0.45）的行為對得上 human**（manipulation check 通過）。
   - SI 0.45–0.53（human 0.42–0.49）；換邊率 0.45–0.50（human 0.38–0.49）。
4. **Switching cost 只在 unident_s 顯著。**
   - MEP +38 分（11%），HSP +28 分（9%）；E3T、COLE 約 0。
   - q = 0.1 和 q = 0.45 是同一套 script，所以這個差距只來自「隊友換邊」這一個因素。
   - random1、random3 上沒有方法顯著受影響，這也解釋了 pilot 的 S2 為什麼是 0 個翻轉：這兩張圖分工本來就不重要。

### 不穩或沒通過的（要誠實講）
5. **Human-calibrated R 撐不起來。**
   - 加權後的有效 partner 只剩 1–3 個；random3 只有 1.1 個。
   - random3 上 E3T 升到第 1，但拿掉權重最高的那 1 個 partner 就消失。
   - unident_s 加權後 SI 仍是 0.64，到不了 human 的 0.49。
   - → **能講的結論是「R 缺通才」，不能講「排名變了」。**
6. **Fluid 隊友下的排名有變，但只有 1 個顯著翻轉**（random1 的 E3T > FCP）。
   - Pilot 已經看到 E3T 在 random1 對所有 scripted bot 都贏 FCP，所以這可能是「scripted 隊友」本身的效果。
7. **Probe iff 驗證只通過一部分。**
   - 只有 unident_s 分得出「會補位」和「不看隊友」，差 19–36 分，四種情況都顯著。random1、random3 沒有差別。
   - 原本設計的比值指標（除以對平衡 bot 的分數）**沒有**消掉操作能力的影響。random3 上也很不穩，因為 scripted bot 互相配對常卡住。
   - → 下一版改用 switching cost 當指標，並重新設計 probe：「不看隊友」的版本要完全不反應，「會補位」的版本要看隊友最近 50 步在做什麼。

### 已知限制
- Human 是和 human 一起玩，R 是和 RL ego 一起玩，分工會受隊友影響。部分緩解：RL 互相玩時也換得比 human 少。
- Human 資料是 2019 年的線上受試者，多為新手，每張圖只有 16–19 局。
- Fluid 隊友的參數是 human 校準的，但動作仍是 script。
- SI 沒算把東西放到桌上傳遞的動作，在 random3 可能低估分工。
- R 裡有幾個 partner 幾乎不碰洋蔥和盤子（例如 random3 的 bias4），算不出 SI，所以排除在加權之外。

## 4. 助教可能問的問題

| 問題 | 建議回答 |
|---|---|
| Human 資料這麼少（16–19 局），換邊率的結論可靠嗎？ | 單位是 trial 的 bootstrap CI，三張圖和 R 都不重疊，差距是 2–6 倍。樣本少主要影響 human 本身的精確度，不影響「差很多」這個結論 |
| 為什麼 2019 年的 human 資料可以拿來比較？ | 同樣的舊版 layout 和遊戲規則（只差在每碗湯 5 分 vs. 20 分），SI 和換邊率都是比例，不受分數影響；事件偵測 96% 和得分吻合 |
| Human 是和 human 玩，R 是和 ego 玩，不公平吧？ | 對，這是最大的限制。部分緩解是 RL 互相玩也換得比 human 少。乾淨的做法是讓 R 和 BC-human 配對再量，需要 S5 的模型 |
| Fluid 隊友只是 script，怎麼說它像 human？ | 只說它在「分工程度」和「換邊頻率」這兩個統計量上像 human（manipulation check），不說它整體像 human。整體像 human 是 S5（BC）的工作 |
| Switching cost 為什麼算是「排除其他原因」？ | 兩個隊友是同一套 script，ego 也是同一個，唯一差別是換邊頻率，所以分數差只能來自換邊 |
| Probe 沒通過，S2 還成立嗎？ | (a)(b) 已經有 human 證據；(c) 只在 unident_s 成立。這版 probe 的對照組其實也會反應鍋子狀態，所以差異太小，下一版會改 |
| 為什麼只有 unident_s 有效果？ | unident_s 兩邊的工作區域分開，分工最重要；random1、random3 兩個人都能做所有事，誰做哪邊影響不大 |

## 5. 程式與檔案（都在 `experiments/`）

| 檔案 | 用途 |
|---|---|
| `human_roles.py` | Human 資料 → 事件 → SI、換邊率；agents 的 SI |
| `switch_rate.py` | Agents 的換邊率（讀 `results/trace_v1.csv`） |
| `calibrated_r.py`、`calibrated_r_blend.py` | Human-calibrated R、blend 曲線、leave-one-out |
| `probe_run.py`、`probe_analyze.py`、`probe_fig_raw.py` | Probe 2×2 實驗與分析、Step 4 的 RL 分數、manipulation check |
| `switch_cost.py` | Switching cost 與顯著翻轉 |
| `harness.py`（改動） | 新增 `trace=True` 的逐步紀錄、`FluidRoleAgent`、`ComplementAgent`（probe）、scripted ego 支援 |
| `run.py`（改動） | 新增 `--trace` 選項 |
| `pools.py`（改動） | 新增 `S2v2_fluid` pool |

- **結果：** `results/analysis/s2_roles/`（CSV、log、圖）
- **原始對局：** `results/trace_v1.csv`、`results/probe_v1.csv`、`results/s2v2_fluid.csv`
- **Human 資料：** `external/human_data/hh2019.csv`（由官方 pickle 以白名單方式轉出）
- **投影片原始檔備份：** `docs/slides/s2_deck/`

以上所有數字都來自實際跑出的結果，log 都存在 `results/analysis/s2_roles/*_log.txt`。
