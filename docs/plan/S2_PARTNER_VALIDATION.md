# S2/S4 Non-stationary Partner：Human-likeness 驗證標準（草案，給助教確認）

> 目的：在跑任何 ranking 實驗之前，先寫下「partner 怎樣才算像 human」，並用 human 資料量出標準。
> 計畫全文：`docs/plan/S2_NEXT_PLAN.md`。程式：`experiments/human_likeness.py`。
> 結果：`experiments/results/analysis/s2_likeness/`（CSV 和 `human_likeness_log.txt`）。
> 這份是**草案**。指標分組和門檻請先和助教、S4 組員確認，確認後才開始建 partner。

> **12/13 更新：** 3.1 節「human 的換邊不是在回應隊友」的結論**已收回**。用確定會回應隊友的 ComplementAgent 驗證後發現，react 和 sw_same − sw_diff 會被隊友（ego）的反應污染，量不出「是誰在回應誰」。詳見 `docs/history/plans/S2_PROGRESS_1213.md` 第 3 節，最新版見 `S2_REPORT_1213.md`。Phase B、C 和驗證的結果也在那份報告裡。

---

## 1. 原則
1. **事先寫下標準，不看 ranking 結果調整。** 所有 ego 實驗等 partner 通過驗證才做。
2. **校準指標和驗證指標分開。**
   - 校準指標：只用來設定 partner 的參數。
   - 驗證指標：不參與調參，只用來證明像 human。
   - 這樣可以避免「用換邊率調參，又用換邊率證明像 human」的循環論證。
3. **用 human 自己的雜訊當門檻（noise ceiling）。**
   - 把 human 的局隨機分成兩半，算兩半之間的距離。重抽 500 次，取第 95 百分位當門檻。
   - Partner 和 human 的距離（抽成同樣大小）不超過門檻，就算在這個指標上「和 human 分不出來」。
   - 距離用 Wasserstein distance，算的是「每個玩家每 400 步」的指標分布。
   - 報告時用 **ratio = 距離 / 門檻**：ratio ≤ 1 就算通過。
4. **一個子元件只改一個面向。** 合併後的 non-stationary pool 由多個子元件組成，最後的分析以子元件為單位。

## 2. 指標套件

| 層 | 指標 | 定義 | 角色 |
|---|---|---|---|
| 分工 | SR 換邊率 | 相鄰 50 步窗格主要工作那邊改變的比例 | **校準** |
| 分工 | SI 分工程度 | \|2s − 1\|，s = 洋蔥邊事件比例 | 驗證 |
| 分工 | dwell | 連續做同一邊的事件數，取平均 | 驗證 |
| 反應 | react | P(我做的和隊友最近在做的不同邊) − 同一數字但把隊友時間錯開半段（null） | 驗證 |
| 反應 | sw_same / sw_diff | 換邊機率，分「隊友最近在做我原本那邊」和「隊友在做另一邊」兩種情況 | 驗證 |
| 低階 | idle | 動作是 stay 的比例 | 驗證（見 §4 注意） |
| 低階 | interact | 動作是 interact 的比例 | 驗證（見 §4 注意） |
| 低階 | soups | 這 400 步整隊送出幾碗湯 | 驗證 |

## 3. Human 資料的結果（3 張圖，每張 18–19 局）

### 3.1 ~~Human 的換邊不是在回應隊友~~（12/13 已收回：指標未通過驗證，見 docs/history/plans/S2_PROGRESS_1213.md §3）

| 地圖 | sw_same − sw_diff（95% CI） | react（95% CI） |
|---|---|---|
| random1 | −0.025（−0.069 – 0.014） | +0.018（−0.015 – 0.048） |
| random3 | −0.036（−0.084 – 0.020） | −0.019（−0.077 – 0.037） |
| unident_s | −0.028（−0.058 – 0.006） | −0.023（−0.059 – 0.012） |

- 如果 human 會「看隊友在做什麼就去補另一邊」，sw_same 應該明顯大於 sw_diff，react 應該明顯大於 0。
- 實際上兩者都接近 0，三張圖的 CI 都含 0。
- **意思：** human 換工作的時機和隊友在做什麼無關，比較像「自己內在的節奏」。也就是說，從隊友的角度看，human 是 **non-stationary** 的。
  - 這支持把 S2 歸到 non-stationary，也支持和 S4 合併。
  - 這也表示 partner 的切換規則應該用 **hazard（隨機時機）**，不用 reactive 規則。
- **重要的保留：** 這個指標還沒驗證過鑑別力。需要拿一個「已知會補位」的 agent（例如上週寫的 `ComplementAgent`）量一次，確認它的 react 明顯大於 0。如果連它也量不出來，代表指標太弱，不能下「human 不回應隊友」的結論。這需要 harness 記錄逐事件時間，是下一步的第一件事。

### 3.2 Human profile（每個玩家每 400 步的平均）

| 指標 | random1 | random3 | unident_s |
|---|---|---|---|
| SR（校準） | 0.49 | 0.44 | 0.38 |
| SI | 0.42 | 0.43 | 0.49 |
| dwell（事件數） | 6.3 | 5.6 | 13.1 |
| idle | 0.53 | 0.55 | 0.58 |
| interact | 0.06 | 0.05 | 0.11 |
| soups / 400 步 | 4.6 | 3.5 | 8.0 |

完整的 CI 在 `human_profile.csv`，門檻在 `noise_ceiling.csv`。

### 3.3 指標有沒有鑑別力（Verification 1）

用已經有的 agent 資料（SI、SR）檢查：R 和 human 的距離有沒有超過門檻。

| 地圖 | R 的 SI ratio | R 的 SR ratio | RL self-play 的 SI ratio | RL self-play 的 SR ratio |
|---|---|---|---|---|
| random1 | 1.55 | 1.81 | 0.58 | 1.27 |
| random3 | 2.42 | 2.31 | 0.58 | 1.53 |
| unident_s | 2.21 | 1.87 | 0.85 | 1.68 |

- R 在兩個指標上都超過門檻（ratio > 1），所以**指標分得出 R 和 human**，有鑑別力。
- RL self-play 的 SI 在門檻內（和 human 分不出來），但 SR 超過門檻：它分工程度像 human，但換得太少。
- 這也把上週「R 缺 human 的換邊行為」量化了：R 的換邊率距離 human 是 human 自身雜訊的 1.8–2.3 倍。

## 4. 已知問題，要和助教討論
1. **低階指標的時間尺度不同。** Human 資料是即時遊戲，約每 0.15 秒一步，沒按鍵就記成 stay，所以 idle 約 55%。RL agent 每步都會選動作。idle、interact 直接比較可能不公平。
   - 選項 A：低階指標只當參考，不列入通過條件。
   - 選項 B：把 human 的連續 stay 壓縮後再比較。
2. **Human 和 agent 的隊友不同。** Human 配 human，agent 配 RL ego。要等 S5 的 BC 出來，才能讓 partner 配 BC 再量。
3. **Human 資料少，而且多為新手。** 門檻比較寬（例如 unident_s 的 dwell 門檻是 13 個事件），某些指標可能幾乎什麼都能通過。
4. **反應指標的鑑別力還沒驗證**（§3.1）。

## 5. 通過條件（草案）
一個 partner 子元件要通過，需要：
- 校準指標 SR 的 ratio ≤ 1（這是調出來的，必然要滿足）；
- 驗證指標 SI、dwell、react、sw_same、sw_diff、soups 的 ratio 都 ≤ 1；
- 低階指標（idle、interact）依 §4 第 1 點的決定處理；
- 三張圖分開判斷，報告哪幾張圖通過。

## 6. 下一步
1. 和 S4 組員對齊：合併 pool 的子元件清單、共用這套指標和 harness。
2. 把這份草案給助教確認指標分組和門檻。
3. Harness 加逐事件紀錄，先驗證反應指標的鑑別力（用 `ComplementAgent`）。
4. 實作 bias-switching partner（hazard 切換，用 SR 校準），量全部驗證指標。
5. 通過後才進入 ranking 實驗。
