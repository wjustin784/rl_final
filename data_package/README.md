# Group 15 資料包：原始數據、實驗目的和設計

給 Group 15 組員和助教。12/22 簡報用到的實驗，和助教會議後重跑的實驗，全部在這裡。結論和怎麼講，看 [TA_RERUN.pdf](../docs/claude/TA_RERUN.pdf)。

| 部分 | 內容 | 狀態 |
|---|---|---|
| A | S2（組員的實驗，12/22 簡報第 2–5 頁） | 完成 |
| B | 12/22 簡報用到的實驗 | 完成 |
| C | 助教會議後的重跑（12/22 晚上到 12/23 早上） | 完成 |
| D | 12/23 白天補做的六個問題 | 完成 |

**數字不同時，以後面的為準：D 優先，再來是 C，最後是 B。** 哪些舊數字不要再用，寫在第 5 節。

# 1. 怎麼用

- `data/` 裡一個實驗一個檔案，檔名開頭是實驗編號。除了另外註明的，**一列就是一局**。Excel 可以直接打開。
- 這些 CSV 是從模擬的原始檔（`experiments/claude/results/`）直接轉換的，沒有刪掉任何一局。
- 算平均時，先算每張圖的平均，再平均三張圖。例如 HSP 對隊友的記憶值幾分：

```python
import pandas as pd
d = pd.read_csv("data/B1_memory_transplant.csv")
m = d.groupby(["agent", "cond", "map"]).score.mean().groupby(["agent", "cond"]).mean().unstack()
print((m.same - m.other).round(1))        # HSP 13.7
```

**每個檔案都會用到的欄位：**

| 欄位 | 意思 |
|---|---|
| `score` | 這一局兩個人一起拿的總分，一碗湯 20 分 |
| `score_q1` 到 `score_q4` | 每 100 步的分數 |
| `agent` | 受測的方法，或我們自己練的網路 |
| `checkpoint` | 公開的 agent 的第幾個 checkpoint（1–5） |
| `run` | 我們自己練的網路的第幾次訓練（1–3） |
| `run_or_checkpoint` | 一個檔案裡兩種都有時用這一欄 |
| `partner` | 隊友。`bias3_final` 是第 3 種偏好、練完的版本；`bias3_mid` 是練到一半的版本 |
| `seat` | agent 坐哪個位置，0 或 1 |
| `cond` | 測試的條件，意思寫在每個實驗裡 |
| `batch` | `deck_1222` 是 12/22 簡報用的，`rerun_1223` 是會議後重跑的 |
| `part`、`rep`、`game` | 只用來區分不同的對局 |

# 2. 共同的設定

| 項目 | 設定 |
|---|---|
| 遊戲 | Overcooked，兩人合作，一局 400 步 |
| 地圖 | random1、random3、unident_s |
| 受測的 agent | ZSC-Eval 公開的 7 種方法，各 5 個 checkpoint，沒有重新訓練。SP、E3T 沒有記憶；FCP、MEP、TrajeDi、HSP、COLE 有記憶 |
| 官方隊友 R | 每張圖 10 種偏好，各有練完和練到一半兩個版本，共 20 個 |
| Headroom | 知道隊友是誰，比不知道多拿幾分 |
| BR-Prox | agent 拿到最佳搭檔分數的幾 %。這裡的最佳搭檔是我們練的 Specialist，不是官方的 |
| 模擬器 | 自己寫的批次模擬器。和官方環境逐步比對 6,000 步，全部一致（`experiments/claude/verify_sim.py`） |
| ± | std：公開的 agent 是 5 個 checkpoint，我們練的網路是 3 次訓練 |
| [ ] | 95% 區間：checkpoint（或訓練次數）和隊友一起重抽 |
| 事先寫的規則 | C 和 D：[PREREG.md](../docs/claude/PREREG.md)，全部在開跑之前寫好。B：[REPORT.md](../docs/claude/REPORT.md) 的附錄 C，每次更改都有時間 |

# 3. 總表

| 編號 | 實驗 | 12/22 簡報 | 資料列數 |
|---|---|---|---|
| A1 | S2 排名 | 第 2–5、17 頁 | 16,800 |
| A2 | S2 的隊友像不像真人 | 第 2–4 頁 | 2,328 |
| B1 | 記憶移植 | 第 6–10、17 頁 | 87,000 |
| B2 | 舊記憶的檢查（HSP） | 第 10、23 頁 | 9,000 |
| B3 | 挑訓練的起點 | 第 12 頁 | 37,800 |
| B4 | 知道隊友是誰，值幾分（第 1 次訓練） | 第 11–13、17、25 頁 | 33,600 |
| B5 | Specialist 練兩倍久 | 第 25 頁 | 6,400 |
| B6 | 對照組：確定會適應的 agent | 第 14、23 頁 | 13,200 |
| B7 | 算得出答案的小遊戲 | 第 15 頁 | 160 |
| B8 | S2 Reactive 的 Headroom（舊版，有錯） | 第 16、17 頁 | 12,720 |
| B9 | 換 30 個隊友再做一次（第 1 次訓練） | 第 18 頁 | 26,400 |
| B10 | 真人的複製品 | 第 19 頁 | 5,760 |
| B11 | 中途換一次隊友（HSP） | 第 19 頁 | 12,000 |
| C1 | Specialist 和 PPO Generalist 各練 3 次 | 第 11–13、17 頁 | 990 |
| C2 | S2 的 Oracle，從不換隊友開始 | 第 16 頁 | 8,640 |
| C3 | GRU 對照組練 3 次 | 第 14 頁 | 12,000 |
| C4 | 把 Ghost 拆開 | 第 7–9 頁 | 76,800 |
| C5 | 舊記憶的檢查，補其他四種方法 | 第 10 頁 | 36,000 |
| C6 | 中途換一次隊友，補其他四種方法 | 第 19 頁 | 48,000 |
| C7 | 隊友會不會換 × 值不值得認識 | 第 16、17 頁 | 19,680 |
| C8 | 黑箱測試：連玩兩局 | 新的 | 40,320 |
| C9 | 30 個練到一半的隊友，練 3 次 | 第 18 頁 | 990 |
| C10 | 從記憶猜隊友是誰 | 新的 | 12,420 |
| D1 | 改良的黑箱測試 | 新的 | 89,280 |
| D2 | 把「會玩」和「會合作」分開 | 新的 | 16,800 |
| D3 | 記憶移植適不適用其他有記憶的方法 | 新的 | 54,000 |
| D5 | HSP 為什麼在 S2 掉最多 | 新的 | 33,000 |
| D6 | S2 用全部 20 個隊友，練 3 次 | 新的 | 21,600 |
| D7 | 訓練量夠不夠 | 新的 | 39,240 + 10,800 |

- D1 到 D6 的編號照 12/23 上午列的六項。第 4 項是官方的 BR-Prox，時間不夠，沒有做。D7 是下午檢查結果時才加的。
- 有些檔案放了兩個實驗的資料，例如 `B2_C5` 開頭的。上面的列數只算那個實驗用到的列。

# 4. 每個實驗

## A. S2（組員的實驗，12/22 簡報第 2–5 頁）

### A1 S2 排名

- **目的：** 看隊友會在一局中換角色時，七種方法的名次會不會變。原本的想法是：會適應的 agent，才能在會換的隊友上拿高分。
- **設計：** 四種隊友 × 7 種方法 × 5 個 checkpoint × 2 個座位 × 20 局 × 3 張圖。四種隊友是：官方隊友 R、S2 Stochastic、S2 Reactive，和用真人資料做的代理 S5。S2 的隊友一局裡會在 20 個 R 成員之間換人：Stochastic 每一步有 2–8% 的機率隨機換；Reactive 還會看 agent 手上拿什麼，換去做另一邊的工作。
- **怎麼判斷：** 分數高的 agent，要真的是會適應的 agent。
- **結果：** **不成立。** 沒有記憶的 E3T 在 S2 Reactive 拿 169.1 分，和 MEP（168.4）、FCP（166.5）並列第一。HSP 從 173.1 掉到 140.2，掉最多。
- **資料：** [A1_s2_ranking.csv](data/A1_s2_ranking.csv)，16,800 列。每局分數。
- **欄位：** `pool` 是哪一種隊友；`member` 是 R 的哪一個隊友；`ego_seed` 是第幾個 checkpoint；`ego_pos` 是座位；`reward` 是分數。
- **程式：** `experiments/harness.py`、`experiments/s5_bc.py`

### A2 S2 的隊友像不像真人

- **目的：** 確認三件事：真人會在一局中換角色、官方隊友不太會、S2 的隊友像真人。
- **設計：** 官方隊友每張圖 480 局，兩種 S2 每張圖各 96 局，和 6 種方法的第 3、4 個 checkpoint 一起玩。真人是 2019 年的對局紀錄，切成 400 步一段。三個指標：換邊率（相鄰兩個 50 步，主要工作換邊的比例）、分工程度、持續度。
- **怎麼判斷：** 把真人隨機分成兩半，算兩半的距離，重複 500 次，取第 95 百分位當門檻。隊友和真人的距離不超過門檻，就算像。3 個指標 × 3 張圖，共 9 格。
- **結果：** 真人有 37–48% 的機會換主要工作。官方隊友過 3/9，兩種 S2 各過 8/9。
- **資料：** [A2_s2_validation.csv](data/A2_s2_validation.csv)，2,016 列。每局的分數和換人紀錄。
- **資料：** [A2_human_segments.csv](data/A2_human_segments.csv)，312 列。真人每一段的指標，不是一局一列。
- **資料：** [A2_s2_validation_with_events.csv.gz](data/A2_s2_validation_with_events.csv.gz)，2,016 列。同樣的對局，加上每一步的動作和事件。
- **欄位：** `group` 是哪一種隊友；`hazard` 是每一步換人的機率；`switches` 是第幾步換成誰；`SR` 是換邊率、`SI` 是分工程度、`dwell` 是持續度。
- **程式：** `experiments/human_likeness.py`、`experiments/harness.py`

## B. 12/22 簡報用到的實驗

### B1 記憶移植

- **目的：** 看公開的 agent 有沒有用到對隊友的記憶。
- **設計：** agent 照常和隊友 A 玩，但每一步都把它的記憶換掉。3 張圖 × 5 個 checkpoint × 20 個隊友 × 2 個座位 × 5 局。有記憶的 5 種方法跑 5 種條件，沒有記憶的 SP、E3T 只跑 own 和 ghost。給記憶的那一局，用同一個 agent、同一個座位、同一個時間點。
- **怎麼判斷：** 看 same − other。兩個都是別局的記憶，刻意的差別只有隊友是不是同一個，所以這個差就是對隊友的記憶值幾分。
- **結果：** 五種方法平均 4.8 分 [3.3, 6.4]，HSP 最多，13.7 分 [9.0, 18.7]。把眼前看到的隊友換掉，少 45.1 分 [37.7, 53.2]。
- **資料：** [B1_memory_transplant.csv](data/B1_memory_transplant.csv)，87,000 列。每局分數。
- **欄位：** `cond`：own 用自己的記憶；same 換成和 A 玩的另一局；other 換成和別人玩的一局；wipe 每一步清空；ghost 不換記憶，但看到的隊友是別局的。
- **程式：** `experiments/claude/transplant.py`

### B2 舊記憶的檢查（HSP）

- **目的：** 排除另一種解釋：same 比較好，只是因為和同一個隊友的兩局剛好同步。
- **設計：** 和 B1 相同，但 same 和 other 都改用 20–80 步以前的記憶，和眼前的局面對不上。12/22 只做 HSP，其他四種在 C5。
- **怎麼判斷：** 如果只是同步，same 和 other 的差距應該會消失。
- **結果：** HSP 還是差 9.5 分 [5.4, 14.0]，原本是 13.7 分。所以主要不是同步。
- **資料：** [B2_C5_late_memory.csv](data/B2_C5_late_memory.csv)，45,000 列。每局分數，`batch` 是 deck_1222 的列。
- **欄位：** `cond`：own、same_late、other_late。
- **程式：** `experiments/claude/transplant.py --out results/late`

### B3 挑訓練的起點

- **目的：** 替 Specialist 和 PPO Generalist 挑起點：在官方隊友上表現最好的那種沒有記憶的公開 agent。
- **設計：** 105 個公開的 agent × 20 個隊友 × 2 個座位 × 3 局。35 個是七種受測方法，另外 70 個是其他公開的 SP 和有偏好的 agent，只當參考。
- **怎麼判斷：** 每張圖看沒有記憶的 SP 和 E3T 的平均分數。
- **結果：** 都選 E3T：random1 用第 5 個 checkpoint、random3 用第 1 個、unident_s 用第 2 個。unident_s 的第 4 個其實高 0.3 分，在誤差內。
- **資料：** [B3_start_agent_screen.csv](data/B3_start_agent_screen.csv)，37,800 列。每局分數。
- **欄位：** `candidate`：例如 `e3t5` 是 E3T 的第 5 個 checkpoint；`spx` 和 `b` 開頭的是當參考的 agent。
- **程式：** `experiments/claude/payoff.py`

### B4 知道隊友是誰，值幾分（第 1 次訓練）

- **目的：** 量 Headroom：知道隊友是誰，比不知道多拿幾分。
- **設計：** **Specialist：** 10 個練完的隊友各練一個，每個用 PPO 練 38 萬步。**PPO Generalist：** 一個網路和 10 個隊友一起練，192 萬步。**Merge：** 一個網路學 10 個 Specialist 的打法（DAgger），練 3 次。三種都沒有記憶，起點都是 B3 挑的 E3T。練完用新的對局計分：Specialist 和 PPO Generalist 每一格 40 局，Merge 每次訓練對每個隊友 80 局。
- **怎麼判斷：** Headroom = 拿對的 Specialist − 不知道隊友是誰的網路。12/22 的版本取 Merge 和 PPO Generalist 裡較高的那個來比。
- **結果：** 拿對 253 分、拿錯 106 分、PPO Generalist 229 分、Merge 234 分。Headroom 是 17.5 分 [10.9, 24.8]。Specialist 和 PPO Generalist 只練 1 次，C1 補到 3 次。
- **資料：** [B4_specialist_matrix_run1.csv](data/B4_specialist_matrix_run1.csv)，14,400 列。Specialist 和 PPO Generalist 的每局分數。
- **資料：** [B6_C3_gru_and_merge.csv](data/B6_C3_gru_and_merge.csv)，37,200 列。Merge 和 PPO Generalist 的每局分數，看 `agent` 欄。
- **欄位：** `policy` 是哪一個網路；`kind` 是拿對、拿錯、PPO Generalist 或起點的 E3T。
- **程式：** `experiments/claude/specialist.py`、`experiments/claude/specmatrix.py`、`experiments/claude/distill.py`

### B5 Specialist 練兩倍久

- **目的：** 確認 B4 的結論不是因為 Specialist 沒練夠。
- **設計：** random1 的 10 個 Specialist 各再練 20 次迭代，用同樣的做法重新做一個 Merge，每一格 160 局。
- **怎麼判斷：** Merge 拿到 Specialist 分數的比例，變動在 3 個百分點以內，就維持結論。
- **結果：** 比例從 91.8% 變成 90.9%，結論維持。
- **資料：** [B5_twice_as_long.csv](data/B5_twice_as_long.csv)，6,400 列。每局分數。
- **欄位：** `network` 是 specialist 或 Merge；`training` 是 normal（原本）或 twice（兩倍久）。
- **程式：** `experiments/claude/longer.py`

### B6 對照組：確定會適應的 agent

- **目的：** 確認記憶移植真的抓得到會適應的 agent。
- **設計：** **Bayesian：** 看隊友的動作，算他是 10 個隊友裡的哪一個，超過 80% 的把握就用那個 Specialist。它的記憶只有這個判斷。**GRU：** 結構和公開的 agent 一樣，學 10 個 Specialist 的打法，沒有人告訴它隊友是誰。兩個都做和 B1 一樣的移植。
- **怎麼判斷：** 會適應的 agent，same 要明顯高於 other。
- **結果：** Bayesian：own 250 分、same 250 分、other 109 分，而且 98% 的對局在第 25 步已經認出隊友。GRU 的 same − other 是 21.6 分 [16.1, 27.4]，當時只練 1 次，C3 補到 3 次。
- **資料：** [B6_bayesian.csv](data/B6_bayesian.csv)，7,200 列。Bayesian 的每局分數。
- **資料：** [B6_bayesian_belief_by_step.csv](data/B6_bayesian_belief_by_step.csv)，7,200 列。每一步有多少對局認對隊友，不是一局一列。
- **資料：** [B6_C3_gru_and_merge.csv](data/B6_C3_gru_and_merge.csv)，37,200 列。GRU 的每局分數，`batch` 是 deck_1222 的列。
- **欄位：** Bayesian 的 `cond` 多兩種：generalist 是永遠用 PPO Generalist；oracle 是直接告訴它隊友是誰。`share_right_partner` 是認對的比例，`share_confident` 是把握超過 80% 的比例。
- **程式：** `experiments/claude/adaptive.py`、`experiments/claude/distill.py`

### B7 算得出答案的小遊戲

- **目的：** 在知道正確答案的遊戲上，檢查我們的兩個量法準不準。
- **設計：** 4 種隊友各待在一站，agent 要走到下一站才得 1 分，一局 20 步。唯一改變的是每一步看得到隊友的機率 p：1、0.75、0.5、0.25。有記憶和沒有記憶的 GRU 各練 5 次（A2C）。
- **怎麼判斷：** 正確答案：沒有記憶最多拿 p + (1 − p) / 4，認識隊友值 0.75 × (1 − p)。
- **結果：** 分數符合正確答案。p = 0.25 時，有記憶的拿 0.89、沒有記憶的拿 0.44。p = 1 時兩個都拿 1.00，但換掉記憶後，有記憶的掉到 0.05，沒有記憶的不變。所以分數一樣，也可能是不同的打法。
- **資料：** [B7_minimal_game.csv](data/B7_minimal_game.csv)，160 列。一列是一個網路在一種 p 上的平均，沒有存每局分數。
- **欄位：** `trained` 和 `tested` 是訓練和測試時的 p；`memory` 是有沒有記憶；`value` 是算出來的正確答案；`own`、`same`、`other` 和 B1 相同。
- **程式：** `experiments/claude/minimal.py`

### B8 S2 Reactive 的 Headroom（舊版，有錯）

- **目的：** 量在 S2 Reactive 的隊友上，知道隊友是誰值幾分。
- **設計：** Oracle 每一步都知道現在是哪個隊友，換用他的 Specialist，和 PPO Generalist、Merge 比。每張圖每種打法 160 局。七種公開方法也各跑一次。
- **怎麼判斷：** Headroom = Oracle − PPO Generalist 和 Merge 裡較高的那個。
- **結果：** −5.3 分 [−9.8, −0.5]。**這個數字不要再用：** 20 個隊友裡有 10 個是練到一半的版本，當時給的是同一種偏好、練完版本的 Specialist，等於拿錯。修正後的結果在 C2。
- **資料：** [B8_s2_headroom_old.csv](data/B8_s2_headroom_old.csv)，12,720 列。每局分數。
- **欄位：** `group`：built 是我們做的打法，released 是公開方法。`policy`：oracle、generalist、merged、adaptive（Bayesian），或 `hsp1` 這種公開 agent；名字後面有 `~` 的，是每一步都清空記憶。
- **程式：** `experiments/claude/switching.py`

### B9 換 30 個隊友再做一次（第 1 次訓練）

- **目的：** 用另外 30 個練到一半的隊友，檢查「HSP 在值得認識的隊友上變強」能不能重現。
- **設計：** 每個隊友各練一個 Specialist，Merge 從 B4 的版本接著練 6 輪，每一格 80 局。用 B1 的分數比較七種方法。
- **怎麼判斷：** 事先寫下兩個預測：Headroom 越高，HSP 領先越多；HSP − MEP 的差距會往 HSP 移動。
- **結果：** Headroom 是 12.8 分 [10.2, 15.5]。第一個預測不成立（r = 0.21 [−0.09, 0.47]），第二個成立（+9.2 分 [1.8, 16.4]）。C9 練 3 次、連隊友一起重抽之後，第二個也不顯著。
- **資料：** [B9_half_trained_partners_run1.csv](data/B9_half_trained_partners_run1.csv)，26,400 列。每局分數。
- **欄位：** `kind`：拿對、拿錯的 Specialist，或 Merge。
- **程式：** `experiments/claude/mid.py`

### B10 真人的複製品

- **目的：** 把隊友換成真人的複製品，看認識隊友還值不值錢。
- **設計：** 用 2019 年的真人對局，替每個人練一個模仿模型（behavior cloning）。每張圖取 6 位，各練一個 Specialist，再做一個 Merge，每一格 40 局。
- **怎麼判斷：** Headroom = 拿對的 Specialist − Merge。
- **結果：** 拿對 166 分、Merge 161 分、拿錯 153 分，Headroom 是 4.6 分 [0.8, 8.4]。複製品沒有驗證過像不像真人，只能當輔助。
- **資料：** [B10_people_clones.csv](data/B10_people_clones.csv)，5,760 列。每局分數。
- **欄位：** `partner` 是第幾位真人的複製品。
- **程式：** `experiments/claude/humans.py`、`experiments/claude/people.py`

### B11 中途換一次隊友（HSP）

- **目的：** 檢查 HSP 在 S2 掉最多，是不是因為還記得舊的隊友。
- **設計：** 前 200 步和 A 玩，後 200 步和 B 玩。換人的那一刻，只換一次記憶，之後就用自己的記憶。四種版本從同一個狀態開始，用同一組亂數。12/22 只做 HSP，其他四種在 C6。
- **怎麼判斷：** new − old 就是「記得舊的隊友」的代價。
- **結果：** −0.6 分 [−1.7, 0.5]，看不出代價。
- **資料：** [B11_C6_partner_change.csv](data/B11_C6_partner_change.csv)，60,000 列。每局分數，`batch` 是 deck_1222 的列。
- **欄位：** `cond`：keep 不換記憶；new 換成和 B 玩過的一局；old 換成和 A 玩過的另一局；forget 清空。`score_with_A` 是前 200 步的分數，`score_with_B_1_50` 是換人後第 1–50 步的分數。
- **程式：** `experiments/claude/change.py`

## C. 助教會議後的重跑（12/22 晚上到 12/23 早上）

### C1 Specialist 和 PPO Generalist 各練 3 次

- **目的：** 助教要求至少 3 次訓練、要有 std，並且用 PPO Generalist 當基準。
- **設計：** 和 B4 相同，再練第 2、3 次，三次都用新的對局重新計分。
- **怎麼判斷：** 平均的區間大於 0，而且三次都大於 0，才說適應有用。
- **結果：** 照規則成立，**但 PPO Generalist 和每個隊友玩的局數只有 Specialist 的一半，請改用 D7 的數字。** Specialist 250.4 ± 1.8 分，PPO Generalist 230.6 ± 1.2 分，Headroom 19.7 ± 2.9 分 [11.9, 28.6]。依 Headroom 把隊友分兩半：一半值 29.5 ± 4.5 分，另一半只值 9.9 ± 1.2 分。分成 High 和 Low 之後，HSP 從第 3 升到第 1，但和 MEP 的差距在誤差內。
- **資料：** [C1_C9_headroom_3_runs.csv](data/C1_C9_headroom_3_runs.csv)，1,980 列。`pool` 是 fully_trained 的列。這一項只存了每一格的平均，沒有存每局分數。
- **欄位：** `games` 是這個平均用了幾局：拿對的 Specialist 和 PPO Generalist 是 80 局，拿錯的每一格 4 局。
- **程式：** `experiments/claude/rerun.py train_R`、`eval_R`

### C2 S2 的 Oracle，從不換隊友開始

- **目的：** 助教問：第 13 頁說認識隊友有用，為什麼第 16 頁的 Oracle 反而更差？
- **設計：** 只改變換人的速度：不換、每局約 2、8、20 次，和 S2 Reactive（約 30 次）。隊友是同樣 10 個練完的，兩邊都和他們練過，各練 3 次。
- **怎麼判斷：** 不換人時，要和 C1 差不到 5 分，否則當成程式有錯。預測：換得越快，認識隊友越不值錢。
- **結果：** **兩個都成立。** 差距是 18.1、9.4、9.5、−0.3、−2.6 分。兩頁沒有矛盾。
- **資料：** [C2_s2_oracle_by_speed.csv](data/C2_s2_oracle_by_speed.csv)，8,640 列。每局分數。
- **欄位：** `partners`：10_fully_trained 是主要的比較；all_20 只用第 1 次訓練，而且 PPO Generalist 沒有和練到一半的隊友練過，所以不公平，D6 會補上。`change_chance_per_step` 是每一步換人的機率。`agent` 的 same_preference_specialist 是 B8 用錯的那種給法。
- **程式：** `experiments/claude/rerun.py s2`

### C3 GRU 對照組練 3 次

- **目的：** 助教問：Bayesian 太特別，一般的 GRU 能不能學會認隊友？
- **設計：** 和 B6 的 GRU 相同，再練第 2、3 次。
- **怎麼判斷：** 三次的 same − other 都大於 0，才說學得會。
- **結果：** **成立。** own 241.9 ± 0.7、same 225.8 ± 1.6、other 208.1 ± 1.8，same − other 是 17.7 ± 3.4 分 [11.6, 24.2]。
- **資料：** [B6_C3_gru_and_merge.csv](data/B6_C3_gru_and_merge.csv)，37,200 列。`agent` 是 GRU 的列。這裡的數字只用 `_final` 的隊友，也就是它練過的。
- **欄位：** 和 B1 相同。
- **程式：** `experiments/claude/distill.py --seeds 2 3 --windows 400`

### C4 把 Ghost 拆開

- **目的：** 助教指出：B1 的 ghost 讓 agent 看到錯的隊友，這個畫面也會寫進記憶，所以兩個都錯了。
- **設計：** 把「做決定時看到誰」和「寫進記憶的是誰」分開換。3 張圖 × 20 個隊友 × 2 個座位 × 4 局，七種公開方法和我們練的 GRU。
- **怎麼判斷：** 眼前的隊友值幾分 = own − now。對隊友的記憶值幾分 = msame − mother，區間大於 0 才說有用到。
- **結果：** 眼前的隊友換錯，少 36.9 分 [30.7, 43.6]。只有記憶裡的隊友換錯，少 4.9 分 [3.3, 6.7]，HSP 最多，11.1 分 [7.5, 14.9]。
- **資料：** [C4_ghost_split.csv](data/C4_ghost_split.csv)，76,800 列。每局分數。
- **欄位：** `cond`：own 都不換；now 只有眼前錯；mother 只有記憶錯；msame 是 mother 的對照，記憶裡是同一位隊友的另一局；both 兩個都錯，等於舊的 ghost。
- **程式：** `experiments/claude/rerun.py view`

### C5 舊記憶的檢查，補其他四種方法

- **目的：** B2 只做了 HSP，補齊 FCP、MEP、TrajeDi、COLE。
- **設計：** 和 B2 相同。
- **怎麼判斷：** 區間大於 0 才說有用到。預測：四種都小於 5 分。
- **結果：** **成立。** 四種平均 2.2 分 [0.8, 3.6]，最高的是 MEP，4.4 分。
- **資料：** [B2_C5_late_memory.csv](data/B2_C5_late_memory.csv)，45,000 列。`batch` 是 rerun_1223 的列。
- **欄位：** 和 B2 相同。
- **程式：** `experiments/claude/transplant.py --out results/late`

### C6 中途換一次隊友，補其他四種方法

- **目的：** B11 只做了 HSP，補齊其他四種。
- **設計：** 和 B11 相同。
- **怎麼判斷：** 看 new − old。
- **結果：** 四種平均 −0.4 分 [−0.9, 0.1]，看不出影響。
- **資料：** [B11_C6_partner_change.csv](data/B11_C6_partner_change.csv)，60,000 列。`batch` 是 rerun_1223 的列。
- **欄位：** 和 B11 相同。
- **程式：** `experiments/claude/change.py`

### C7 隊友會不會換 × 值不值得認識

- **目的：** 助教說這是兩個獨立的軸，可以疊加。看 S2 的名次變化，是哪一個軸造成的。
- **設計：** 依 C1 的 Headroom，每張圖把 10 個練完的隊友分成 High 5 個、Low 5 個，再各跑「不換」和「像 S2 Reactive 一樣換」。七種方法和我們的打法都跑。
- **怎麼判斷：** 沒有事先預測方向。
- **結果：** 名次主要被「會換」改變。E3T 相對 MEP 的分數，因為隊友會換多 32.7 分 [24.2, 40.3]，因為隊友值得認識只多 8.2 分 [−0.0, 16.4]。
- **資料：** [C7_switching_x_headroom.csv](data/C7_switching_x_headroom.csv)，19,680 列。每局分數。
- **欄位：** `headroom`：high 或 low；`partner_changes`：never 或 S2_Reactive。
- **程式：** `experiments/claude/rerun.py cross`

### C8 黑箱測試：連玩兩局

- **目的：** 助教說評估應該是黑箱。只看分數，能不能看出 agent 認得隊友？
- **設計：** 先和一位隊友玩一局，再玩第二局。比較第一局的隊友和第二局是不是同一個人。五種有記憶的方法和我們的 GRU。
- **怎麼判斷：** known − unknown 的區間大於 0，才說 agent 把上一局認識的隊友用到下一局。
- **結果：** 五種方法平均 0.3 分 [−0.4, 1.1]，看不出差別。但確定會用記憶的 GRU 也只有 2.3 分 [−0.0, 4.6]，所以這個測試不夠靈敏。D1 是改良版。
- **資料：** [C8_two_games.csv](data/C8_two_games.csv)，40,320 列。第二局的分數。
- **欄位：** `cond`：known 是第一局和同一個人玩；unknown 是和別人玩；fresh 是第二局開始時清空記憶。
- **程式：** `experiments/claude/rerun.py warm`

### C9 30 個練到一半的隊友，練 3 次

- **目的：** B9 只練 1 次，補到 3 次，並改用 PPO Generalist 當基準。
- **設計：** 30 個隊友各練 3 個 Specialist，每張圖練 3 個 PPO Generalist。
- **怎麼判斷：** 規則和 C1 相同。
- **結果：** Headroom 是 9.5 ± 1.8 分 [5.8, 14.2]，適應還是有用，但只有一半大。HSP − MEP 的差距往 HSP 移動 9.5 分 [−7.6, 26.4]，方向相同但不顯著。
- **資料：** [C1_C9_headroom_3_runs.csv](data/C1_C9_headroom_3_runs.csv)，1,980 列。`pool` 是 half_trained 的列。只存了每一格的平均。
- **欄位：** 和 C1 相同。
- **程式：** `experiments/claude/rerun.py train_M`、`eval_M`

### C10 從記憶猜隊友是誰

- **目的：** 看 agent 的記憶裡，有沒有「隊友是誰」的資訊。
- **設計：** 用線性分類器，從 agent 的記憶猜現在是 20 個隊友裡的哪一個，再和「只看當下畫面」比。五種方法各 2 個 checkpoint，每個 400 局。
- **怎麼判斷：** 記憶猜得比當下畫面準，才說記憶裡有隊友的資訊。亂猜是 5%。
- **結果：** 第 100 步以後，記憶猜對 14.1%，當下畫面猜對 12.3%，只多 1.7 個百分點 [1.1, 2.3]。
- **資料：** [C10_guess_partner_accuracy.csv](data/C10_guess_partner_accuracy.csv)，420 列。一列是一個 agent 在一個時間點的正確率。
- **資料：** [C10_action_change_by_game.csv](data/C10_action_change_by_game.csv)，12,000 列。每局換掉記憶後，動作機率變了多少。
- **欄位：** `read_from`：memory 或 current_frame。`action_change_same`、`_other`、`_wipe` 是換成同隊友、別人、清空之後，動作機率的平均變化（0 是沒變，1 是完全不同）。
- **程式：** `experiments/claude/probe.py`

## D. 12/23 白天補做的六個問題

### D1 改良的黑箱測試

- **目的：** C8 不夠靈敏。改良之後，能不能用來判斷單一 agent 會不會適應？
- **設計：** 和 C8 相同，但隊友換成 10 個 Headroom 已知的，並把分數切成每 50 步一段。加上兩個確定會適應的對照組：Bayesian 和 GRU，各 3 次。
- **怎麼判斷：** 主要看第二局前半、High Headroom 隊友的 known − unknown。兩個對照組都大於 0，這個測試才能用來判斷單一 agent。
- **結果：** **不能用來判斷單一 agent。** 主要的比較：Bayesian 1.3 分 [0.4, 2.3]，GRU 1.5 分 [−0.1, 3.4]，公開的五種平均 −0.0 分 [−0.5, 0.4]。只有 Bayesian 大於 0，GRU 沒有。
- **資料：** [D1_two_games_sensitive.csv](data/D1_two_games_sensitive.csv)，89,280 列。第二局的分數，和每 50 步的分數。
- **欄位：** `cond` 和 C8 相同；`partner` 是第二局的隊友；`first_partner` 是第一局的隊友；`game` 相同的三列用同一組亂數。
- **程式：** `experiments/claude/rerun2.py`（warm2）

### D2 把「會玩」和「會合作」分開

- **目的：** 總分把不同的能力混在一起。分開之後，七種方法的名次一樣嗎？
- **設計：** 35 個公開的 agent 各和自己的複製品玩，每張圖 160 局。會玩 = 和自己玩的分數；會合作 = Low Headroom 隊友上的 BR-Prox；會適應 = High Headroom 隊友上的 BR-Prox。
- **怎麼判斷：** 三個量的名次不同，才說總分混在一起。這是我們自己的定義，要組員同意才能用。
- **結果：** **名次不同。** COLE 和自己玩是第 1（356.0 ± 11.3 分），和官方隊友玩是第 6；SP 是第 2 和第 7。35 個 agent 的名次相關是 −0.27 [−0.44, −0.04]，拿掉 SP 之後是 0.06 [−0.16, 0.30]。但「會合作」和「會適應」的名次幾乎一樣。
- **資料：** [D2_self_play.csv](data/D2_self_play.csv)，16,800 列。和自己的複製品玩的每局分數。
- **欄位：** 無。
- **程式：** `experiments/claude/rerun2.py`（self）

### D3 記憶移植適不適用其他有記憶的方法

- **目的：** 目前只在 Bayesian 和一種 GRU 上確認過，再加三種訓練方式。
- **設計：** **GRU_no_partner_info：** GRU 學 PPO Generalist 的打法，老師的動作和隊友是誰無關，所以沒有對隊友的記憶可以學。**GRU_PPO：** 用 PPO 直接訓練的 GRU。**GRU_PPO_memory_off：** 同樣的訓練，但關掉記憶。各練 3 次，做和 B1 一樣的移植。
- **怎麼判斷：** 第一種的 same − other 應該包含 0，否則表示這個測法會誤判。GRU_PPO 的區間大於 0，才說這個測法在另一種訓練方式上也量得到。
- **結果：** **測法沒有誤判，但沒有多一個成功的例子。** 沒有東西可記的 GRU 是 −0.6 分 [−2.7, 1.5]。用 PPO 練的 GRU 是 −0.7 分 [−2.7, 0.9]，它沒有學會記住隊友；打開或關掉記憶，分數也差不多（252.7 ± 2.4 和 254.6 ± 4.0 分）。
- **資料：** [D3_memory_transplant_new_agents.csv](data/D3_memory_transplant_new_agents.csv)，54,000 列。每局分數。
- **欄位：** 和 B1 相同。
- **程式：** `experiments/claude/rerun2.py`（train2、test2）

### D5 HSP 為什麼在 S2 掉最多

- **目的：** S2 裡 HSP 掉最多，原因還不知道。
- **設計：** 七種方法各和 20 個隊友玩，換人的速度有五種，記下每一局兩個人做了什麼。五種有記憶的方法另外跑一個版本：隊友一換，就把記憶清空。
- **怎麼判斷：** 清空記憶後，HSP 的掉分少一半以上，才說主要原因是舊記憶。搶同一份工作、等隊友這兩種現象，只能說一起發生。
- **結果：** **不是因為記得舊的隊友，真正的原因還不知道。** 從不換人到 S2，HSP 掉 39.4 分 [36.5, 42.2]，其他方法最多掉 20.3 分。隊友一換就清空記憶，HSP 反而多掉 7.4 分 [3.4, 13.3]。搶同一份工作的時間，和其他方法差不多。HSP 是唯一站著不動變多的方法，但和其他五種（不含 SP）比只多 10.8 步 [8.5, 13.3]，解釋不了全部的掉分。
- **資料：** [D5_why_hsp_drops.csv](data/D5_why_hsp_drops.csv)，33,000 列。每局的分數和行為。
- **欄位：** `memory_erased_at_change` 是隊友一換就清空記憶；`steps_on_same_job` 是兩人做同一邊工作的步數；`steps_standing_still` 是 agent 站著不動、也沒拿放東西的步數；`longest_time_without_work` 是兩人都沒有拿放東西的最長步數；`agent_` 和 `partner_` 開頭的，是兩人各做了幾次那個動作。
- **程式：** `experiments/claude/rerun2.py`（why）

### D6 S2 用全部 20 個隊友，練 3 次

- **目的：** C2 的 all_20 不公平。讓兩邊都和 20 個隊友練過，再比一次。
- **設計：** PPO Generalist 改成和 20 個隊友一起練，練 3 次，和 20 個 Specialist 組成的 Oracle 比。五種換人的速度都跑。
- **怎麼判斷：** 區間大於 0，而且三次都大於 0，才說在那個速度下認識隊友有用。
- **結果：** **換得越快，認識隊友越不值錢。** 差距是 12.4、9.9、0.4、−3.1、−5.5 分（不換、每局約 2、8、20 次、S2 Reactive），前兩個的區間大於 0。到 S2 的速度，知道隊友是誰反而少 5.5 分 [−8.8, −2.2]，三次都是負的。這裡的 PPO Generalist 也還沒練夠，前兩個數字可能會變。
- **資料：** [D6_s2_oracle_20_partners.csv](data/D6_s2_oracle_20_partners.csv)，21,600 列。每局分數。
- **欄位：** 和 C2 相同。
- **程式：** `experiments/claude/rerun2.py`（train2、s2rm）

### D7 訓練量夠不夠

- **目的：** 做 D3 時發現，PPO Generalist 多練一倍之後，分數就追上 Specialist。C1 的 Headroom 會不會只是因為它還沒練夠？
- **設計：** 兩邊都從 C1 的權重接著練：Specialist 練到兩倍，PPO Generalist 練到兩倍和四倍，各 3 次。每個隊友用 80 局新的對局計分，再用同樣的網路重跑 C2 的五種換人速度。四倍的 PPO Generalist，和每個隊友玩的局數跟兩倍的 Specialist 一樣多。
- **怎麼判斷：** 「兩倍對兩倍」和「兩倍對四倍」的區間都大於 0，而且三次都大於 0，才能說適應平均有用。只有第一個成立，就說結果取決於訓練量。
- **結果：** 照規則，**「適應平均有用」成立，但只有 C1 的一半左右。** 兩邊和每個隊友都玩 1,920 局時，Specialist 265.5 ± 0.8 分，PPO Generalist 255.5 ± 0.6 分，差 10.0 ± 0.8 分 [3.6, 16.6]，三次是 9.5、9.6、10.9。幾乎都來自一半的隊友：他們值 20.2 ± 3.2 分，另一半是 −0.2 ± 2.5 分。兩邊都只練兩倍時差 19.0 ± 2.3 分 [12.0, 27.0]。用練最久的網路重跑 S2，每局換 0、2、8、20 次和像 S2 Reactive 一樣換，差距依序是 11.4、10.2、6.9、5.1、0.3 分。
- **資料：** [D7_training_length.csv](data/D7_training_length.csv)，39,240 列。每局分數。
- **資料：** [D7_s2_oracle_longer_training.csv](data/D7_s2_oracle_longer_training.csv)，10,800 列。五種換人速度的每局分數。
- **欄位：** `training`：normal 是 C1 的網路，twice 是兩倍，four_times 是四倍。`trained_with`：這個網路是和哪個隊友練的，all 10 是和 10 個都練。`agent` 是 wrong_specialist 的列，是把 Specialist 拿去配別的隊友，每一格 4 局。
- **程式：** `experiments/claude/budget.py`

## 我們自己練的網路

- 訓練過程：[training_curves.csv](data/training_curves.csv)，8,062 列，一列是一次迭代的平均訓練分數。
- 權重：第 1 次在 `experiments/claude/results/specialist/`，第 2、3 次在裡面的 `run2/`、`run3/`，Merge 和 GRU 在 `experiments/claude/results/distill/`。練更久的（D7）在 `experiments/claude/results/budget/`。

# 5. 不要再用的舊數字

| 舊的 | 問題 | 改用 |
|---|---|---|
| B4 的 17.5 分和 93% | 只練 1 次，而且基準混用 Merge 和 PPO Generalist | D7 |
| C1 的 19.7 ± 2.9 分 | PPO Generalist 和每個隊友玩的局數只有 Specialist 的一半 | D7：練得一樣多時是 10.0 ± 0.8 分 |
| C2 的 18.1 到 −2.6 分 | 同上 | D7：11.4 到 0.3 分，方向相同 |
| B8 的 −5.3 分 | 一半的隊友配錯 Specialist | D6 |
| B1 的 ghost，45.1 分 | 連記憶也換掉了 | C4：眼前 36.9 分，記憶 4.9 分 |
| B9 的 +9.2 分，成立 | 只練 1 次，而且沒有重抽隊友 | C9：9.5 分 [−7.6, 26.4]，不顯著 |
| B6 的 GRU，21.6 分 | 只練 1 次 | C3：17.7 ± 3.4 分 |

# 6. 對帳

這些數字是直接從 `data/` 的 CSV 重新算的，和報告裡的數字比對，差距都在四捨五入或平均順序的範圍內。

| 實驗 | 數字 | 從 CSV 重算 | 報告 |
|---|---|---|---|
| A1 | MEP，官方隊友 | 184.7 | 184.7 |
| A1 | E3T，S2 Reactive | 169.1 | 169.1 |
| A1 | HSP，S2 Reactive | 140.2 | 140.2 |
| A2 | 真人換主要工作的比例，random1（%） | 47.8 | 47.8 |
| B1 | Same − Other，五種平均 | 4.8 | 4.8 |
| B1 | Same − Other，HSP | 13.7 | 13.7 |
| B1 | Own − Ghost，五種平均 | 45.1 | 45.1 |
| B2 | 舊記憶的 Same − Other，HSP | 9.5 | 9.5 |
| C5 | 舊記憶的 Same − Other，其他四種平均 | 2.2 | 2.2 |
| B4 | 拿對的 Specialist | 252.7 | 253.0 |
| B4 | 拿錯的 Specialist | 105.8 | 106.0 |
| B4 | Merge，3 次平均 | 234.5 | 234.5 |
| B6 | GRU 的 Same − Other，第 1 次 | 21.6 | 21.6 |
| C3 | GRU 的 Same − Other，3 次平均 | 17.7 | 17.7 |
| B6 | Bayesian 的 Own − Other | 141.5 | 141.0 |
| B9 | 拿對的 Specialist − Merge | 12.8 | 12.8 |
| B10 | 拿對的 Specialist − Merge | 4.6 | 4.6 |
| B11 | 記得對的人 − 記得舊的人，HSP | −0.6 | −0.6 |
| C6 | 記得對的人 − 記得舊的人，其他四種平均 | −0.4 | −0.4 |
| C1 | 拿對的 Specialist | 250.4 | 250.4 |
| C1 | PPO Generalist | 230.6 | 230.6 |
| C1 | Headroom | 19.7 | 19.7 |
| C9 | Headroom，練到一半的隊友 | 9.5 | 9.5 |
| C2 | 認識隊友值幾分，換人速度 never | 18.1 | 18.1 |
| C2 | 認識隊友值幾分，換人速度 1/200 | 9.4 | 9.4 |
| C2 | 認識隊友值幾分，換人速度 1/50 | 9.5 | 9.5 |
| C2 | 認識隊友值幾分，換人速度 1/20 | −0.3 | −0.3 |
| C2 | 認識隊友值幾分，換人速度 S2_Reactive | −2.6 | −2.6 |
| C4 | 只有眼前錯，五種平均 | 36.9 | 36.9 |
| C4 | 只有記憶錯，五種平均 | 4.9 | 4.9 |
| C4 | 只有記憶錯，HSP | 11.1 | 11.1 |
| C7 | E3T − MEP，隊友會換的影響 | 32.7 | 32.7 |
| C7 | E3T − MEP，值得認識的影響 | 8.2 | 8.2 |
| C8 | 同一人 − 不同人，公開的五種平均 | 0.2 | 0.3 |
| C8 | 同一人 − 不同人，GRU | 2.2 | 2.3 |
| C10 | 用記憶猜對（%） | 14.1 | 14.1 |
| C10 | 只看當下猜對（%） | 12.3 | 12.3 |
| D1 | 同一人 − 不同人，整局，Bayesian | 2.0 | 2.0 |
| D1 | 同一人 − 不同人，整局，公開的五種平均 | 0.0 | −0.1 |
| D2 | 和自己玩，COLE | 356.0 | 356.0 |
| D2 | 和自己玩，E3T | 205.3 | 205.3 |
| D3 | Same − Other，沒有東西可記的 GRU | −0.6 | −0.6 |
| D3 | Same − Other，用 PPO 練的 GRU | −0.7 | −0.7 |
| D3 | 用 PPO 練、關掉記憶的分數 | 254.6 | 254.6 |
| D5 | 隊友從不換到 S2，HSP 掉幾分 | 39.4 | 39.4 |
| D5 | 隊友從不換到 S2，MEP 掉幾分 | 17.9 | 17.9 |
| D6 | 認識隊友值幾分，不換人 | 12.4 | 12.4 |
| D6 | 認識隊友值幾分，S2 Reactive | −5.5 | −5.5 |
| D7 | Specialist，兩倍 | 265.5 | 265.5 |
| D7 | PPO Generalist，四倍 | 255.5 | 255.5 |
| D7 | 認識隊友值幾分，各玩 1,920 局 | 10.0 | 10.0 |
| D7 | 拿錯 Specialist，兩倍 | 106.1 | 106.1 |
| D7 | 認識隊友值幾分，兩邊都兩倍 | 19.0 | 19.0 |
| D7 | 認識隊友值幾分，不換人 | 11.4 | 11.4 |
| D7 | 認識隊友值幾分，S2 Reactive | 0.3 | 0.3 |

重新產生這個資料包：`python experiments/claude/make_package.py`。
