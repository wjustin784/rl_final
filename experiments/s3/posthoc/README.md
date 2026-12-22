# 事後分析（看到結果之後才寫的，不影響任何判定）

從 `experiments/` 執行：`python -W ignore s3/posthoc/<檔名>.py`

**兩個版本的真人資料**：預設用全部 55 局（規格 v1.4）。指令前面加 `S3_HUMAN=v13`，就是原本排除 5 局的版本。`val_power.py` 和 `split_luck.py` 是照 9／9 的切法寫的，只用在 v1.3；v1.4 用 `human_vs_human.py`。

| 檔案 | 看什麼 |
|---|---|
| `indep_check.py`、`indep_val.py` | 不用 `s3/` 的程式，從原始 csv 重算校準組、驗證組的比值（`indep_val.py` 預設 55 局，加 `v13` 是排除 5 局） |
| `val_power.py`、`split_luck.py` | 驗證那一步靠運氣會不過的機率；兩半差距有多少見 |
| `val_units.py` | 驗證組的差距來自哪些玩家；逐組拿掉 |
| `restrict.py` | H3c 只看部分隊友時的判定 |
| `why_h3c.py` | H3c 的工作量、每個子任務的時間、卡住的局 |
| `draws.py` | 慢隊友抽工作時是不是各一半 |
| `h3b_diag.py`、`waiting.py`、`upper.py` | R 隊友的樣本數、閒置時有沒有湯可拿、random1 的判定穩不穩 |
| `r_same_grouping.py`、`weak_strong_values.py` | R 用和真人相同的分法（效率最低、最高的三分之一）重算；每一組的實際數值 |
| `five_games.py`、`idle_players_in_kept_games.py` | 排除的 5 局裡每位玩家做了什麼；不排除會怎樣；保留的局裡還有沒有同類的 |
| `align_table.py` | S3 的隊友和驗證組真人，在四個指標上的比值和絕對值 |
| `s2_without_five_games.py`、`s2_seed_check.py` | 排除 5 局後 S2 的 9 格檢查；本地程式能不能重現 S2 的逐局分數（要先把 S2 的結果檔存到一個資料夾） |
| **腳本還是指標的問題？** | |
| `known_answer.py` | 隊友的速度和繞路由我設定，看指標讀不讀得回來；腳本的哪個習慣最耗步數 |
| `human_vs_human.py` | 真人隨機分兩半互考，過關的機率；S3 和真人的差距，有沒有超過真人彼此的差距；ICC。加 `drop66` 是拿掉玩家 29 那一局 |
| `random_rule.py` | 「同一格 3 步就隨機走一步」這條規則，在什麼情況下觸發 |
| `path_levels.py` | 路徑效率的絕對值：真人、正常隊友、慢隊友；多走的步數花在哪裡 |
| **照專案的邏輯：真人的範圍、R 的缺口、S3 補上沒有** | |
| `coverage_view.py` | 把每位真人、每個 R 隊友、每個 S3 隊友放上同一把尺；有多少真人比 R 最慢的隊友還慢 |
| `s2_ruler.py`、`s2_ruler_checks.py` | 用 S2 的方法（差距 ÷ 真人彼此差距的第 95 百分位）量速度和路徑；換單位、換資料之後結論變不變 |
| `reference_check.py` | 正常隊友如果不對應到快的真人，而是對應到其他真人，「R 缺慢的那一群」還成不成立 |
| `spread_check.py` | 同一群裡，慢的三分之一 ÷ 快的三分之一；真人和 R 各算一次，不需要選基準 |
| `heldout_closer.py` | 換成沒拿來調速度的真人，S3 還是不是比 R 更接近慢的真人；真人隨機重分 2,000 次，每次一半調、一半比 |
| **其他** | |
| `leak_diag.py`、`lm_diag.py` | `slow_soup` 漏到另一邊、慢隊友 L/M 偏高的原因 |
