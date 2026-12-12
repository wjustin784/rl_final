# Pilot v1 詳細技術報告：ZSC 方法在不同「陌生隊友」下的排名穩定性

> 第 15 組 · 實驗負責人 · 2026/11/22
> 精簡版見 `REPORT.md`；這份是**完整實作細節版**，目標是讓任何組員看完後能：(1) 說明每個設計決策的理由、(2) 找到對應的程式碼、(3) 自己重跑或修改。
> 所有數字都直接來自 `results/` 下的 CSV，沒有手抄估計值。

---

## 目錄

0. 閱讀指南
1. 研究問題與這輪的範圍
2. 軟體環境與安裝
3. Checkpoints：來源、下載、檔案結構
4. Overcooked 環境細節
5. 被評估的方法（ego agents）
6. 隊友 pools（partner pools）：定義與實作
7. Scripted bots 的內部邏輯
8. Rollout harness（`harness.py`）
9. 大規模 sweep（`run.py`）
10. 驗證一：和官方數字比對（go/no-go）
11. 驗證二：Manipulation check
12. 分析方法（`analyze.py`）
13. 完整結果
14. 解讀
15. 實作上的已知問題與注意事項
16. 和原計畫的差異紀錄
17. 下一步
- 附錄 A：檔案清單與重跑指令
- 附錄 B：`pilot_v1.csv` 欄位說明
- 附錄 C：名詞表

---

## 0. 閱讀指南

| 你想知道 | 看哪一節 |
|---|---|
| 結論是什麼 | 13.2–13.4、14 |
| 為什麼可以相信這些數字 | 10、11 |
| 隊友到底長什麼樣 | 6、7 |
| 統計怎麼算的、「顯著」是什麼意思 | 12 |
| 有哪些地方可能有問題 | 15 |
| 怎麼重跑 / 改實驗 | 附錄 A |

---

## 1. 研究問題與這輪的範圍

**核心問題**（proposal RQ1/RQ2）：ZSC/AHT benchmark 說「方法 A 比方法 B 更會和陌生隊友合作」時，這個排名換一批不同**類型**的陌生隊友後還成立嗎？如果不成立，是哪一種 shift（seed、演算法、分工習慣、能力、非穩態）造成的？

**這輪（pilot v1）做了：**
- 用 ZSC-Eval 公開的 pretrained checkpoints（不重新訓練），6 個方法 × 5 seeds × 3 layouts = **90 個 ego agents**。
- 每個 ego 和 **52 個隊友**配對（分屬 10 個 pool），每組配對兩個位置各 10 局 → **93,600 局**。
- 驗證 pipeline 和官方一致，並驗證 scripted 隊友真的有改到我們想改的因素。
- 計算每個 pool 的方法排名、和參考排名 R 的一致性（Kendall τ-b）、雜訊基準、成對排名翻轉。

**這輪沒做：** RQ3（和真人 / BC-human 排名比較）、S5 BC-human pool、TrajeDi（缺 checkpoint）。

---

## 2. 軟體環境與安裝

| 項目 | 設定 |
|---|---|
| Conda env | `zsceval`（新建，不動 HW3 原有環境） |
| Python | 3.9.25 |
| PyTorch | 2.8.0+cpu（只用 CPU；`torch.set_num_threads(1)`，平行化靠 multiprocessing） |
| torchvision | 0.23.0（CPU 版；ZSC-Eval import 時需要） |
| numpy | 1.22.0（ZSC-Eval 的舊 Overcooked 需要舊版 numpy） |
| gym | 0.22.0 |
| scipy / pandas | 1.11.4 / 2.0.3 |
| 其他補裝 | `pygame`、`ipywidgets`、`dppy` 等（ZSC-Eval import 鏈會用到，但沒列在 requirements 裡） |
| 硬體 | 16 核 CPU；GPU 沒用到（limited compute 下也可跑） |

**安裝步驟：**
1. `git clone https://github.com/sjtu-marl/ZSC-Eval`（master）到 `experiments/external/ZSC-Eval`。
2. `pip install -e . --no-deps`：用 `--no-deps` 是因為官方 requirements 會拉進衝突的版本；改成手動補需要的套件。
3. 依序補裝 import 時缺少的模組（見上表）。
4. 預先計算 Overcooked 的 motion/joint planner pickle（存在 repo 的 `data/planners`）。Scripted agents 的路徑搜尋會用到，第一次計算很慢，之後會讀 cache。
5. 設定環境變數 `POLICY_POOL=experiments/external/policy_pool`，`harness.py` 開頭會自動 `setdefault`。

**踩到的相容性問題**（都已解決）：
- 缺 `pygame` / `ipywidgets` / `torchvision` → 補裝。
- `env.step` 的動作格式：要傳 `[[a0], [a1]]`（每個 agent 一個 list），直接傳 int 會在 `_action_convertor` 報 `TypeError: 'int' object is not subscriptable`。

---

## 3. Checkpoints：來源、下載、檔案結構

**來源：** HuggingFace `Leoxxxxh/ZSC-Eval-policy_pool`（ZSC-Eval 官方的 policy pool）。

**下載腳本**（scratchpad 的 `dl.py`，邏輯如下）：用 HF API 列出 `{layout}/` 下所有檔案，只保留：
- `policy_config/*`（網路結構設定）
- `fcp/s1/sp/*`（SP agents，也是 FCP 的 stage-1 population）
- `e3t/*`
- `fcp/s2/fcp-S2-s36/*`、`mep/s2/mep-S2-s36/*`、`hsp/s2/hsp-S2-s36/*`、`cole/s2/cole-S2-s75/*`
- `hsp/s1/hsp/*_w0_actor.pt` 和 `hsp/s1/hsp/benchmarks-s20.yml`（R pool 的 bias agents）

16 threads 平行下載，`.tmp` 後 rename（可中斷續傳）。大小：random1 172 MB、random3 222 MB、unident_s 238 MB。

**Policy config（`policy_config/*.pkl`）：**

| Config | 演算法 | 給誰用 | Hidden | RNN | 觀測形狀（W×H×C） |
|---|---|---|---|---|---|
| `mlp_policy_config.pkl` | MAPPO | SP、E3T、R 的 bias agents、SP-mid | 64，layer_N=1 | 否 | random1 5×5×20、random3 8×5×20、unident_s 9×5×20 |
| `rnn_policy_config.pkl` | R-MAPPO | FCP、MEP、HSP、COLE | 64，layer_N=1 | 是（recurrent_N=1） | 同上 |

兩種 config 的 `cnn_layers_params` 都是 `32,3,1,1 64,3,1,1 32,3,1,1`（3 層 3×3 conv）。觀測是 Overcooked 的 lossless state encoding（20 個 channel 的 grid）。動作空間是 `Discrete(6)`：上、下、左、右、STAY、INTERACT。

---

## 4. Overcooked 環境細節

- **版本：** ZSC-Eval 內建的 Overcooked「old」版本（`--overcooked_version old`），和 ZSC-Eval 官方評估一致。
- **每局長度：** 400 步（`--episode_length 400 --use_proper_time_limits`），固定長度，沒有提前結束。
- **Reward：** 只用 sparse reward（`ep_sparse_r`），每送出一碗洋蔥湯 +20，兩人共享。評估時**不使用** shaped reward。
- **Layouts：**

| 代號 | 名稱 | 特色 | 為什麼選 |
|---|---|---|---|
| random1 | Coordination Ring | 環形走道，兩人容易互相卡住 | ZSC-Eval 有真人實驗 → RQ3 可用 |
| random3 | Counter Circuit | 中間有檯面，可以透過檯面傳洋蔥 | 最難的 layout 之一；有真人實驗 |
| unident_s | Asymmetric Advantages | 兩人各在一邊，資源位置不對稱 | 分工特別重要；位置效應明顯（見 13.6） |

- **事件計數（`SHAPED_INFOS`，每個 agent 各一份）：** 共 17 項，包含 `PLACEMENT_IN_POT`（放食材進鍋）、`USEFUL_DISH_PICKUP`（有用的拿盤子：當 #已拿盤子 < #煮中鍋 + #未滿鍋，且檯面上沒盤子時才算）、`SOUP_PICKUP`（從鍋裡盛湯）、`delivery`（送餐）、`STAY`、`MOVEMENT`、`IDLE_MOVEMENT`（撞牆等無效移動）、`IDLE_INTERACT_*`（無效互動），以及各種「放到檯面 / 從檯面拿」。完整清單見附錄 B。
- 每局結束時從 `info["episode"]["ep_category_r_by_agent"]` 取這 17 項的累計次數。

---

## 5. 被評估的方法（ego agents）

| 方法 | 訓練方式（一句話） | Checkpoint 路徑（`{L}` = layout） | Config |
|---|---|---|---|
| **SP** | 純 self-play | `{L}/fcp/s1/sp/sp{1..5}_final_actor.pt` | mlp |
| **E3T** | End-to-end，訓練隊友 = 自己的策略和隨機策略的混合 | `{L}/e3t/s1/e3t/{1..5}.pt` | mlp |
| **FCP** | 和一群 SP agents（含訓練中途的 checkpoints）配對訓練 | `{L}/fcp/s2/fcp-S2-s36/{1..5}.pt` | rnn |
| **MEP** | population 訓練時加 entropy bonus，增加多樣性 | `{L}/mep/s2/mep-S2-s36/{1..5}.pt` | rnn |
| **HSP** | 和帶有 hidden utility（偏好）的 biased agents 配對訓練 | `{L}/hsp/s2/hsp-S2-s36/{1..5}.pt` | rnn |
| **COLE** | Open-ended population（用 graphic-form game 挑隊友） | `{L}/cole/s2/cole-S2-s75/{1..5}.pt` | rnn |

- 依 ZSC-Eval 的命名，`S2` 是 stage 2（最終 ego），`s36` / `s75` 是 population 大小。我們選這幾個是因為 **repo 裡官方評估 JSON 用的就是它們**，才能做 go/no-go 比對。
- **排名單位是「方法」**：5 個 seed 合併計算（見 12.2）。
- **TrajeDi 沒放進來**：HF 上只有 random0 有 TrajeDi 的 S2 模型。
- 程式：`pools.py` 的 `ego_spec(layout, method, seed)`。

---

## 6. 隊友 pools：定義與實作

程式：`pools.py` 的 `partner_pools(layout, ego_method, ego_seed)`，對每個 ego 回傳 `{pool 名稱: {partner_id: spec}}`。spec 是 `{config, actor}`（神經網路）或 `{script: 名稱}`（scripted bot）。

### 6.1 每個 ego 的 52 個隊友

| Pool（CSV 中的名稱） | 分析時的名稱 | 隊友 | 數量 | Shift 軸 |
|---|---|---|---|---|
| `R` | R | ZSC-Eval 官方 benchmark 的 bias agents | 20 | 參考 |
| `SELF` | self-play | ego 自己 | 1 | sanity check |
| `S0_seed` | S0 seed | 同方法的其他 4 個 seed | 4 | 換 seed |
| `S1_algo` | S1 algorithm | 其他 5 個方法 × seed {1, 2} | 10 | 換演算法 |
| `S2_conv` | S2 soft（附錄） | `bot_p0.1`、`bot_p0.5`、`bot_p0.9` | 3 | 分工偏好（軟） |
| `S2_role` | 併入 S2 role | `place_onion_in_pot`、`deliver_soup` | 2 | 分工（硬） |
| `S3_eps` | S3 ε-noise | `bot_p0.5_eps0.1`、`_eps0.2`、`_eps0.4` | 3 | 能力（隨機失誤） |
| `S3_spmid` | S3 SP-mid | SP seed 6–10 的 mid checkpoint | 5 | 能力（訓練不足） |
| `S4_switch` | S4 soft（附錄） | `bot_switch_0.1to0.9`、`_0.9to0.1` | 2 | 非穩態（軟） |
| `S4_role` | S4 role-switch | `role_switch_onion2deliver`、`_deliver2onion` | 2 | 非穩態（硬） |

合計 20 + 1 + 4 + 10 + 3 + 2 + 3 + 5 + 2 + 2 = **52**。

> **命名注意：** CSV 裡的 pool 名稱是「跑實驗時」的名稱。後來 manipulation check 發現軟偏好 bot 無效，分析時（`analyze.py` 的 `regroup()`）重新分組：
> - **S2 role（主分析）** = `place_onion_in_pot` + `bot_p0.5` + `deliver_soup`（只放洋蔥 / 平衡 / 只送餐，3 個）
> - **S2 soft** = 原本的 `S2_conv`（p = 0.1 / 0.5 / 0.9）
> - **S4 role-switch（主分析）** = 原本的 `S4_role`
> - **S4 soft** = 原本的 `S4_switch`

### 6.2 R：ZSC-Eval 的參考隊友

- 檔案：`{L}/hsp/s1/hsp/benchmarks-s20.yml`。`reference_pool()` 用 regex 讀出 `bias{i}_{mid,final}` 和對應的 actor 路徑，並 assert 剛好 20 個。
- 這 20 個是從 HSP **stage-1** 的 biased population 中，依 `zsceval/utils/bias_agent_vars.py` 的 `LAYOUTS_EXPS` 選出的 10 個（例如 random1：`[3, 15, 71, 74, 77, 80, 99, 119, 120, 134]`），每個取 mid 和 final 兩個 checkpoint。
- actor 路徑例：`random1/hsp/s1/hsp/hsp3_mid_w0_actor.pt`。
- **重要：** 路徑本身就證明 R 來自 HSP 的訓練 pipeline。HSP 的 stage 2 就是和這類 agents 訓練的，所以 **R 對 HSP 不算 unseen**。

### 6.3 S0 / S1：神經網路隊友

- S0：ego 是 `fcp` seed 3 時，隊友是 `fcp1, fcp2, fcp4, fcp5`。
- S1：ego 是 `fcp` 時，隊友是 `sp1, sp2, e3t1, e3t2, mep1, mep2, hsp1, hsp2, cole1, cole2`。
- **這兩個 pool 的隊友會隨 ego 改變**（ego-dependent），每個方法面對的不是同一份考卷，影響見 12.3 和 15。

### 6.4 S3 SP-mid

- `{L}/fcp/s1/sp/sp{6..10}_mid_actor.pt`：SP 訓練到一半的 checkpoint，代表「能力較差但動作是 RL 學出來的」隊友。
- 刻意用 seed 6–10，避開當作 SP ego 的 seed 1–5。
- **FCP 的 stage-1 population 就是這些 SP（含 mid checkpoints）**，所以這個 pool 對 FCP 不算 unseen。

---

## 7. Scripted bots 的內部邏輯

所有 scripted bot 都建立在 ZSC-Eval 的 `zsceval/envs/overcooked/script_agent/`。理解它們的行為，是理解 manipulation check 結果的關鍵。

### 7.1 基礎：`RandomScriptAgent`（ZSC-Eval 原生）

- Bot 由多個「sub-task」（period）組成，例如 `pickup_onion_and_place_in_pot`、`pickup_soup_and_deliver`。每個 period 有機率權重。
- `reset()`：依權重抽一個 period。
- `step()`：如果目前 period 完成，就重抽一個；然後由該 period 用 planner 算出下一步動作。
- **防卡住機制：** 如果位置連續 3 步沒變，就改成隨機方向移動。
- Period 內部用 motion planner 找路徑。在 random3 偶爾會找不到路徑而報 `RuntimeError`（見 7.6）。

### 7.2 S2 soft：`Noisy_Agent(onion_ratio=p, soup_ratio=1-p, noise_ratio=0)`

- 4 個 period：放洋蔥進鍋（權重 p）、亂放洋蔥（0，因為 noise=0）、送湯（1−p）、亂放湯（0）。
- **關鍵的 override 邏輯（manipulation check 失敗的原因）：**
  - 如果目前任務是「拿洋蔥」但**沒有空鍋或未滿的鍋** → 強制改成送湯。
  - 如果目前任務是「送湯」但**手上沒湯，而且沒有煮中或已煮好的湯** → 強制改成放洋蔥。
- 換句話說，**分工主要由當下的遊戲狀態決定，p 只在兩種任務都可行時才起作用**。在 random1 和 random3，大部分時間鍋子都不滿、也沒有湯，所以不論 p 是多少，bot 大多在放洋蔥。
- 我們用 `noisy(p)` 包裝它。p 只能用 0.1 / 0.9 而不是 0 / 1，因為原始 class 的 `make_new_period(i=[2,3])` 在權重全為 0 時會除以 0。

### 7.3 S2 role：`place_onion_in_pot`、`deliver_soup`（ZSC-Eval 原生）

- `SinglePeriodScriptAgent`：只有一個 period，**沒有 override**，所以真的只做一件事。
- `place_onion_in_pot`：永遠拿洋蔥放進鍋，從不拿盤子或送餐。
- `deliver_soup`：永遠拿盤子 → 盛湯 → 送餐，從不放洋蔥。ego 必須一個人包辦所有洋蔥。

### 7.4 S3 ε-noise：`EpsilonAgent(noisy(0.5), ε)`（我們寫的）

```python
def step(self, mdp, state, player_idx):
    a = self.inner.step(mdp, state, player_idx)   # 先讓內部 bot 照常前進
    if random.random() < self.eps:
        return random.choice(Action.ALL_ACTIONS)  # 6 個動作均勻抽
    return a
```

- 先呼叫內部 bot 的 `step`，是為了讓它的狀態機繼續前進（不然「被打斷」的那一步會讓它卡在同一個子任務）。
- 隨機動作從全部 6 個動作抽，包含 STAY 和 INTERACT。所以 ε 越大，`STAY` 和 `IDLE_MOVEMENT` 都會增加（13.5 可驗證：ε=0.4 時每局 STAY 約 27 次）。
- 內部 bot 用 p=0.5，所以 S3 和 S2 的 `bot_p0.5` 只差「有沒有失誤」。`bot_p0.5` 就是 ε=0 的對照組。

### 7.5 S4：`SwitchAgent(A, B, switch_t=200)`（我們寫的）

- 內部計數器 `t`：前 200 步用 bot A；第 201 步先用當下 state 對 B 做 `reset`，之後都用 B。
- S4 role-switch：A、B 是 `place_onion_in_pot` 和 `deliver_soup`（兩種順序）。
- S4 soft：A、B 是 `noisy(0.1)` 和 `noisy(0.9)`（兩種順序）。

### 7.6 `SafeAgent`（我們寫的穩定性 wrapper）

- ZSC-Eval 的 `script_agent/utils.py` 的 `random_move` 在 random3 偶爾會因為路徑長度 > 10 而 raise `RuntimeError`。第一次 sweep 就是因為這個 crash。
- `SafeAgent` 包住每一個 scripted bot：遇到 `RuntimeError/TypeError/IndexError/ValueError` 時，這一步改成隨機動作，並累加 `SafeAgent.failures`。
- `run.py` 在每個 job 結束時，如果 failures 有增加，就寫一行 `SCRIPT_FAIL_STEPS` 到 log。
- **統計：** scripted 隊友總共約 864 萬步（12 個 bot × 30 egos × 2 位置 × 10 局 × 400 步 × 3 layouts），log 中共 14 個 job 出現失敗，**合計只有 21 步**。影響可忽略。

### 7.7 註冊機制

ZSC-Eval 的環境是用名稱 `"script:<name>"` 去 `script_agent.SCRIPT_AGENTS` 字典查 bot 的 factory。`harness.py` 在 import 時把我們的 `SCRIPTED` 字典逐一包成 `SafeAgent` 後寫進 `sa.SCRIPT_AGENTS`。所以**原生的 `place_onion_in_pot` / `deliver_soup` 也被 SafeAgent 包住了**（覆寫同名項）。環境的 bot 呼叫方式和 ZSC-Eval 自己的評估完全一樣。

---

## 8. Rollout harness（`harness.py`）

### 8.1 建環境：`make_args` / `make_env`

- 用 ZSC-Eval 自己的 argparser（`get_overcooked_args(get_config())`），參數是：
  `--env_name Overcooked --algorithm_name population --layout_name {L} --num_agents 2 --episode_length 400 --use_proper_time_limits --eval_stochastic --overcooked_version old`
- 另加 `agent0_policy_name` / `agent1_policy_name`：隊友是 scripted bot 時，該位置設成 `"script:<name>"`，環境內部會自己控制那個位置。神經網路的位置設成空字串。
- `Overcooked(all_args, run_dir=None, evaluation=True)` 建環境，然後 `env.seed(seed)`。

### 8.2 載入 policy：`load_policy(config, actor)`

1. 讀 `policy_config.pkl`（有 `lru_cache`，同一 process 只讀一次）。內容是 `(args, obs_space, share_obs_space, act_space)`。
2. `make_trainer_policy_cls(args.algorithm_name, use_single_network=...)` 取得 MAPPO / R-MAPPO 的 policy class。
3. 在 CPU 上建 policy，`load_checkpoint({"actor": path})` 只載入 actor（評估不需要 critic）。
4. 包成 ZSC-Eval 的 `EvalPolicy`（負責 RNN hidden state 的管理），再 `prep_rollout()`。

這和 ZSC-Eval 官方評估載入 policy 的方式相同，所以 MLP 和 RNN 兩種 policy 都由同一套 code 處理。

### 8.3 單組 rollout：`run_pair(layout, ego, partner, ego_pos, n_episodes, seed)`

```
設定 random / numpy / torch 的 seed
建環境（scripted 隊友的話，在 partner_pos 填 "script:<name>"）
載入 ego policy；如果隊友是神經網路，也載入隊友 policy
for 每一局:
    obs, _, avail = env.reset()
    每個 NN policy: reset(1, 2)；register_control_agent(0, pos)   # 1 個 env、2 個 agent；重設 RNN state
    for t in 0..399:
        每個 NN policy: a = pol.step(obs[pos][None], [(0, pos)], deterministic=False,
                                     available_actions=avail[pos][None])
        env.step([[a0], [a1]])      # scripted 位置的動作會被環境內部的 bot 取代
    取 info["episode"]：ep_sparse_r（team reward）與兩人各 17 項事件次數
```

- **Stochastic policy**（`deterministic=False`）：和官方 `--eval_stochastic` 一致。這也是我們和官方數字有 ±幾 % 差距的主要來源。
- 有傳 `available_actions`，和官方評估一致。
- 回傳每局一個 dict：`episode, reward, ego_<事件>..., partner_<事件>...`（`ego_` / `partner_` 依位置對應）。

### 8.4 位置

ego 會在兩個位置（player 0 和 player 1）各跑一次。在 unident_s 這種不對稱 layout，位置影響很大（13.6）。兩個位置平均之後才和官方的 `either-*` 數字比較。

---

## 9. 大規模 sweep（`run.py`）

### 9.1 Job 定義

一個 job = (layout, ego_method, ego_seed, pool, partner_id, ego_pos)，跑 10 局。

每個 layout 有 30 egos × 52 隊友 × 2 位置 = **3,120 jobs** = 31,200 局。3 個 layouts 共 9,360 jobs = **93,600 局**。

### 9.2 執行方式

- `multiprocessing` 用 fork context，`Pool(15 workers, maxtasksperchild=50)`。定期回收 worker，避免記憶體累積。
- `imap_unordered(chunksize=1)`：哪個 job 先完成就先寫，每寫一次就 `flush`。
- **可續跑（resumable）：** 啟動時讀現有 CSV，把已完成的 job key 收集起來，只跑缺的。第一次 sweep 因 7.6 的 RuntimeError 中途 crash，加上 SafeAgent 後直接續跑，沒有重複資料（驗證：`pilot_v1.csv` 中 (layout, ego, seed, pool, partner, pos, episode) **0 筆重複**）。
- **錯誤隔離：** 單一 job 發生例外時印 `JOB FAILED` 並回傳空，不會讓整個 sweep 掛掉。缺的 job 下次續跑會自動補。最終 3 個 log 中 `JOB FAILED` 都是 0 次。
- **可重現的 seed：** 每個 job 的 seed 是 `zlib.crc32("|".join(job_key)) % 2^31`。一開始用 Python 的 `hash()`，但它每個 process 的結果不同（hash randomization），所以改成 crc32。同一個 job 不論在哪個 process、第幾次跑，seed 都相同。

### 9.3 實際執行紀錄

| Log | 內容 | Jobs | 時間 |
|---|---|---|---|
| `run_log.txt` | random1 + random3 主 sweep（crash 後續跑的那段） | 2,856 | 51.7 min |
| `run_log_unident.txt` | unident_s 全部 | 3,000 | 57.5 min |
| `run_log_s4role.txt` | 後來加的 S4 role-switch（3 layouts） | 360 | 5.0 min |

其餘 jobs 在第一次（crash 前）的 sweep 已完成。整體大約每個 layout 1 小時，16 核 CPU。

### 9.4 指令參數

`--layouts`、`--episodes`（預設 10）、`--out`、`--only-ego fcp:1`（只跑特定 ego，go/no-go 用）、`--pools R S3_eps`（只跑特定 pool）、`--workers`（預設 15）。

---

## 10. 驗證一：和 ZSC-Eval 官方數字比對（go/no-go）

### 10.1 方法（`compare_official.py`）

- 官方檔案：`zsceval/scripts/overcooked/eval/results/{layout}/{algo}/eval-*.json`，每個 ego checkpoint 一個檔案。
- 取 key `either-{partner_id}-eval_ep_sparse_r`：該 ego 和該 R 隊友、兩個位置平均的 sparse reward。
- 我們的數字：同一個 (ego, 隊友) 的 20 局平均（2 位置 × 10 局）。
- 先在 partner 層級比對（1,800 組 = 90 egos × 20 隊友），再平均到 checkpoint 層級，算相對誤差。
- **通過標準**（事先訂的）：每個 checkpoint 的相對誤差都在 ±10% 內。

### 10.2 結果：✅ 通過

| Layout | 相對誤差範圍（30 個 checkpoint） | 平均 \|誤差\| | Partner 層級相關係數 |
|---|---|---|---|
| random1 | −3.7% ～ +4.0% | 1.1% | 0.981 |
| random3 | −5.3% ～ +3.5% | 1.5% | 0.992 |
| unident_s | −1.8% ～ +1.9% | 0.7% | 0.996 |
| **全部** | −5.3% ～ +4.0% | 1.1% | **0.997**（n = 1,800） |

- 90 個 checkpoint 中只有 6 個誤差 > 3%，最大是 random3 的 −5.3%。random3 分數低（SP 只有 ~21 分 = 約 1 碗湯），相對誤差容易被放大。
- 方法層級的平均（我們 / 官方）：

| Layout | SP | E3T | FCP | MEP | HSP | COLE |
|---|---|---|---|---|---|---|
| random1 | 62.0 / 62.0 | 127.9 / 128.4 | 153.7 / 153.5 | 155.2 / 155.8 | 144.6 / 144.2 | 135.9 / 134.3 |
| random3 | 20.9 / 20.9 | 76.7 / 77.0 | 89.4 / 88.8 | 91.9 / 91.4 | 87.0 / 87.1 | 75.2 / 75.0 |
| unident_s | 179.7 / 181.4 | 275.8 / 275.0 | 303.7 / 304.0 | 304.8 / 305.4 | 290.4 / 290.3 | 253.4 / 252.6 |

- 剩下的差距來自 stochastic policy 的抽樣（我們每組 20 局；官方 JSON 的局數未必相同）。沒有系統性偏差（誤差有正有負）。

### 10.3 其他 sanity checks ✅

- **SP 只會和自己合作：** SP 的 self-play 分數遠高於和 R 配對（random1 327 vs 62；random3 186 vs 21；unident_s 490 vs 180）。
- **ε 越大分數越低：** 所有方法都隨 ε 單調下降（13.5）。
- **硬性分工 bot 的事件計數符合定義：** `place_onion_in_pot` 的拿盤子 / 送餐都是 0；`deliver_soup` 的放洋蔥是 0（13.5）。

---

## 11. 驗證二：Manipulation check（`validate_bots.py`）

### 11.1 為什麼要做

每個 scripted pool 的目的是「只改一個因素」。如果 bot 實際上沒有照設計行動，那「這個 shift 不影響排名」的結論就是假的，因為 shift 根本沒發生。

### 11.2 方法

- `SCRIPTED` 中的每個 bot（12 個：S2 soft 3 個（含 `bot_p0.5`）、S2 role 2 個、S3 3 個、S4 soft 2 個、S4 role 2 個）固定和**同一個 ego：FCP seed 1** 配對。bot 在 player 1、ego 在 player 0，每個 layout 跑 6 局。
- 逐步讀 `info["shaped_info_by_agent"][1]`，分別累計 bot 在**前半局（t < 200）**和**後半局（t ≥ 200）**的 `PLACEMENT_IN_POT`、`USEFUL_DISH_PICKUP`、`delivery`、`IDLE_MOVEMENT`。
- **Onion share** = 放洋蔥 ÷（放洋蔥 + 有用的拿盤子）。1 代表只做洋蔥，0 代表只送餐。
- 預期：
  - S2：onion share 隨 p 上升。
  - S3：無效移動隨 ε 上升。
  - S4：前後半局的 onion share 對調。

### 11.3 結果（`results/analysis/bot_validation.csv`）

**S2 soft：p 幾乎不影響分工（random1、random3）❌**

| Bot | random1 前/後半 | random3 前/後半 | unident_s 前/後半 |
|---|---|---|---|
| p = 0.1 | 0.83 / 0.79 | 0.82 / 0.85 | 0.25 / 0.15 |
| p = 0.5 | 0.85 / 0.86 | 0.87 / 0.92 | 0.44 / 0.41 |
| p = 0.9 | 0.91 / 0.95 | 0.96 / 0.91 | 0.61 / 0.67 |

在 random1 和 random3，p 從 0.1 到 0.9，onion share 只從約 0.83 變到 0.93。原因是 7.2 的 override 邏輯。只有在 unident_s，p 才有明顯作用。

**S2 role：完全照設計 ✅**

| Bot | 三個 layout 的前/後半 onion share |
|---|---|
| place_onion_in_pot | 1.00 / 1.00 |
| deliver_soup | 0.00 / 0.00 |

**S3 ε-noise：失誤確實增加 ✅**（前半局 IDLE_MOVEMENT，6 局平均）

| ε | random1 | random3 | unident_s |
|---|---|---|---|
| 0（bot_p0.5） | 5.3 | 2.0 | 9.0 |
| 0.1 | 7.2 | 5.7 | 12.7 |
| 0.2 | 8.0 | 5.5 | 15.5 |
| 0.4 | 12.8 | 10.8 | 21.0 |

team reward 也隨之下降（全部 ego 平均：random1 212 → 200 → 187 → 155）。

**S4 soft：切換幅度太小 ⚠️**

| Bot | random1 前→後 | random3 前→後 | unident_s 前→後 |
|---|---|---|---|
| 0.1 → 0.9 | 0.81 → 0.95 | 0.81 → 0.92 | 0.28 → 0.60 |
| 0.9 → 0.1 | 0.94 → 0.77 | 0.95 → 0.80 | 0.64 → 0.33 |

**S4 role-switch：完全照設計 ✅**

| Bot | 三個 layout 前→後 |
|---|---|
| onion → deliver | 1.00 → 0.00 |
| deliver → onion | 0.00 → 1.00 |

### 11.4 因應

- 主分析的 S2 改用硬性分工（只放洋蔥 / 平衡 / 只送餐），S4 改用硬性分工切換，soft 版本保留在附錄對照。
- 為此補跑了 `S2_role` 和 `S4_role` 兩個 pool（`run.py --pools S2_role S4_role`）。
- **方法學教訓：** 每個 partner pool 都要做 manipulation check，應寫進 proposal 和最終報告的 protocol。

---

## 12. 分析方法（`analyze.py`）

所有分析都**分 layout 獨立進行**。Bootstrap 次數 B = 1000，亂數產生器 `np.random.default_rng(0)`（結果可重現）。

### 12.1 重新分組：`regroup()`

見 6.1 的命名注意。`bot_p0.5` 同時出現在 S2 role（平衡 bot）和 S2 soft（p = 0.5），所以會複製一份。

### 12.2 方法分數：`cells()` 和 `point_means()`

- `cells(df)`：對每個 (方法, partner_id)，把所有 seed × 位置 × 局數的 reward 串成一個陣列。例如 R pool 每個 cell 有 5 seeds × 2 位置 × 10 局 = 100 局。
- **方法分數 = 各隊友平均的平均**（每個隊友權重相同），不是所有局直接平均。這樣隊友數量多的子群不會主導結果。
- 排名：分數高者為第 1 名（`(-x).argsort().argsort() + 1`）。

### 12.3 Hierarchical bootstrap：`boot_means()`

每次 bootstrap：
1. **抽隊友：** 從該 pool 的隊友中有放回抽 n 個（n = 隊友數）。
2. **抽局：** 每個被抽中的隊友，從它的 cell 有放回抽同樣數量的局，取平均。
3. 方法分數 = 這些隊友平均的平均。

**Paired vs. unpaired：**
- 如果所有方法的隊友集合完全相同（R、S2、S3、S4），用 **paired**：同一次 bootstrap 中所有方法抽到同一組隊友。這樣比較兩個方法時，「抽到哪些隊友」的變異會相互抵消，檢定力較高。
- S0、S1、SELF 的隊友依 ego 而不同，只能 **unpaired**：每個方法獨立抽。

95% CI = bootstrap 分布的第 2.5 和 97.5 百分位。

**為什麼要 hierarchical：** 主要的不確定性來自「選了哪些隊友」，不只是 episode 的隨機性。只對 episode 做 bootstrap 會嚴重低估 CI。

### 12.4 排名一致性：Kendall's τ-b

- `scipy.stats.kendalltau(R 的 6 個方法分數, 該 pool 的 6 個方法分數, variant="b")`。
- τ = 1 代表排名完全相同，0 代表無關，−1 代表完全相反。6 個方法共 15 對，每交換一對 τ 就跳 2/15 ≈ 0.13。
- τ 的 CI：對 1000 組 bootstrap 樣本逐一計算 τ（R 的第 i 次 bootstrap vs. 該 pool 的第 i 次），取百分位。

### 12.5 雜訊基準：size-matched split-half（`split_half_floor()`）

**問題：** 就算隊友類型完全不變，只是換一批，τ 也不會等於 1。那 τ 要多低才算「排名真的變了」？

**做法：**
1. k = 該 pool 的隊友數（取各方法中位數，最多 10）。
2. 從 R 的 20 個隊友中，隨機抽兩組**不重疊**、各 k 個的子集。
3. 各自算 6 個方法的分數，算兩組之間的 τ。
4. 重複 1000 次 → 得到「同類型、不同批」的 τ 分布。
5. 取**第 5 百分位**當雜訊線。**τ 低於這條線 → 排名改變超出抽樣雜訊**（`beyond_noise = True`）。

**為什麼要 size-matched：** 隊友越少，排名越不穩定。拿 2 個隊友的 pool 和 20 個隊友的 R 比是不公平的，所以雜訊線要用同樣大小的子集算。代價是 k 很小時雜訊線很低（k = 2 時只有 0.07），檢定力很差。

### 12.6 成對排名翻轉

對每對方法 (A, B)，共 15 對：
- **R_diff** = R 中 A − B（點估計）；**pool_diff** = 該 pool 中 A − B。
- **P(rank flip)** = bootstrap 中，該 pool 的 A − B 符號和 R 相反的比例。
- **顯著翻轉（significant_flip）** 必須同時滿足：
  1. R 中 A − B 的 95% CI 不含 0（R 裡兩者真的有差）；
  2. 該 pool 中 A − B 的 95% CI 也不含 0，且**方向相反**。

這是很嚴格的條件，所以「顯著翻轉」都很可信。但同一個 bootstrap 樣本被重複用在多個比較上，**沒有做多重比較校正**（見 15）。

### 12.7 行為統計：`behavior()`

對 scripted pools 的每個 bot，跨所有 ego 平均它的事件次數（放洋蔥、拿盤子、盛湯、送餐、無效移動、STAY）和 team reward → `behavior.csv`。這是 11 的 manipulation check 在全部 ego 上的版本（11 只用 FCP seed 1）。

### 12.8 圖（`results/analysis/figs/`）

| 圖 | 內容 |
|---|---|
| `{L}_heatmap.png` | 方法 × pool 的平均分數（顏色）＋各 pool 內的名次 |
| `{L}_ranks.png` | bump chart：每個方法在各 pool 的名次變化 |
| `tau_vs_noise.png` | 各 pool 的 τ（長條，紅色 = 超出雜訊）、bootstrap CI（誤差線）、雜訊線（藍色橫線） |

另有 `per_partner.py` → `per_bot.csv`：方法 × 個別 scripted bot 的分數表。

---

## 13. 完整結果

### 13.1 各 pool 的分數與 95% CI（`scores.csv`）

格式：平均 [CI 下界, CI 上界]。**粗體** = 該 pool 第 1 名。

**random1（Coordination Ring）**

| 方法 | R | S0 seed | S1 algo | S2 role | S2 soft | S3 ε | S3 SP-mid | S4 role-sw | S4 soft | SELF |
|---|---|---|---|---|---|---|---|---|---|---|
| SP | 62 [48,78] | 249 [241,258] | 224 [183,255] | 157 [82,199] | 196 [181,213] | 155 [124,178] | 161 [155,167] | 133 [107,157] | 197 [194,201] | 327 [319,336] |
| E3T | 128 [113,143] | 148 [139,158] | 219 [194,242] | **205** [138,243] | **232** [224,238] | **201** [177,219] | 176 [170,182] | **191** [182,201] | **227** [220,233] | 162 [138,183] |
| FCP | 154 [142,166] | 227 [224,230] | 244 [227,264] | 190 [142,220] | 210 [204,217] | 182 [159,200] | 203 [197,208] | 181 [174,188] | 209 [207,211] | 224 [213,233] |
| MEP | **155** [144,166] | 240 [236,244] | 241 [233,251] | 196 [148,225] | 216 [211,221] | 188 [165,207] | 202 [194,210] | 185 [177,193] | 215 [213,217] | 238 [231,246] |
| HSP | 145 [129,159] | 230 [224,236] | 235 [222,253] | 183 [110,234] | 205 [194,218] | 176 [150,194] | 175 [170,181] | 166 [155,178] | 209 [206,212] | 223 [209,242] |
| COLE | 136 [120,152] | **307** [293,316] | **268** [260,276] | 196 [137,234] | 220 [213,229] | 185 [160,203] | **205** [197,214] | 186 [178,194] | 219 [216,222] | **339** [337,340] |

**random3（Counter Circuit）**

| 方法 | R | S0 seed | S1 algo | S2 role | S2 soft | S3 ε | S3 SP-mid | S4 role-sw | S4 soft | SELF |
|---|---|---|---|---|---|---|---|---|---|---|
| SP | 21 [14,29] | 112 [74,136] | 125 [110,138] | 60 [34,107] | 109 [101,118] | 81 [61,99] | 79 [73,84] | 59 [45,73] | 111 [106,116] | 186 [180,194] |
| E3T | 77 [60,92] | 58 [40,72] | 140 [127,151] | 120 [91,148] | 147 [145,149] | **125** [110,139] | 116 [110,120] | 112 [103,121] | **148** [145,151] | 65 [48,86] |
| FCP | 89 [74,104] | 163 [159,167] | **157** [149,165] | **127** [110,150] | **148** [145,151] | 118 [101,133] | **129** [126,131] | **118** [107,129] | 146 [143,148] | 160 [152,170] |
| MEP | **92** [79,103] | 147 [141,152] | 138 [127,148] | 123 [104,147] | 145 [142,148] | 120 [107,130] | 118 [113,121] | 117 [110,125] | 142 [139,145] | 149 [132,161] |
| HSP | 87 [72,102] | 123 [119,127] | 137 [129,145] | 108 [77,137] | 136 [134,138] | 108 [92,121] | 101 [99,103] | 102 [93,111] | 135 [131,139] | 122 [115,128] |
| COLE | 75 [62,88] | **188** [184,192] | 145 [132,157] | 113 [99,135] | 134 [129,139] | 104 [83,121] | 126 [123,130] | 105 [95,115] | 134 [132,137] | **248** [220,276] |

**unident_s（Asymmetric Advantages）**

| 方法 | R | S0 seed | S1 algo | S2 role | S2 soft | S3 ε | S3 SP-mid | S4 role-sw | S4 soft | SELF |
|---|---|---|---|---|---|---|---|---|---|---|
| SP | 180 [124,239] | 427 [380,460] | **440** [419,459] | 215 [168,258] | 265 [254,280] | 202 [159,235] | 350 [341,357] | 191 [174,207] | 264 [254,273] | **490** [478,499] |
| E3T | 276 [236,313] | 392 [389,395] | 399 [391,408] | 297 [253,329] | **309** [296,322] | **286** [268,302] | 340 [335,344] | 290 [270,309] | **308** [300,316] | 396 [389,403] |
| FCP | 304 [256,347] | 391 [388,393] | 427 [409,447] | 322 [275,389] | 307 [298,317] | 273 [251,291] | **369** [363,375] | 322 [305,336] | 305 [296,314] | 385 [377,392] |
| MEP | **305** [255,349] | 409 [404,414] | 430 [412,450] | **323** [284,380] | 307 [299,315] | 272 [252,290] | 369 [363,376] | 324 [311,335] | 306 [298,315] | 413 [405,420] |
| HSP | 290 [238,340] | 441 [431,450] | 434 [417,451] | 321 [296,356] | 304 [293,318] | 259 [236,282] | 362 [353,371] | **325** [314,336] | 303 [295,312] | 447 [429,466] |
| COLE | 253 [214,290] | **480** [479,480] | 428 [415,440] | 291 [277,303] | 295 [283,313] | 252 [227,272] | 363 [356,369] | 293 [278,306] | 294 [285,302] | 480 [480,481] |

（四捨五入後同分時，粗體依未四捨五入的值。完整數字見 `scores.csv`。）

**讀表要點：**
- S2 role 的 CI 特別寬（例如 random1 HSP [110, 234]），因為它的 3 個隊友彼此差異極大（只放洋蔥 vs. 只送餐）。
- S0 和 SELF 的 CI 很窄，因為隊友都是同家族、表現很一致。

### 13.2 排名總表（主分析的 pool）

| 方法 | R | S0 | S1 | S2 role | S3 ε | S3 SP-mid | S4 role-sw |
|---|---|---|---|---|---|---|---|
| **random1** | | | | | | | |
| SP | 6 | 2 | 5 | 6 | 6 | 6 | 6 |
| E3T | 5 | 6 | 6 | **1** | **1** | 4 | **1** |
| FCP | 2 | 5 | 2 | 4 | 4 | 2 | 4 |
| MEP | **1** | 3 | 3 | 3 | 2 | 3 | 3 |
| HSP | 3 | 4 | 4 | 5 | 5 | 5 | 5 |
| COLE | 4 | **1** | **1** | 2 | 3 | **1** | 2 |
| **random3** | | | | | | | |
| SP | 6 | 5 | 6 | 6 | 6 | 6 | 6 |
| E3T | 4 | 6 | 3 | 3 | **1** | 4 | 3 |
| FCP | 2 | 2 | **1** | **1** | 3 | **1** | **1** |
| MEP | **1** | 3 | 4 | 2 | 2 | 3 | 2 |
| HSP | 3 | 4 | 5 | 5 | 4 | 5 | 5 |
| COLE | 5 | **1** | 2 | 4 | 5 | 2 | 4 |
| **unident_s** | | | | | | | |
| SP | 6 | 3 | **1** | 6 | 6 | 5 | 6 |
| E3T | 4 | 5 | 6 | 4 | **1** | 6 | 5 |
| FCP | 2 | 6 | 5 | 2 | 2 | **1** | 3 |
| MEP | **1** | 4 | 3 | **1** | 3 | 2 | 2 |
| HSP | 3 | 2 | 2 | 3 | 4 | 4 | **1** |
| COLE | 5 | **1** | 4 | 5 | 5 | 3 | 4 |

### 13.3 Kendall τ-b vs. R（`tau.csv`，含附錄 pools）

| Layout | Pool | 隊友數 | τ | τ 95% CI | 雜訊線（p5） | 雜訊中位數 | 超出雜訊？ |
|---|---|---|---|---|---|---|---|
| random1 | S0 seed | 5* | −0.07 | [−0.33, 0.07] | 0.33 | 0.73 | ✅ |
| random1 | S1 algo | 10 | 0.33 | [−0.20, 0.60] | 0.60 | 0.87 | ✅ |
| random1 | S2 role | 3 | 0.07 | [−0.33, 0.60] | 0.20 | 0.60 | ✅ |
| random1 | S2 soft | 3 | 0.07 | [−0.20, 0.20] | 0.33 | 0.60 | ✅ |
| random1 | S3 ε | 3 | 0.20 | [−0.07, 0.33] | 0.20 | 0.60 | ✗（剛好在線上） |
| random1 | S3 SP-mid | 5 | 0.33 | [0.20, 0.73] | 0.33 | 0.73 | ✗（剛好在線上） |
| random1 | S4 role-sw | 2 | 0.07 | [−0.07, 0.33] | 0.07 | 0.47 | ✗（剛好在線上） |
| random1 | S4 soft | 2 | 0.00 | [−0.20, 0.20] | 0.07 | 0.47 | ✅ |
| random1 | SELF | 5* | 0.07 | [−0.33, 0.07] | 0.33 | 0.73 | ✅ |
| random3 | S0 seed | 5* | 0.20 | [−0.20, 0.47] | 0.33 | 0.60 | ✅ |
| random3 | S1 algo | 10 | 0.20 | [−0.07, 0.73] | 0.47 | 0.60 | ✅ |
| random3 | S2 role | 3 | 0.60 | [0.20, 0.73] | 0.20 | 0.60 | ✗ |
| random3 | S2 soft | 3 | 0.60 | [0.20, 0.73] | 0.20 | 0.60 | ✗ |
| random3 | S3 ε | 3 | 0.60 | [0.20, 0.60] | 0.20 | 0.60 | ✗ |
| random3 | S3 SP-mid | 5 | 0.33 | [−0.07, 0.60] | 0.20 | 0.60 | ✗ |
| random3 | S4 role-sw | 2 | 0.60 | [0.33, 0.87] | 0.07 | 0.47 | ✗ |
| random3 | S4 soft | 2 | 0.47 | [0.07, 0.60] | 0.07 | 0.47 | ✗ |
| random3 | SELF | 5* | −0.20 | [−0.47, 0.07] | 0.33 | 0.60 | ✅ |
| unident_s | S0 seed | 5* | −0.33 | [−0.60, 0.07] | 0.60 | 0.87 | ✅ |
| unident_s | S1 algo | 10 | −0.20 | [−0.55, 0.47] | 0.73 | 0.87 | ✅ |
| unident_s | S2 role | 3 | 1.00 | [0.20, 1.00] | 0.33 | 0.73 | ✗ |
| unident_s | S2 soft | 3 | 0.47 | [0.20, 0.87] | 0.33 | 0.73 | ✗ |
| unident_s | S3 ε | 3 | 0.47 | [0.33, 0.73] | 0.33 | 0.73 | ✗ |
| unident_s | S3 SP-mid | 5 | 0.55 | [0.33, 0.73] | 0.60 | 0.87 | ✅ |
| unident_s | S4 role-sw | 2 | 0.60 | [0.47, 1.00] | 0.20 | 0.65 | ✗ |
| unident_s | S4 soft | 2 | 0.60 | [0.20, 0.87] | 0.20 | 0.73 | ✗ |
| unident_s | SELF | 5* | −0.60 | [−0.87, −0.47] | 0.47 | 0.87 | ✅ |

\* S0 / SELF 的「隊友數」欄是 `cells()` 中每個方法的 partner_id 數（5 個 seed 的 id），實際上每個 ego 只面對 4 個（S0）或 1 個（SELF）。這會讓雜訊線用 k = 5 算，詳見 15。

**判讀規則：** `beyond_noise` 的條件是 τ **嚴格小於**雜訊線。所以 τ 剛好等於雜訊線時判定為 ✗。6 個方法的 τ 是離散值（每格 0.13），剛好等於的情況不少。

### 13.4 顯著排名翻轉完整列表（`flips.csv`）

格式：A vs B：R 中 A−B → 該 pool 中 A−B。所有顯著翻轉的 P(rank flip) 都是 1.00。

**主分析 pools：**

| Layout | Pool | 翻轉 |
|---|---|---|
| random1 | S0 seed（6） | SP vs E3T −66 → +101；SP vs FCP −92 → +23；SP vs MEP −93 → +10；SP vs HSP −83 → +19；FCP vs COLE +18 → −80；MEP vs COLE +19 → −68 |
| random1 | S1 algo（2） | FCP vs COLE +18 → −24；MEP vs COLE +19 → −27 |
| random1 | S3 ε（2） | **E3T vs FCP −26 → +20**；E3T vs MEP −27 → +14 |
| random1 | S3 SP-mid（1） | MEP vs COLE +19 → −4 |
| random1 | S4 role-sw（3） | E3T vs FCP −26 → +10；E3T vs MEP −27 → +6；FCP vs COLE +18 → −5 |
| random3 | S0 seed（4） | SP vs E3T −56 → +54；FCP vs COLE +14 → −25；MEP vs COLE +17 → −41；HSP vs COLE +12 → −65 |
| random3 | S3 ε（1） | **E3T vs FCP −13 → +7** |
| random3 | S3 SP-mid（2） | MEP vs COLE +17 → −9；HSP vs COLE +12 → −25 |
| unident_s | S0 seed（6） | E3T vs COLE +22 → −88；FCP vs HSP +13 → −50；FCP vs COLE +50 → −89；MEP vs HSP +15 → −31；MEP vs COLE +52 → −70；HSP vs COLE +37 → −39 |
| unident_s | S1 algo（2） | SP vs E3T −96 → +41；E3T vs COLE +22 → −29 |
| unident_s | S3 ε（2） | **E3T vs FCP −28 → +14**；E3T vs MEP −29 → +14 |
| unident_s | S3 SP-mid（2） | SP vs E3T −96 → +10；E3T vs COLE +22 → −23 |

S2 role 在三個 layout 都是 0 個；S1 在 random3、S4 role-switch 在 random3 / unident_s 也都是 0 個。

**附錄 pools（soft bots）：**
- random1 S2 soft（4）：E3T > FCP、E3T > MEP、COLE > FCP、COLE > MEP。
- random1 S4 soft（4）：同上 4 對。
- random3 S4 soft（1）：E3T > MEP。
- unident_s：0。

注意：soft bots 雖然沒有改變分工，但仍和 R 是完全不同的隊友類型（scripted、動作「乾淨」），所以一樣會出現翻轉。這代表 **R → scripted 本身就是一種 shift**，和分工無關。

**三張圖都出現的翻轉（最可信的結論）：**
- **S3 ε：E3T > FCP**（R 中 FCP 領先 13–28 分）。
- **S0：COLE > FCP、COLE > MEP**。

### 13.5 方法 × 個別 bot（`per_bot.csv`）

| Layout | 方法 | 只放洋蔥 | p0.9 | p0.5 | p0.1 | 只送餐 | ε0.1 | ε0.2 | ε0.4 | 洋蔥→送餐 | 送餐→洋蔥 | soft 0.1→0.9 | soft 0.9→0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random1 | SP | 198 | 214 | 192 | 180 | 82 | 179 | 162 | 123 | 155 | 111 | 198 | 196 |
| random1 | E3T | 242 | 236 | 235 | 224 | 137 | 219 | 208 | 176 | 198 | 184 | 223 | 230 |
| random1 | FCP | 220 | 217 | 209 | 203 | 141 | 200 | 187 | 158 | 187 | 175 | 208 | 209 |
| random1 | MEP | 225 | 222 | 215 | 210 | 147 | 207 | 191 | 165 | 192 | 179 | 215 | 215 |
| random1 | HSP | 234 | 218 | 204 | 193 | 110 | 194 | 183 | 149 | 176 | 157 | 210 | 208 |
| random1 | COLE | 235 | 229 | 218 | 212 | 136 | 203 | 192 | 159 | 193 | 179 | 218 | 220 |
| random3 | SP | 36 | 101 | 108 | 118 | 36 | 99 | 85 | 60 | 71 | 48 | 108 | 113 |
| random3 | E3T | 120 | 147 | 149 | 146 | 91 | 140 | 126 | 108 | 119 | 105 | 147 | 150 |
| random3 | FCP | 122 | 145 | 150 | 149 | 110 | 134 | 120 | 100 | 128 | 108 | 144 | 147 |
| random3 | MEP | 118 | 142 | 147 | 147 | 104 | 130 | 125 | 105 | 123 | 112 | 141 | 144 |
| random3 | HSP | 110 | 136 | 137 | 136 | 76 | 122 | 112 | 91 | 110 | 95 | 133 | 138 |
| random3 | COLE | 102 | 128 | 135 | 139 | 101 | 122 | 108 | 81 | 113 | 97 | 134 | 135 |
| unident_s | SP | 167 | 260 | 258 | 277 | 221 | 239 | 210 | 156 | 204 | 178 | 262 | 266 |
| unident_s | E3T | 328 | 322 | 310 | 296 | 252 | 302 | 291 | 266 | 303 | 276 | 306 | 310 |
| unident_s | FCP | 389 | 308 | 302 | 312 | 275 | 291 | 278 | 249 | 331 | 312 | 302 | 308 |
| unident_s | MEP | 380 | 308 | 303 | 309 | 286 | 289 | 278 | 251 | 331 | 317 | 307 | 306 |
| unident_s | HSP | 355 | 296 | 299 | 317 | 308 | 283 | 260 | 234 | 327 | 323 | 303 | 304 |
| unident_s | COLE | 298 | 285 | 290 | 311 | 286 | 271 | 259 | 225 | 299 | 287 | 293 | 294 |

**E3T − FCP 隨 ε 的變化**（ε = 0 就是 `bot_p0.5`）：

| Layout | R | ε = 0 | 0.1 | 0.2 | 0.4 |
|---|---|---|---|---|---|
| random1 | −26 | +26 | +19 | +21 | +18 |
| random3 | −13 | −1 | +6 | +6 | +8 |
| unident_s | −28 | +8 | +11 | +13 | +17 |

**Bot 的實際行為（`behavior.csv`，跨全部 ego 平均，每局次數）：**

| Layout | Bot | 放洋蔥 | 拿盤子 | 送餐 | 無效移動 | STAY | 平均 team reward |
|---|---|---|---|---|---|---|---|
| random1 | 只放洋蔥 | 26.5 | 0.0 | 0.0 | 5.3 | 0 | 226 |
| random1 | p0.5（平衡） | 22.1 | 2.9 | 2.1 | 9.4 | 0 | 212 |
| random1 | 只送餐 | 0.0 | 5.2 | 6.2 | 17.6 | 0 | 126 |
| random1 | ε0.1 / 0.2 / 0.4 | 20.6 / 18.7 / 13.3 | 2.2 / 1.6 / 0.8 | 1.5 / 1.0 / 0.4 | 14.9 / 20.0 / 30.7 | 6.6 / 13.1 / 27.0 | 200 / 187 / 155 |
| random3 | 只放洋蔥 | 15.0 | 0.0 | 0.0 | 3.4 | 0 | 102 |
| random3 | p0.5（平衡） | 15.7 | 2.4 | 2.8 | 4.9 | 0 | 138 |
| random3 | 只送餐 | 0.0 | 0.8 | 3.2 | 8.6 | 0 | 86 |
| random3 | ε0.1 / 0.2 / 0.4 | 13.6 / 11.6 / 7.7 | 2.0 / 1.6 / 0.9 | 2.1 / 1.4 / 0.6 | 10.7 / 15.9 / 23.6 | 6.9 / 13.3 / 26.7 | 125 / 113 / 91 |
| unident_s | 只放洋蔥 | 38.1 | 0.0 | 0.0 | 9.3 | 0 | 320 |
| unident_s | p0.5（平衡） | 18.4 | 7.5 | 10.2 | 18.9 | 0 | 294 |
| unident_s | 只送餐 | 0.0 | 9.8 | 12.4 | 20.5 | 0 | 271 |
| unident_s | ε0.1 / 0.2 / 0.4 | 16.2 / 13.9 / 10.0 | 6.7 / 6.0 / 4.1 | 9.1 / 7.8 / 5.0 | 23.5 / 27.7 / 34.3 | 6.7 / 13.3 / 26.6 | 279 / 263 / 230 |

STAY ≈ 400 × ε ÷ 6（內部 bot 本身從不 STAY），符合「從 6 個動作均勻抽」的設計（例如 ε = 0.4 → 400 × 0.4 / 6 ≈ 26.7）。

### 13.6 其他觀察

- **R 隊友之間難度差很多：** 同一個 layout 中，最好配合和最難配合的 R 隊友，平均分數分別是 random1 84 / 186、random3 24 / 118、unident_s 35 / 431。
- **Seed 間差異：** R 上同一方法 5 個 seed 的範圍，例如 random3 MEP 67–105、COLE 56–85。這說明為什麼排名要以「方法」為單位。
- **位置效應：** R 上 ego 在 player 0 / player 1 的平均：random1 128 / 131、random3 74 / 74、**unident_s 275 / 261**。不對稱 layout 必須兩個位置都跑。
- **SP 在 S0 很高（random1 249）：** random1 的 SP 不同 seed 之間其實相當相容，但和 R 配合很差（62）。這說明「cross-play 好」和「對 R 好」是兩回事。
- **R 比 scripted bots 難配合：** 在 random1 和 random3，幾乎所有方法對 scripted bots 的分數都高於 R（例如 random3 FCP：R 89，S2 role 127）。

---

## 14. 解讀

1. **R 的排名很穩，但只代表「一類」陌生隊友。** 三個 layout 在 R 上的排名幾乎相同（MEP ≈ FCP > HSP > COLE/E3T > SP）。R 是 HSP stage-1 的 biased RL agents：有偏好，但動作「乾淨」。換成其他類型的隊友，排名就換了。

2. **Capability shift（S3 ε）的效果最一致：E3T > FCP，三個 layout 都顯著。**
   - 機制解釋：E3T 訓練時的隊友是「自己的策略 + 隨機策略」的混合，等於一直在和會亂動的隊友練習，對應的正是 S3 的 shift。FCP / MEP 的訓練隊友都是 SP 類的 RL agents，沒看過會隨機失誤的隊友。
   - 劑量反應：在 random3 和 unident_s，ε 越大，E3T 領先越多（random3 −1 → +8；unident_s +8 → +17）。random1 則是對所有 scripted bot E3T 都領先。
   - 這是「訓練隊友分布 vs. 測試隊友分布是否對得上」的具體例子。

3. **Convention shift（S2 role）影響分數，但不影響排名。** 「只送餐」bot 讓所有方法都大幅掉分，但掉的幅度相近，所以沒有顯著翻轉。例外是 HSP 在只送餐 bot 上掉得特別多（random3：HSP 76 vs. FCP 110）。這和 proposal H1「capability > convention」的預測一致。但要注意，S2 只有 3 個隊友，檢定力有限（見 15）。

4. **S0（換 seed）測的是「家族內相容性」，不是一般的合作能力。** COLE 的 seed 之間極度相容（unident_s 480，幾乎等於 self-play），所以在 S0 排第 1。但這個 pool 對每個方法是不同的考卷，不能直接和 R 的排名比。

5. **R → scripted 本身就是一個大 shift。** 即使是沒有改變分工的 soft bots，也會讓 E3T、COLE 的名次上升（13.4 附錄）。所以「scripted 隊友 vs. RL 隊友」本身可能就是一個值得獨立定義的軸。

6. **方法學發現：** ZSC-Eval 的 `Noisy_Agent` 的偏好參數 p 在兩張圖上幾乎無效。沒有 manipulation check 的話，會得出錯誤的「convention 不影響排名」結論。

---

## 15. 實作上的已知問題與注意事項

| # | 問題 | 影響 | 建議 |
|---|---|---|---|
| 1 | **Scripted pools 太小**（2–3 個隊友） | 雜訊線很低（k = 2 時 0.07），τ 的檢定幾乎沒有力量；「沒超出雜訊」≠「排名穩定」 | 每個 shift 做 6–8 個強度等級 |
| 2 | **S0 / SELF 的 k 被高估**：`cells()` 用 partner_id 分組，S0 每個方法有 5 個 id，但每個 ego 只面對其中 4 個；SELF 每個 ego 只有 1 個 | 雜訊線用 k = 5 計算；k 越大雜訊線越高，所以判定會偏寬鬆（比較容易判定「超出雜訊」） | S0 / SELF 主要當描述性結果；下一版改以 ego 實際面對的隊友數計算 |
| 3 | **Bootstrap 沒有 seed 層級**：seed 的變異被併在「局」裡一起抽 | 方法分數的 CI 可能略窄（seed 間差異不小，見 13.6） | 下一版改成 隊友 → seed → 局 三層 |
| 4 | **沒有多重比較校正**：15 對 × 8 pools × 3 layouts | 單一 layout 的單一翻轉可能是偶然 | 結論只強調三個 layout 都出現的模式 |
| 5 | **τ 剛好等於雜訊線時判定為「未超出」**（嚴格小於） | 有幾格（random1 S3 ε、SP-mid、S4 role-sw）剛好在線上 | 報告時說明；也可改報 P(τ_null ≤ τ_obs) 當連續 p 值 |
| 6 | **Manipulation check 只用一個 ego（FCP s1）、bot 固定在 player 1、6 局** | 檢查的樣本小；但 `behavior.csv`（全部 ego）的結論相同 | 可接受 |
| 7 | **所有 scripted bots 來自同一個實作** | 結論可能部分是 ZSC-Eval script_agent 的特性 | 換一種 bot 實作驗證 |
| 8 | **部分 pool 對特定方法不算 unseen**：R ↔ HSP、SP-mid ↔ FCP | 排名有偏 | 報告時標註；考慮對這兩個方法另外報告 |
| 9 | **S0 / S1 是 ego-dependent pool** | 不是同一份考卷 | 和負責 framework 的組員討論處理方式 |
| 10 | **SafeAgent 在失敗步用隨機動作** | 21 / 864 萬步，可忽略 | — |
| 11 | **Noisy_Agent 的 p 只能 0.1 / 0.9**（原始 class 在 0 / 1 時除以 0） | soft 版本本來就沒用在主分析 | — |
| 12 | **只有 6 個方法** | τ 很粗（每格 0.13） | 補 TrajeDi（random0）或其他方法 |

---

## 16. 和原計畫的差異紀錄

| 原計畫（plan / proposal） | 實際 | 原因 |
|---|---|---|
| 7 個方法（含 TrajeDi） | 6 個 | HF 上 TrajeDi 只有 random0 |
| 2 個 layouts（random1、random3），時間夠再加 unident_s | 3 個 | 前兩個跑完時間仍夠 |
| S2 = Noisy_Agent p ∈ {0, 0.5, 1} | 主分析改用硬性分工 bot；soft 版 p ∈ {0.1, 0.5, 0.9} 放附錄 | p = 0 / 1 除以 0；manipulation check 顯示 p 幾乎無效 |
| S4 = 第 200 步把 p 從 0 換到 1 | 主分析改成硬性分工切換；soft 版放附錄 | 同上 |
| 每個 layout 約 2.5 萬局、1 小時內 | 每個 layout 31,200 局、約 1 小時 | 多了 S2 role / S4 role 兩個 pool |
| `run_eval.py`、`partners.py` | `harness.py` + `run.py`、`pools.py` | 只是檔名不同 |
| 分析 code 先用假資料測 | 先用 go/no-go 的小規模真實資料測 | 真實資料比假資料更早可用 |

---

## 17. 下一步

依優先順序：

1. **S2–S4 強度曲線（RQ2 的主體）**
   - ε ∈ {0, 0.1, …, 0.6}；多種分工組合（例如 onion-only 比例 0%–100%，用不帶 override 的 bot 實作）；切換時間點 100 / 200 / 300 步。
   - 每個 shift 6–8 個隊友，畫「shift 強度 → E3T−FCP 差距 / τ」曲線。
   - 成本：每個 layout 約 1–2 小時 CPU。
2. **統計修正**：bootstrap 加入 seed 層級；修正 S0 / SELF 的 k；報連續的 noise p 值。
3. **S5 BC-human + RQ3**：用 Overcooked-AI 人類資料訓練 BC，或找現成的 BC checkpoint；找每個 layout 的真人排名。
4. **和負責 framework 的組員凍結 protocol**：ego-dependent pools 的處理方式、每個 pool 的 manipulation check、主要統計量（建議 P(rank flip) + 跨 layout 一致性，τ 為輔）。
5. （可選）random0 補 TrajeDi。

---

## 附錄 A：檔案清單與重跑指令

```
experiments/
├── REPORT.md              # 精簡版報告
├── REPORT_DETAILED.md     # 本文件
├── harness.py             # 環境、policy 載入、scripted bots（Epsilon / Switch / Safe）、run_pair
├── pools.py               # ego checkpoint 路徑、52 個隊友的定義
├── run.py                 # 平行、可續跑的 sweep
├── compare_official.py    # go/no-go
├── validate_bots.py       # manipulation check
├── analyze.py             # 分數、bootstrap、τ、雜訊線、翻轉、行為、圖
├── per_partner.py         # 方法 × 個別 bot
├── results/
│   ├── pilot_v1.csv       # 原始資料（93,600 列，每局一列）
│   ├── gonogo.csv         # go/no-go 小規模測試
│   ├── run_log*.txt       # sweep log（含 SCRIPT_FAIL_STEPS）
│   └── analysis/
│       ├── scores.csv  ranks.csv  tau.csv  flips.csv  behavior.csv  per_bot.csv
│       ├── bot_validation.csv / .txt   gonogo.txt   summary.txt
│       └── figs/  {random1,random3,unident_s}_{heatmap,ranks}.png  tau_vs_noise.png
└── external/
    ├── ZSC-Eval/          # repo（pip install -e --no-deps）
    └── policy_pool/       # 下載的 checkpoints（約 630 MB）
```

```bash
conda activate zsceval
cd RL/final/experiments

# 0. smoke test（FCP vs 一個 bias agent、一個 bot）
python harness.py

# 1. go/no-go：只跑 R pool
python run.py --layouts random1 random3 unident_s --pools R --out results/pilot_v1.csv
python compare_official.py results/pilot_v1.csv

# 2. 完整 sweep（可隨時中斷，重跑同一指令會續跑）
python run.py --layouts random1 random3 unident_s --episodes 10 --out results/pilot_v1.csv --workers 15

# 3. manipulation check
python validate_bots.py

# 4. 分析與圖
python analyze.py results/pilot_v1.csv results/analysis
python per_partner.py results/pilot_v1.csv
```

**要新增一種隊友：**
1. 在 `harness.py` 的 `SCRIPTED` 加一個 factory（會自動被 SafeAgent 包住並註冊）。
2. 在 `pools.py` 的 `partner_pools()` 加入對應的 pool。
3. `run.py --pools <新 pool>` 只補跑新的部分。
4. 如果要改變分組，修改 `analyze.py` 的 `POOL_ORDER`、`POOL_LABEL`、`regroup()`。

---

## 附錄 B：`pilot_v1.csv` 欄位說明

| 欄位 | 說明 |
|---|---|
| `layout` | random1 / random3 / unident_s |
| `ego_method`, `ego_seed` | 被評估的方法與 seed（1–5） |
| `pool` | 跑實驗時的 pool 名稱（分析時會 regroup，見 6.1） |
| `partner_id` | 隊友名稱（例如 `bias3_mid`、`fcp2`、`deliver_soup`） |
| `ego_pos` | ego 控制的位置（0 / 1） |
| `episode` | 該 job 內第幾局（0–9） |
| `reward` | 該局 team sparse reward（20 × 送出湯數） |
| `ego_*` / `partner_*` | 兩人各自的 17 項事件次數：`put_onion_on_X`、`put_dish_on_X`、`put_soup_on_X`、`pickup_onion_from_X`、`pickup_onion_from_O`、`pickup_dish_from_X`、`pickup_dish_from_D`、`pickup_soup_from_X`、`USEFUL_DISH_PICKUP`、`SOUP_PICKUP`、`PLACEMENT_IN_POT`、`delivery`、`STAY`、`MOVEMENT`、`IDLE_MOVEMENT`、`IDLE_INTERACT_X`、`IDLE_INTERACT_EMPTY`（X = 檯面、O = 洋蔥箱、D = 盤子箱） |

---

## 附錄 C：名詞表

| 名詞 | 意思 |
|---|---|
| ZSC（Zero-Shot Coordination） | 訓練時不知道隊友是誰，測試時直接和沒見過的隊友合作 |
| AHT（Ad-Hoc Teamwork） | 和臨時組成、沒有事先協調的隊友合作；比 ZSC 更廣 |
| Ego agent | 被評估的 agent |
| Partner pool | 一組用來測試 ego 的隊友 |
| Cross-play | 兩個不同訓練 run 的 agent 配對 |
| Manipulation check | 確認實驗操弄（例如改 p）真的造成了預期的行為改變 |
| Hierarchical bootstrap | 多層重抽樣（先抽隊友、再抽局），反映多層的變異來源 |
| Paired bootstrap | 所有方法用同一組抽樣結果，比較差異時較精準 |
| Kendall's τ-b | 兩個排名之間的一致程度（−1 到 1），b 版本會處理同分 |
| Noise floor（雜訊線） | 「同類隊友、只是換一批」時 τ 的第 5 百分位 |
| Significant flip | R 和新 pool 中兩方法差距的 95% CI 都不含 0，且方向相反 |
