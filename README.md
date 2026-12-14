# RL Final Project — Group 15: Overcooked ZSC / AHT Evaluation Audit

- **Spec：** [RL Final Project Spec (Notion)](https://app.notion.com/p/RL-FInal-Project-Spec-4355383f6c798030a9e4ec2991048b8c?source=copy_link)
- **Coding Agent 硬性規則：** [`AGENTS.md`](AGENTS.md)
- **Deadlines：** 期末簡報 `2026-12-24` · 書面報告與程式碼 `2026-12-30`

---

## 1. Project Objectives & Success Criteria

- **Research Question：** 在 Overcooked ZSC / Ad-hoc Teamwork 情境中，各演算法的排名是否取決於「unseen partner」的定義方式？
- **Objective：** 針對既有靜態評估基準（如 ZSC-Eval 的 `R`）缺失的真人協作特性，設計並驗證貼近真人行為的 **non-stationary partner pool**，使自動化評估排名更準確地對齊真實人機協作，並指出哪種隊友變化會讓特定演算法吃虧。
- **三項必要條件（Success Criteria）：**
  1. **(a) Human Presence：** 證明真人確實具有該協作特性（non-stationarity / role fluidity）。
  2. **(b) Baseline Gap：** 證明既有評估隊友池 `R` 缺乏該特性。
  3. **(c) *iff* Validity：** 證明「合作得分高 $\iff$ 受測 Ego Agent 真的具備該適應能力」。

---

## 2. Environments, Ego Agents & Datasets

- **Environments（3 Layouts，400 steps / episode）：** `random1` (Coordination Ring)、`random3` (Counter Circuit)、`unident_s` (Asymmetric Advantages)。
- **Evaluated Ego Agents（直接載入 Pretrained Checkpoints，不重訓；seed 1–5 × 3 地圖）：**
  `SP`、`E3T`、`FCP`、`MEP`、`HSP`、`TrajeDi`、`COLE`
  *(註：目前 `experiments/pools.py` 預設接了不含 `TrajeDi` 的 6 個方法；執行正式排名實驗前需統一確認是否補接 `TrajeDi`。)*
- **Datasets & Checkpoints：**
  - **Ego Checkpoints：** [Leoxxxxh/ZSC-Eval-policy_pool (5ebb1c6)](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/5ebb1c63d4159fd98fe87f131a776291114df494)
  - **Human Data：** [HumanCompatibleAI/human_aware_rl](https://github.com/HumanCompatibleAI/human_aware_rl)（已附於 `experiments/data/hh2019.csv.gz`，**禁止載入 `.pkl`**）

---

## 3. Partner Pool Design

核心新設計的隊友池精簡為兩個面向：**S2（合併原 S2 + S4）** 與 **S3**；其餘（`R`、`S5`）為對照基準或人機對齊參考。

### 3.1 Core Designed Partner Pools（核心設計：S2、S3）

| Pool | 機制與設計 | 目前狀態 |
|---|---|---|
| **S2（合併 S2 + S4）— Stochastic** | `BiasSwitchPolicy`：以 `R` 成員為基礎，每步以機率 $h$ 隨機切換角色 | 🟡 已初校準（`random1` $h=0.04$、`random3`/`unident_s` $h=0.08$）；待改 `random1` 洋蔥／送餐非對稱 $h$ |
| **S2（合併 S2 + S4）— Reactive** | 觀察 Ego 行為後觸發角色切換（與隨機版比較，兩者皆納入 S2 子元件） | ⛔ 待實作 |
| **S3（Capability Shift）** | 模擬隊友能力落差／熟練度變化（組員負責，對齊真人規格待補） | 🟡 已完成 Pilot（見 `experiments/REPORT.md`） |

### 3.2 Baseline & Alignment Reference Pools（對照基準，非新設計池）

| Pool | 角色定位 | 目前狀態 |
|---|---|---|
| `R`（ZSC-Eval Official） | 既有靜態評估基準（20 個 bias agents） | ✅ 已分析：`SR`、`SI`、`dwell` 與真人差約 2 倍（6/18 及格） |
| `S5`（BC Human Proxy） | 以真人資料訓練的 Behavior Cloning 代理，作為驗證排名對齊真人的參考目標 | ⛔ 待實作 |

---

## 4. Evaluation Metrics & Acceptance Criteria

### 4.1 Partner Realism Validation（「像人」驗收標準）

以**單一玩家、單局 400 步**計算行為指標：
- **Calibration（僅用於調參，配陪玩 AI `seed 1–2`）：** `SR`（每 50 步主要分工切換率）。
- **Validation（用於驗證，配陪玩 AI `seed 3–4`）：**
  - 核心分工：`SI`（0 = 兩邊各半，1 = 只做一邊）、`dwell`（連續做同一邊幾件事才換）。
  - 互動／產出／動作：`react`、`sw_same`、`sw_diff`、`soups`、`idle`、`interact`。
- **Noise Ceiling 與門檻：** 真人資料隨機 split-half 500 次，取 Wasserstein 距離的 95th percentile（$p_{95}$），定義 $\text{ratio} = d(\text{partner}, \text{human}) / p_{95} \le 1$ 視為及格。

### 4.2 Ego Ranking & *iff* Evaluation（通過驗證後執行）

- **Human-Alignment 排名對齊（Kendall's $\tau$，核心指標）：** 比較新隊友池與 `S5`（BC Human Proxy）對各 Ego 演算法排名的 **Kendall's $\tau$**（輔以 Spearman's $\rho$），驗證是否比 `R` 更貼近真實人機協作。
- **Rank Shift vs. `R`：** 計算各方法 × 5 seeds × 3 layouts 在新隊友池與 `R` 之間的 **Kendall's $\tau$** 與 **Bootstrap 95% CI**（`analyze.py` 已有實作）。
- **Sub-component 掉分拆解：** 逐一拆解各子元件的得分與分數保留率（Retention），指出哪種變化讓特定演算法吃虧。
- ***iff* Validity 驗證：** 證明新隊友池下高合作分數確實對應真正的適應能力（待設計與執行）。

---

## 5. Current Results Summary（12/13）

詳見 `docs/plan/S2_REPORT_1213.md`。

- **(a) 真人行為特徵：** 平均每 52–90 步切換一次角色（每步約 1–2% 機率），洋蔥邊停留時間約為送餐邊的 2 倍。
- **(b) `R` 與固定切換的不足**（三張圖平均 ratio，$\le 1$ 及格）：

| 測試隊友 | SR | SI | dwell | soups | 18 格及格 | 核心 SI + dwell（6 格） |
|---|---:|---:|---:|---:|---:|---:|
| **S2-Stochastic (`BiasSwitchPolicy`)** | — (`random1` 1.34) | ≤ 1 | ≤ 1 | — | **12 / 18** | **6 / 6** |
| `R`（ZSC-Eval Official） | 1.96 | 2.02 | 2.23 | 1.19 | 6 / 18 | 0 / 6 |
| 固定在第 200 步換一次 | 2.30 | 0.86–1.15 | 2.74 | 1.96 | 1–3 / 18 | 1–2 / 6 |

- **隊友變化對分數的影響：** 在 `unident_s`，隨隊友切換速度提高，陪玩 AI 平均團隊分數由 `279` 降至 `230`（`-18%`；僅為陪玩 AI 平均，非正式排名）。
- **目前主要缺口：** `random1` 的 `SR` 未過（ratio `1.34`），主因是 `R` 在 `random1` 缺乏足夠能力的送餐專職成員。

---

## 6. Open Decisions（待助教確認與我方建議方案）

| # | 待確認問題 | 我方建議方案 | 核心理由 |
|---|---|---|---|
| 1 | `idle`、`interact` 是否改為只計算有動作的步數（`interact / (1 - idle)`）？ | **改用 `interact / (1 - idle)`**（原始 `idle` 僅留紀錄） | 剝離人類鍵盤反應／發呆時間，避免為模仿 `idle` 而刻意變慢，混淆 S2 與 S3。 |
| 2 | `soups` 是否保留在像人驗證中？（AI 產出通常必然高於真人） | **移出及格門檻，改為 Sanity Check** | `soups` 受手速與陪玩 AI 影響大，只用來確認切換未導致卡死（`soups ≈ 0`）。 |
| 3 | `react`、`sw_same`、`sw_diff` 是否僅作描述性指標？（無法區分誰在配合誰） | **改為描述性／診斷指標** | 受陪玩 AI 配合意願混淆；不當否決門檻，用於對比 S2-Stochastic vs. S2-Reactive。 |
| 4 | 最終及格標準：需 18/18 全數通過，或核心指標全過且其餘多數通過？ | **採分層門檻：核心 3 指標（`SR`、`SI`、`dwell`）跨 3 圖 9/9 全過**，其餘作診斷參考 | 核心三項直接定義 S2 本質；避免硬追 18/18 對驗證集過度調參，保留時間做正式排名與 *iff* 驗證。 |

---

## 7. Constraints & Ruled-Out Approaches

### 硬性規則（完整版見 [`AGENTS.md`](AGENTS.md)）
- **Zero Retraining：** 不重新訓練任何 Ego 模型，運算前先小規模試跑。
- **Wrapper-Only：** 不修改 `experiments/external/ZSC-Eval/` 原始碼，統一在 `experiments/harness.py` 外層封裝。
- **No Metric Leakage：** `SI`、`SR` 等行為指標僅供評估，不可引入訓練。
- **Validation-First Gate：** 測試隊友通過「像人」驗證前，**不得**執行正式 Ego 排名實驗。
- **Anti-Leakage Split：** 陪玩 AI（僅用於量測測試隊友、不計分）`seed 1–2` 只配 `SR` 調參；`seed 3–4` 配其餘指標驗證；正式排名才用全部 `seed 1–5`。
- **Fairness & Security：** S2 成員僅取自 `R`（ZSC-Eval 已將 `R` 排除於 HSP 訓練外）；真人資料僅讀取 `hh2019.csv.gz`，禁止載入下載的 `.pkl`。

### 不要重做（Ruled-Out Approaches）
- **從 ZSC-Eval script 推論 bias reward 權重：** 已驗證與實際行為幾乎無關（$\rho \approx 0$），應以實際量測行為挑成員。
- **固定時間只切換一次的隊友：** 已驗證不像真人（`dwell` 與真人差 2.7 倍）。

---

## 8. Next Steps

1. 與助教確認第 6 節的 4 項提案，定案最終及格門檻。
2. 改進 `random1`：洋蔥側與送餐側分開設定非對稱 $h$，讓核心三指標（`SR`、`SI`、`dwell`）達成 9/9 及格。
3. 實作 **S2-Reactive**（看隊友／場況切換），與 S2-Stochastic 比較並共同納入 S2 子元件。
4. 驗證通過後，補做 `S5`（BC Human Proxy）並執行正式 Ego 排名實驗（Kendall's $\tau$、Bootstrap 95% CI、子元件掉分拆解）。
5. 完成 **(c) *iff* validity** 驗證分析。
6. 整理期末簡報（12/24）與書面報告（12/30）。

---

## 9. Repository Layout

```text
README.md                    ← 本文件
AGENTS.md                    給 Codex 等 coding agent 的硬性規則
docs/
  plan/
    S2_REPORT_1213.md        ★ 最新、最完整的 S2 進度報告
    S2_NEXT_PLAN.md          12/09 討論後計畫
    S2_PARTNER_VALIDATION.md 「像人」指標與 noise ceiling 定義
    S2_DETAILED_GUIDE.md     背景知識（演算法、R、SI/SR 算法）
  history/                   歷史會議逐字稿（meeting_prof_1130.md）、proposal、survey
experiments/
  harness.py                 ★ 核心：受測 AI × 測試隊友對局與事件記錄
  pools.py                   Ego 與 Partner Pools 定義（解析 ZSC-Eval yml）
  run.py                     平行、可續跑的實驗 runner（每局寫一行 CSV）
  analyze.py                 分數、排名、Kendall's τ、Bootstrap CI
  human_roles.py             從真人資料推出每步事件（拿洋蔥、放鍋、拿盤、送餐）
  switch_rate.py             換邊率（SR）
  human_likeness.py          「像人」指標與 noise ceiling（僅用真人資料）
  partner_likeness.py        ★ 測試隊友行為量測（B）、校準 h（C）、驗證（V）
  likeness_analyze.py        ★ 分析腳本：python likeness_analyze.py [B H C V]
  REPORT.md                  Pilot 實驗報告
  REPORT_DETAILED.md         安裝細節、checkpoint 結構與踩坑紀錄
  data/hh2019.csv.gz         真人資料（Carroll et al. 2019）
  results/                   原始 CSV 結果與分析輸出（results/analysis/）
```

---

## 10. Setup & Usage

所有指令於 `experiments/` 底下執行，環境為 Python 3.9（`conda activate zsceval`）。

### 10.1 外部依賴（未納入 git，約 1.1 GB）
1. **ZSC-Eval：**
   ```bash
   cd experiments && mkdir -p external && cd external
   git clone https://github.com/sjtu-marl/ZSC-Eval
   cd ZSC-Eval && pip install -e . --no-deps
   ```
   其餘缺漏套件見 `experiments/REPORT_DETAILED.md` 第 2 節。
2. **Policy Pool（約 630 MB）：** 從 HuggingFace `Leoxxxxh/ZSC-Eval-policy_pool` 下載至 `experiments/external/policy_pool/`（檔案清單見 `experiments/REPORT_DETAILED.md` 第 3 節）。
3. **真人資料：** 已位於 `experiments/data/hh2019.csv.gz`，無需另行下載。

### 10.2 常用指令
```bash
# 僅用真人資料計算指標與 noise ceiling（不需 GPU / checkpoint）
python human_roles.py
python switch_rate.py
python human_likeness.py

# 測試隊友的 human-likeness 校準與驗證（可中斷續跑）
python partner_likeness.py            # 參數見檔案開頭
python likeness_analyze.py B H C V    # 輸出至 results/analysis/s2_likeness/

# 正式排名實驗（僅於測試隊友通過驗證後執行）
python run.py --layouts random1 --episodes 10 --out results/my_run.csv --pools R
python analyze.py results/my_run.csv results/analysis_my_run
```

### 10.3 新增測試隊友（`experiments/harness.py`）
參照現有 wrapper 撰寫新 partner，並於 `pools.py` 的 `partner_pools()` 註冊：

| Class | 功能 |
|---|---|
| `BiasSwitchPolicy` | 持有多個 `R` 成員，每步以機率 `hazard` 切換（spec：`dict(switch=[...], hazard=h)`） |
| `ComplementAgent()` | 觀察隊友行為補另一邊（reactive 參考原型） |
| `EpsilonAgent(inner, eps)` | 以機率 `eps` 隨機動作（S3 Pilot） |
| `SwitchAgent(a, b, switch_t)` | 於第 `switch_t` 步從 `a` 切換為 `b`（對照組） |
| `FluidRoleAgent(q)` | Scripted 舊版，每 50 步以機率 `q` 換角色（對照組） |

執行單組對局：`run_pair(layout, ego, partner, ego_pos, n_episodes, trace=True, log=True)`（算 human-likeness 指標時需 `log=True`）。
