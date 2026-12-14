# RL Final Project — Group 15：Overcooked ZSC/AHT Evaluation Audit

> **交接版 README（2026-12-14）。** 這個 repo 從現在起交給新的負責人全權處理，包括實驗、整體構想和期末交付。
> 這份 README 的目的是讓第一次看的人**只讀這一份就知道：要做什麼、做到哪、下一步是什麼、規則是什麼**。細節再往下連結。

- **規格的正本放在 Notion：** [RL Final Project Spec](https://app.notion.com/p/RL-FInal-Project-Spec-4355383f6c798030a9e4ec2991048b8c?source=copy_link)
  - 之後組員會把新的規格、決定、分工寫在 Notion，Codex 可以透過 MCP 直接讀。
  - **Notion 和這份 README 有衝突時，以 Notion 為準。** 這份 README 只反映 12/14 交接時的狀態。
  - `docs/SPEC.md` 是這份 README 的「規格精簡版」，格式整理好了，可以直接貼進 Notion 當起點。
- 給 Codex 和其他 coding agent 的硬性規則在 [`AGENTS.md`](AGENTS.md)（Codex 會自動讀）。

---

## 0. 30 秒版本

- **題目：** 評估 Overcooked 的 zero-shot coordination（ZSC）和 ad-hoc teamwork（AHT）方法時，「陌生隊友（unseen partner）」怎麼定義，會不會改變「哪個方法比較好」的結論？
- **做法：** 不提出新演算法，也不重新訓練。直接用 ZSC-Eval 公開的 pretrained agents（6 個方法 × 5 seeds × 3 張地圖），換不同類型的測試隊友，看排名會不會變。
- **老師的標準：** 真人合作才是黃金標準。每一種新的測試隊友都要證明三件事（第 2 節）。
- **目前主線：** 做一個「會隨時間改變行為」的 non-stationary 測試隊友（原本的 S2 + S4 合併），**先證明它像人，再拿它評估 6 個方法**。
- **進度：** 新隊友（bias-switching partner）在 18 個驗證項目中及格 12 個，舊的官方隊友 R 只有 6 個。核心的分工指標全部及格。但還有幾項沒及格，所以**還沒跑 6 個方法的排名實驗**。
- **截止日：** 期末 presentation **12/24**；書面報告和 code **12/30**。

---

## 1. 期末要交什麼

| 日期 | 交付物 | 狀態 |
|---|---|---|
| 2026-12-24 | 期末 presentation | 未開始 |
| 2026-12-30 | 書面報告 + code | 未開始。code 就是這個 repo |

格式要求以課程公告為準，這個 repo 裡沒有記錄格式。

**簡報注意：** 老師不喜歡「看起來是 AI 生成、塞滿圖」的投影片。助教希望**先講 hypothesis，再講結果**。

---

## 2. 研究問題，以及老師和助教的要求

### 2.1 研究問題
**RQ：** ZSC/AHT 方法的優劣結論，有多少取決於「unseen partner」怎麼定義？

我們把「陌生隊友」拆成幾個可以控制的面向（shift 軸），每個軸做一組測試隊友（partner pool）：

| 軸 | 意思 | 狀態 |
|---|---|---|
| R（參考） | ZSC-Eval 官方的 20 個 bias agents | 已跑（pilot） |
| S0 | 同演算法、不同 seed | 已跑（pilot） |
| S1 | 不同演算法 | 已跑（pilot） |
| **S2 + S4** | **會換工作、行為會變的 non-stationary 隊友（目前主線）** | **隊友驗證中** |
| S3 | 能力差、會失誤（ε 隨機動作） | 已跑（pilot） |
| S5 | 真人／human proxy（BC） | 只有真人資料分析，BC 沒做 |

Pilot 的結果（`experiments/REPORT.md`）：在 R 上三張地圖排名都一樣（MEP ≈ FCP > HSP > COLE/E3T > SP），換成其他隊友排名就會變。例如 E3T 在 S3 三張圖都升到第 1。

### 2.2 老師的要求（約 11/30 的會議，逐字稿在 `docs/history/meeting_prof_1130.md`）
- **真人是黃金標準。** 一個測試隊友和 R 的結果不同，不代表 ZSC-Eval 錯了；要看哪個比較接近和真人合作的情況。
- 每一種測試隊友都要證明三件事：
  - **(a)** 真人確實有這個面向；
  - **(b)** 現有的測試隊友（R）缺少這個面向；
  - **(c) iff validity：** 和這種隊友合作得好 ⇔ 受測 AI 真的有對應的能力，其他原因要排除。老師說 (c) 是整個 project 的核心。

### 2.3 助教的要求（12/09 討論）
1. **先驗證測試隊友像人，才跑排名實驗。** 隊友不像人的話，排名變了也只代表隊友設計有問題。
2. SI、換邊率這類指標**只能拿來評估，不能在訓練時使用**。
3. Non-stationary 隊友不重新訓練，用現有的 agents 組合。
4. 以前的論文都假設隊友是 stationary，這正是我們的切入點。
5. 最後的分析要細到「隊友池裡的**哪一種變化**讓哪個方法吃虧」。

---

## 3. 名詞（很容易搞混，先看）

| 名稱 | 英文 | 是什麼 |
|---|---|---|
| **受測 AI** | ego | 最終要評估的 6 個方法：SP、E3T、FCP、MEP、HSP、COLE，每個有 seed 1–5 |
| **測試隊友** | partner | 用來考受測 AI 的隊友，**也就是我們要設計的東西**，例如 R、bias-switching partner |
| **陪玩 AI** | — | 量測試隊友的行為時，被借來陪它玩的受測 AI。這一步只看測試隊友，不看分數，**沒有在比較方法**。調參數用 seed 1–2，驗證用 seed 3–4 |
| R | — | ZSC-Eval 官方的 20 個 bias agents。每個在訓練時被給了工作偏好，例如偏好拿洋蔥 |
| 洋蔥邊／送餐邊 | onion / dish side | 工作分兩類：拿洋蔥放進鍋子；拿盤子、盛湯、送餐 |
| 地圖 | layout | random1（Coordination Ring）、random3（Counter Circuit）、unident_s（Asymmetric Advantages） |
| 真人資料 | hh2019 | Carroll et al. 2019 的真人對真人紀錄，每張地圖約 18 局，在 `experiments/data/hh2019.csv.gz` |

---

## 4. 「像人」怎麼量

所有指標都以**一個玩家、一局（400 步）**為單位。

| 組別 | 指標 | 意思 | 用途 |
|---|---|---|---|
| 分工（核心） | **SR** 換邊率 | 每 50 步看主要做哪邊，前後不同算換一次 | **只用來調參數** |
| | **SI** 分工程度 | 0 = 兩邊各半，1 = 只做一邊 | 驗證 |
| | **dwell** 持續度 | 連續做同一邊幾件事才換 | 驗證 |
| 互動 | react、sw_same、sw_diff | 換工作是不是在回應隊友 | 驗證（只當描述，見第 6 節） |
| 能力 | soups | 一局做幾碗湯 | 驗證 |
| 細部動作 | idle、interact | 不動的比例、按互動鍵的比例 | 目前不計分（見第 6 節） |

**及格門檻（noise ceiling）**
1. 把真人資料隨機分兩半，算兩半之間分布的 Wasserstein 距離。
2. 重複 500 次，取第 95 百分位當門檻。
3. **ratio = d(測試隊友, 真人) ÷ 門檻。ratio ≤ 1 算及格。**

**原則：** 用來調參數的指標（SR）不能拿來驗證；驗證時要換一批陪玩 AI（seed 3–4）。

---

## 5. 目前成果（12/13）

**R 哪裡不像人**（ratio，三張圖平均；≤ 1 才及格）：

| 測試隊友 | SR | SI | dwell | soups |
|---|---|---|---|---|
| R | 1.96 | 2.02 | 2.23 | 1.19 |
| 固定在第 200 步換一次 | 2.30 | 0.86–1.15 | 2.74 | 1.96 |

R 的成員大多整局只做一邊，真人會換。這是 (b)「R 缺少這個面向」的證據。只在固定時間換一次也不像人。

**真人換工作的節奏：** 平均 52–90 步換一次，時機接近隨機（每步約 1–2% 機率），洋蔥邊大約做送餐邊的 2 倍久。這是 (a) 的證據。

**新的測試隊友：bias-switching partner**（`harness.py` 的 `BiasSwitchPolicy`）
- 手上有 R 的 20 個成員，**每一步有機率 h 換成另一個成員**。
- 只有一個參數 h，用 SR 校準：random1 是 0.04，random3 和 unident_s 是 0.08。
- 成員只從 R 挑。ZSC-Eval 把 R 排除在 HSP 的訓練之外，所以這樣對各方法才公平。

**驗證（6 個指標 × 3 張圖 = 18 格）：**

| 測試隊友 | 及格 | 核心 SI + dwell（6 格） |
|---|---|---|
| **bias-switching partner** | **12 / 18** | **6 / 6** |
| AI 方法本身（seed 5 當測試隊友，對照） | 11 / 18 | 4 / 6 |
| R | 6 / 18 | 0 / 6 |
| 固定時間換一次 | 1–3 / 18 | 1–2 / 6 |

**「會變」真的讓合作變難：** 在 unident_s，隊友換得越快，團隊分數從 279 掉到 230（−18%）。這是陪玩 AI 的平均，**不是排名**。

完整說明看 `docs/plan/S2_REPORT_1213.md`。

---

## 6. 還沒解決的問題，以及待決定的事

| 缺口 | 原因 | 建議下一步 |
|---|---|---|
| random1 的 SR 不及格（ratio 1.34） | R 在 random1 沒有能力夠的送餐專職成員 | 洋蔥邊和送餐邊用不同的 h（真人洋蔥邊做得比較久）；在公平前提下補成員 |
| 互動指標分不出誰在配合誰 | 只看兩人紀錄時，陪玩 AI 的補位會被算到測試隊友頭上。用 `ComplementAgent` 測過，這些指標分不出「會看隊友」和「不看隊友」的 AI | 只當描述用；另做「看隊友才換」的版本來比較 |
| idle、interact 所有 AI 都差 3–5 倍 | 真人是即時玩，思考時會被記成「不動」（真人 53% 的步數不動） | 改成只算有動作的步數：`interact / (1 − idle)` |
| soups 比人高 | AI 手比人快 | 決定要不要保留 |

**要請助教決定（還沒問）：**
1. idle、interact 改成只算有動作的步數，可以嗎？
2. soups 要不要保留？
3. 互動指標只當描述用，可以嗎？
4. 及格標準：全部及格？還是核心的 SI、dwell、SR 及格，其他多數及格就好？

**已經放棄、不要重做的路：**
- 從 ZSC-Eval 的訓練 script 解讀 bias reward 權重來挑成員：和實際行為的相關 ρ ≈ 0，連官方紀錄也是。改用實際量到的行為來挑。
- 「真人換工作不是在回應隊友」這個結論已**撤回**，理由見上表第二列。

---

## 7. 建議的下一步（到 12/30）

1. 和助教確認第 6 節的 4 個問題，定下最終的及格標準。
2. 補 random1：洋蔥邊和送餐邊分開設定 h。
3. 做「看隊友才換」的 reactive 版本，和隨機版比較，兩者都當隊友池的子元件。
4. **隊友及格之後**才跑正式實驗：6 方法 × 5 seeds × 3 地圖 × 新隊友池。分析：
   - 排名有沒有變（Kendall τ、bootstrap CI，`analyze.py` 已有）；
   - 是哪個子元件讓哪個方法吃虧。
5. 補 (c) iff validity：受測 AI 在新隊友上表現好，是否真的代表它會適應隊友變化，而不是其他原因（例如單純能力強）。
6. 寫報告、做簡報。

---

## 8. 檔案導覽

```
README.md                    ← 你在這裡
AGENTS.md                    給 Codex 的硬性規則
docs/
  SPEC.md                    規格精簡版，可直接貼進 Notion
  plan/
    S2_REPORT_1213.md        ★ 最新、最完整的進度報告（先讀這份）
    S2_NEXT_PLAN.md          12/09 和助教討論後的計畫
    S2_PARTNER_VALIDATION.md 「像人」的指標和門檻定義（§3.1 的結論已撤回）
    S2_DETAILED_GUIDE.md     背景：6 個方法、R、S0–S5、SI/SR 怎麼算
  history/                   歷史文件，需要時才查
    meeting_prof_1130.md     和老師開會的逐字稿（老師的要求在這裡）
    proposal/                proposal 和 pitch 投影片 PDF
    plans/                   舊計畫、舊進度報告（OVERCOOKED_PLAN.md 是 11 月的整體研究計畫）
    survey/                  文獻 survey 和 references.bib（寫 related work 用）
    slides/                  之前的投影片原始檔
experiments/
  harness.py                 ★ 核心：受測 AI × 測試隊友玩一局，回傳分數和事件
  pools.py                   受測 AI 和測試隊友池的定義（解析 ZSC-Eval 的 yml）
  run.py                     平行、可續跑的實驗 runner，每局寫一行 CSV
  analyze.py                 分數、排名、Kendall τ、bootstrap CI
  human_roles.py             從真人資料推出每步事件（拿洋蔥、放鍋、拿盤、送餐）
  switch_rate.py             換邊率
  human_likeness.py          「像人」指標和 noise ceiling（只用真人資料）
  partner_likeness.py        ★ 量各種測試隊友（Phase B）、校準 h（C）、驗證（V）
  likeness_analyze.py        ★ 上面實驗的分析：python likeness_analyze.py [B H C V]
  REPORT.md                  pilot 實驗報告
  REPORT_DETAILED.md         安裝、checkpoint 結構、踩過的坑
  其他 .py                   早期實驗（probe、switch cost、calibrated R 等），已不在主線上
  data/hh2019.csv.gz         真人資料
  results/                   所有原始結果（CSV）和分析表（results/analysis/）
```

---

## 9. 安裝和執行

所有指令都在 `experiments/` 底下執行。環境是 conda、Python 3.9：`conda activate zsceval`。

### 9.1 外部依賴（約 1.1 GB，沒有放進 repo）
1. **ZSC-Eval**
   ```bash
   cd experiments && mkdir -p external && cd external
   git clone https://github.com/sjtu-marl/ZSC-Eval
   cd ZSC-Eval && pip install -e . --no-deps
   ```
   缺什麼套件再補裝，細節看 `REPORT_DETAILED.md` 第 2 節。
2. **Policy pool**（約 630 MB）：從 HuggingFace `Leoxxxxh/ZSC-Eval-policy_pool` 下載到 `experiments/external/policy_pool/`。需要哪些檔案看 `REPORT_DETAILED.md` 第 3 節。
3. **真人資料**：已經在 repo 裡，不用下載。

### 9.2 常用指令
```bash
# 只用真人資料（不用 GPU、不用 checkpoint）
python human_roles.py
python switch_rate.py
python human_likeness.py

# 測試隊友的 human-likeness 實驗（可中斷續跑）
python partner_likeness.py            # 參數見檔案開頭
python likeness_analyze.py B H C V    # 分析，輸出到 results/analysis/s2_likeness/

# 排名實驗（隊友通過驗證之後才用）
python run.py --layouts random1 --episodes 10 --out results/my_run.csv --pools R
python analyze.py results/my_run.csv results/analysis_my_run
```

### 9.3 加新的測試隊友
照 `harness.py` 裡現有的 wrapper 寫：

| class | 做什麼 |
|---|---|
| `EpsilonAgent(inner, eps)` | 以機率 eps 隨機動作（S3） |
| `SwitchAgent(a, b, switch_t)` | 第 switch_t 步從 a 換成 b |
| `FluidRoleAgent(q)` | scripted 隊友，每 50 步以機率 q 換角色（舊版，當對照） |
| `ComplementAgent()` | 看隊友做什麼就補另一邊（reactive） |
| `BiasSwitchPolicy` | 持有多個 R 成員，每步以機率 hazard 換人。spec 寫成 `dict(switch=[spec, ...], hazard=h)` |

跑一組：`run_pair(layout, ego, partner, ego_pos, n_episodes, trace=True, log=True)`。`log=True` 會記錄每一步的事件和動作，算 human-likeness 指標時需要。要讓 `run.py` 跑得到，就在 `pools.py` 的 `partner_pools()` 加一個 pool。

---

## 10. 規則（摘要，完整版在 `AGENTS.md`）
- 不改 `external/ZSC-Eval` 的原始碼，要改行為就在 `harness.py` 包一層。
- SI、SR 等指標只能拿來評估，不能拿來訓練。
- 測試隊友通過驗證之前，不跑 6 個方法的排名實驗。
- 調參數和驗證要用不同的指標、不同的陪玩 AI seed。
- 不要直接載入網路下載的 pickle，真人資料只用 CSV。
- 運算資源有限：不重新訓練任何模型，實驗先小規模試跑。
