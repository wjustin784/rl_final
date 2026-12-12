# RL Final Project — Group 15：Overcooked ZSC/AHT evaluation audit

這份 README 是給第一次看這個 repo 的組員的導讀。照下面的順序看就好，其他檔案需要時再查。

---

## 1. 先看這三份文件（約 30 分鐘）

| 順序 | 檔案 | 內容 | 時間 |
|---|---|---|---|
| ⓪ | `docs/plan/S2_PROGRESS_1213.md` | **最新進度（12/13）**：現有 partner 有多像 human、新的 bias-switching partner、哪些結論要收回、要和 S4 討論的事。**先看第 0 節的一頁摘要** | 10 分鐘 |
| ① | `docs/plan/S2_NEXT_PLAN.md` | **目前的計畫。** 12/09 和助教討論後的方向：先證明 partner 像 human，再跑實驗；S2 和 S4 合併成一個 non-stationary pool | 10 分鐘 |
| ② | `docs/plan/S2_PARTNER_VALIDATION.md` | **「像 human」的指標和門檻**（草案，要給助教確認），以及目前用 human 資料算出的結果 | 10 分鐘 |
| ③ | `docs/plan/S2_DETAILED_GUIDE.md` | 背景說明：6 個方法、R pool、S0–S5、SI / 換邊率怎麼算、上週的實驗結果。**看不懂 ①② 的名詞時查這份** | 需要時查 |

想了解最早的 pilot 實驗（6 個方法 × 各種 partner pool 的排名），看 `experiments/REPORT.md`。

---

## 2. 和你（S4）直接相關的事

- S2 和 S4 合併成**一個 non-stationary pool，由幾個子元件組成**，每個子元件只改一個面向：
  - S2（換角色的頻率和觸發方式）；
  - S4（你原本的行為變化）。
- 最後的分析會逐一看「是哪個子元件讓方法表現變差」，所以兩邊要用**同一套 harness 和同一套指標**。
- **需要一起決定的：**
  1. 子元件清單：各自負責哪些？
  2. 你的子元件要用哪些「像 human」的指標驗證？可以直接用或擴充 `human_likeness.py`。
  3. 你的 partner 要怎麼接進 `harness.py`？參考下面第 4 節。

---

## 3. 資料夾結構（只列重要的）

```
docs/plan/                    上面三份文件
experiments/
  harness.py                  ★ 核心：ego × partner 配一局 Overcooked，回傳分數和事件數
  pools.py                    ego 和 partner pool 的定義（R = ZSC-Eval 的 20 個 bias agents）
  run.py                      平行、可續跑的實驗 runner，每局寫一行 CSV
  analyze.py                  分數、排名、Kendall tau、bootstrap CI
  human_roles.py              從 human 資料推出每步事件（拿洋蔥、放鍋、拿盤、送餐），算分工程度 SI
  switch_rate.py              agents 的換邊率（SR）
  human_likeness.py           human-likeness 指標套件 + noise ceiling（只用 human 資料）
  partner_likeness.py         ★ 12/13：用同一套指標量各種 partner（Phase B）、bias-switching partner 校準與驗證（C / V）
  likeness_analyze.py         ★ 12/13：上面實驗的所有分析表
  REPORT.md                   pilot 實驗報告（精簡版）
  REPORT_DETAILED.md          實作細節：安裝、checkpoint 結構、踩過的坑
  results/
    pilot_v1.csv, trace_v1.csv          原始實驗結果（每局一行）
    analysis/                           pilot 的分數 / 排名
    analysis/s2_roles/                  human 和 agents 的 SI、換邊率
    analysis/s2_likeness/               human-likeness 指標、noise ceiling
```

---

## 4. 程式怎麼用

### 4.1 安裝（只看程式和結果的話可以跳過）
`experiments/external/` 太大（約 1.1 GB），沒有放進 repo，要自己準備：

1. **ZSC-Eval**
   ```
   cd experiments && mkdir -p external && cd external
   git clone https://github.com/sjtu-marl/ZSC-Eval
   cd ZSC-Eval && pip install -e . --no-deps
   ```
   缺什麼套件再補裝，細節看 `REPORT_DETAILED.md` 第 2 節。環境用 conda，Python 3.9：`conda activate zsceval`。
2. **Policy pool**（約 630 MB）：從 HuggingFace `Leoxxxxh/ZSC-Eval-policy_pool` 下載到 `experiments/external/policy_pool/`。
   只需要部分檔案，清單看 `REPORT_DETAILED.md` 第 3 節。
3. **Human 資料**：已經在 repo 裡（`experiments/data/hh2019.csv.gz`，Carroll et al. 2019 的 human-human 資料，壓縮後 2.7 MB），程式會自動讀，不用另外下載。

所有指令都在 `experiments/` 底下執行。

### 4.2 常用指令
```bash
# 用 human 資料算 SI、換邊率、human-likeness 指標（不用 GPU、不用 checkpoint）
python human_roles.py
python switch_rate.py
python human_likeness.py

# 跑實驗：ego × partner pool，結果附加到 CSV（可中斷續跑）
python run.py --layouts random1 --episodes 10 --out results/my_run.csv --pools R
python run.py ... --trace      # 另外記錄每 50 步的事件數（算 SI / 換邊率用）

# 分析
python analyze.py results/my_run.csv results/analysis_my_run
```

### 4.3 在 harness 裡加自己的 partner
`harness.py` 裡已經有幾種「包一層」的 partner，可以照著寫：

| class | 做什麼 |
|---|---|
| `EpsilonAgent(inner, eps)` | 以機率 eps 隨機動作（S3 用的低技能） |
| `SwitchAgent(a, b, switch_t)` | 第 switch_t 步從 a 換成 b（最簡單的 non-stationary） |
| `FluidRoleAgent(q)` | scripted 隊友，每 50 步以機率 q 換角色（上週的 S2 partner） |
| `ComplementAgent()` | 看隊友在做什麼就補另一邊（reactive） |
| `BiasSwitchPolicy` | 12/13 新增：多個 NN policy（R 的 bias agents），每步以機率 hazard 換成另一個。spec 寫成 `dict(switch=[spec, ...], hazard=h)` |

跑一組配對：`run_pair(layout, ego, partner, ego_pos, n_episodes, trace=True)`。加上 `log=True` 會記錄每一步的事件和動作，用來算 human-likeness 指標。
要讓 `run.py` 跑得到，就在 `pools.py` 的 `partner_pools()` 裡加一個 pool。

**改共用檔案（`harness.py`、`pools.py`、`human_likeness.py`）時，請開自己的 branch，用 Pull Request 合併，避免互相覆蓋。**

---

## 5. 規則
- 不要改 `external/ZSC-Eval` 的原始碼。要改行為就在 `harness.py` 包一層。
- 照助教的意見，**SI、換邊率這些指標只能用來評估，不能拿來 train**。
- 在 partner 通過「像 human」的驗證之前，**先不跑 6 個方法的 ranking 實驗**（原因見 `S2_NEXT_PLAN.md`）。
