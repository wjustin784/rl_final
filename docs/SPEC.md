# RL Final Project Spec（Group 15）— 交接時的版本（2026-12-14）

> 這份是給 Notion 用的規格草稿，可以整份貼進 Notion 的 spec 頁，再在 Notion 上更新。
> repo：github.com/wjustin784/rl_final。細節看 repo 的 `README.md`。

## 1. 目標
- **研究問題：** Overcooked ZSC/AHT 方法的排名，是否取決於「unseen partner」怎麼定義？
- **本期末的主要貢獻：** 一個**經過驗證、像人的 non-stationary 測試隊友**，並用它重新評估 6 個 ZSC 方法，指出哪種隊友變化讓哪個方法吃虧。
- **成功標準（老師）：** 新的測試隊友要證明
  - (a) 真人有這個面向；
  - (b) 現有隊友 R 缺這個面向；
  - (c) iff validity：合作得好 ⇔ 受測 AI 真的有這個能力。

## 2. 交付物與期限
| 期限 | 交付物 |
|---|---|
| 2026-12-24 | 期末 presentation（先講 hypothesis 再講結果；避免 AI 生成感、塞滿圖的投影片） |
| 2026-12-30 | 書面報告 + code（這個 repo） |

## 3. 限制
- 運算資源有限，**不重新訓練任何模型**。只用 ZSC-Eval 的 pretrained checkpoints（6 方法 × seed 1–5 × 3 地圖）。
- 不改 ZSC-Eval 原始碼，在 `harness.py` 包一層。
- SI、SR 等指標只能評估，不能拿來訓練。
- **測試隊友通過驗證前，不跑 6 方法的排名實驗。**
- 調參數只用 SR + 陪玩 AI seed 1–2；驗證用其他指標 + seed 3–4。
- 不載入下載的 pickle；真人資料只用 `hh2019.csv.gz`。

## 4. 名詞
- **受測 AI（ego）：** 被評估的 6 個方法。
- **測試隊友（partner）：** 我們設計、拿來考受測 AI 的隊友。
- **陪玩 AI：** 量測試隊友行為時借來陪玩的受測 AI，不計分。
- **R：** ZSC-Eval 官方的 20 個 bias agents。

## 5. 驗收標準：測試隊友「像人」
- **指標**（每人每局 400 步）：
  - 校準用：SR。
  - 驗證用：SI、dwell、react、sw_same、sw_diff、soups。
- **門檻：** 真人資料 split-half 500 次，Wasserstein 距離的 p95。ratio = d(partner, human) / p95，**≤ 1 及格**。
- **最終及格標準：待助教決定**（見第 7 節第 4 題）。

## 6. 目前狀態
| 項目 | 狀態 |
|---|---|
| Pilot：R、S0、S1、S3 的排名實驗 | ✅ 完成（`experiments/REPORT.md`）。R 上的排名穩定；換隊友後排名會變 |
| 真人指標與 noise ceiling | ✅ 完成 |
| R 不像人的證據（SR、SI、dwell 都差約 2 倍） | ✅ 完成 |
| bias-switching partner（R 成員每步以機率 h 切換） | ✅ 實作 + 校準（h：random1 0.04，random3 0.08，unident_s 0.08） |
| 驗證 | 🟡 12/18 格及格（R 6/18），核心 SI + dwell 6/6；random1 SR 未過 |
| 隊友變化對分數的影響 | ✅ unident_s 掉 18–22%（陪玩 AI 平均，不是排名） |
| 6 方法排名實驗（新隊友池） | ⛔ 等驗證通過 |
| iff validity (c) | ⛔ 未開始 |
| S5（BC human proxy） | ⛔ 未做 |
| 報告、簡報 | ⛔ 未開始 |

## 7. 待助教決定
1. idle、interact 改成只算有動作的步數（`interact / (1 − idle)`）？
2. soups 要不要保留？AI 一定做得比人多。
3. react、sw_same、sw_diff 只當描述用？它們分不出誰在配合誰。
4. 及格標準：全部及格，還是核心（SR、SI、dwell）全過、其他多數過？

## 8. 待辦（建議順序）
1. 問助教第 7 節，定案及格標準。
2. random1：洋蔥邊和送餐邊用不同的 h（真人洋蔥邊做得約 2 倍久）。
3. 做 reactive 版本（看隊友才換），和隨機版比較，兩者都當隊友池的子元件。
4. 隊友通過後：6 方法 × 5 seeds × 3 地圖 × 新隊友池，看排名變化（Kendall τ、bootstrap CI），並逐一分析子元件。
5. iff validity 分析。
6. 報告 + 簡報。

## 9. 不要重做
- 從 ZSC-Eval script 解讀 bias reward 權重：和行為無關（ρ ≈ 0）。
- 「真人換工作不是在回應隊友」：已撤回。
- 固定時間只換一次的隊友：已證明不像人（dwell 差 2.7 倍）。
