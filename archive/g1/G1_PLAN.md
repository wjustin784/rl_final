# G1：Code vs. Weights — 執行計畫

> 2026-11-15 定案。研究問題：在公平條件下（相同 observation、相同 env-step 預算），LLM 寫的程式 policy 是否比 PPO 訓練的神經網路更能打贏**訓練時沒見過的對手**？
> 其他題目（G2、F1、F2、G3）的舊文件放在 `archive/`；文獻整理見 `01_survey.md`，引用見 `references.bib`。
> 投影片：<https://claude.ai/artifact/RwUeAB7hKsJKoMGXFHB4rQ>

## 從 HW3 程式碼得到的前提
- **兩種 policy 吃同一個 obs**：`envs/game.py` 是 84 維、fully observable 的符號向量，所以「observation 混淆」（Rajabpour et al. 2025）在設計上就排除了。
- **共同介面**：bot、PPO、LLM 程式都是 `obs -> Box(3)`，評估器完全共用。
- **Held-out 對手很好做**：`RuleBot(near, far, fire_tol, dodge, max_shot_time)` 調參數就是新風格；再加上盲寫的新行為 bot。
- **HW3 數字要更正**：最終模型的 public 成績是 rusher 90/100、sniper 81/100。這個模型是「手寫 teacher → DAgger → kickstarted PPO」，不是純 PPO。

## 假設
- **H1**：在相同 env-step 預算下，code policy 的 generalization gap（訓練對手勝率 − held-out 勝率）比 PPO 小 ≥10 個百分點。
- **H2（先驗 vs. 表示）**：把給 LLM 的 API 名稱和註解遮蔽後，H1 的優勢是否仍在。

## A. 11/15–11/19 要做的事
| # | 任務 | 狀態 |
|---|---|---|
| A1 | Pilot：HW3 teacher（code）vs. 蒸餾網路（weights），各對 2 個訓練對手和 6 個 held-out bot 打 100 個 seed → `pilot/results/` | 進行中 |
| A2 | 用 pilot 數字更新投影片（第 2 頁長條圖、第 4 頁換成 H2、第 6 頁去掉 GPU 字樣）和講稿 | 待 A1 |
| A3 | 填組別、組名、組員 → 匯出 .pptx → Google Slides → 開共用連結 → Slack 傳給 TA（**11/18 23:59**） | 你 |
| A4 | 第一次 TA meeting（11/19 前），帶 3 個問題：①延伸 HW3 環境和 teacher 可以嗎？②LLM 用 API 還是本地模型，有沒有規定？③negative result 能不能當主要貢獻？ | 全組 |
| A5 | 講者計時排練 3 次，每次 ≤ 5 分鐘 | 講者 |

## B. 6 週研究
**比較的 policy**
- Code：LLM 寫 Python policy → 對訓練對手 rollout → 把勝率和死因摘要回饋給 LLM → 修改，用 hill-climbing 保留 top-k
- Hybrid：LLM 程式中的常數用 CEM 調整
- Neural：PPO（SB3），分成「只對 rusher+sniper」和「self-play 池」兩種對手設定

**對手**：訓練只用 rusher 和 sniper。Held-out 用參數變體 bot、組員盲寫的 bot（W2 前凍結）、其他 seed 的 PPO，以及固定預算訓練的 exploiter。

**評估規則**：≥5 seeds、95% CI、paired seeds；挑選程式用掉的 rollout 也算進 env-step；LLM token 數另外報告。

| 週 | 重點 |
|---|---|
| W1 11/19–25 | LLM 合成迴圈跑通；寫完 held-out bots；評估器（延伸 pilot） |
| W2 11/26–12/2 | 凍結 held-out 池；PPO 兩種設定 × 5 seeds；LLM 迭代 |
| W3 12/3–9 | 主實驗第一輪完整評估；exploiter |
| W4 12/10–16 | H2 遮蔽實驗；hybrid；在這週決定要不要加做 MicroRTS |
| W5 12/17–23 | 補 seed、做圖表；**12/23 交 final presentation 投影片** |
| W6 12/24–30 | 12/24 發表；**12/30 交報告和 code**（NeurIPS 模板） |

**算力原則**：資源有限，所以 PPO 和評估都用 CPU 或單卡、小網格。最貴的是 LLM 呼叫，W1 實測吞吐量後再決定 seed 數和網格大小。

## 怎麼跑 pilot
```bash
cd ~/RL/final/pilot
PYTHONNOUSERSITE=1 conda run -n rl_assignment_3 python pilot_heldout.py --seeds 100
```
輸出 `results/summary_seeds0-99.txt`（勝率、Wilson 95% CI、gap）和 `results/games_seeds0-99.csv`（逐局結果）。HW3 的原始檔案只 import，不修改。
