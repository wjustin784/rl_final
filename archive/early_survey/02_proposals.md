# RL Final Project Proposals（2 Game AI + 2 Finance）＋評比與推薦

> 依 `FINAL_PROJECT_PLAN.md` 第 5–6 節產出。Survey 和引用見 `01_survey.md`，BibTeX 見 `references.bib`。
> 時程以 W1 = 11/19–11/25 計算，W6 = 12/24–12/30（12/24 final presentation、12/30 report 截止）。組員以 A/B/C/D 代稱。
> **所有算力數字都是估計值**，跑完 HW3 吞吐量的實測後要回填（標 `⟨填⟩` 的地方）。

---

## 總覽

| ID | 一句話 | 課程主題 | 最適合 TA |
|---|---|---|---|
| **G1** ⭐主打 | 在相同 env-step 預算下，LLM 寫的 programmatic policy 是否比 PPO 更能泛化到**沒見過的對手**？ | Programmatic RL、LLMs+RL、Multi-agent | **尤展鴻**（備選：王懷志） |
| **G2** 🛟備案 | 小算力下需要多少 opponent diversity？能否**不靠 held-out 對手**就預警 overfitting？ | Multi-agent RL、Population/PSRO | **王懷志** |
| F1 | 在有 ground-truth regime 的合成市場中，context-based meta-RL 是否真的「推斷出 regime」？這個能力能否撐過真實資料的 deflated-Sharpe 檢驗？ | Meta-RL、In-context RL、Non-stationarity | 楊可／王懷志 |
| F2 | RL execution agent 在 LOB simulator 之間的 **sim-to-sim gap** 有多大？domain randomization 或 model-based 方法能補回多少？ | Model-based RL、Sim2Real、Offline RL | 尤展鴻／楊可 |
| (G3) | 從 replay 做 offline → online fine-tune 時崩壞的診斷（只列簡述） | Offline RL | 楊可／楊智翰 |

---

## G1. Code vs. Weights: Do LLM-Synthesized Programmatic Policies Generalize Better to Unseen Opponents?

**Observation**
1. HW3 的 Astro Party 中，PPO 對訓練用的 scripted bot 勝率約 85% / 82%，但我們觀察到明顯的 **opponent overfitting**：換對手後表現下降，而且 deterministic 與 stochastic 動作之間也有落差。文獻中也有一致的現象：Territory Paint Wars（2026）和 SMAC-Hard（2024）都顯示 competitive PPO 的泛化會在不知不覺中崩壞。
2. 2025–2026 出現一系列「LLM 寫 policy code」的工作：LLM-GS（ICLR 2025，單 agent Karel）、LLM-PSRO（IJCAI 2025）、CSRO（AAMAS 2026 EA）、PolicyEvolve。它們主打**可解釋性**和**少 interaction**。CSRO 有拿外部 bot 群體和 game-theoretic solver 當評估對手，但環境是回合制（RRPS、Leduc poker），而且**據我們所知，沒有在相同 env-step 預算下，比較 code 和 neural policy 在對手偏移時的 generalization gap**。
3. 另一方面，Rajabpour et al.（2025）指出，過去「programmatic 泛化比較好」的結論，很多來自沒控制好的實驗因素，例如 observation、reward。

**Question**：在多人對抗遊戲中，若控制相同的 observation 和 env-step 預算，LLM 合成的 programmatic policy 是否真的比 neural policy 更能泛化到訓練時沒見過的對手？若是，這個優勢來自「程式表示」本身，還是來自 LLM 的先驗知識？

**Hypothesis（可證偽）**
- H1：在相同 env-step 預算（例如 2M steps，**含**挑選程式時用掉的 rollout）下，programmatic policy 的 **generalization gap**（訓練對手勝率 − held-out 對手勝率）比 PPO 小 ≥10 個百分點。
- H2：PPO 在訓練對手上的峰值勝率較高（也就是 programmatic 的 in-distribution 表現比較差）。
- H3：Hybrid（LLM 寫骨架、RL/CEM 調參數）能同時接近 PPO 的峰值和 programmatic 的 gap。
- H4（控制組）：如果給 PPO 同樣的稀疏符號化 observation，gap 差距會縮小 ≥50% → 表示一部分優勢來自 observation 而非程式表示（直接回應 Rajabpour et al.）。
- 如果 H1 不成立，就是一個有價值的 negative result：「LLM programmatic policy 在多人對抗中的泛化優勢被高估」。

**Motivation & Significance（給非 RL 背景的 reviewer）**：遊戲 AI、自駕和機器人都會遇到「訓練時的對手或環境 ≠ 部署時」的問題。如果一段幾百行、**人看得懂**的程式，比一個黑盒網路更能應付新對手，就代表我們可以用 LLM「寫」出更可靠、也可以審查的 agent，而不必花大量 GPU 訓練。這也正面回應課程主旨 *"Don't overfit to a single objective."*

**Relevance（為什麼是 MDP、為什麼要 RL）**：固定對手時，Astro Party 是 POMDP（位置、速度、子彈、駕駛員彈出狀態），reward 是勝負；對手改變時就是 Markov game。Policy 必須做 sequential decision（瞄準、閃避、追擊駕駛員），沒有 label 可以做監督學習。Programmatic policy 也是用 **env return 當訓練訊號**（LLM 根據 rollout 回饋來修改程式），本質上是 policy search，屬於 RL（L9 Programmatic RL）。

**MDP formulation**
- State/Obs：自己與對手的位置、速度、朝向、子彈列表、駕駛員狀態、牆壁距離（兩種版本：HW3 原始向量 obs 與符號化 obs；**兩種方法都要跑兩種 obs**）
- Action：HW3 的離散動作（旋轉／推進／射擊組合）`⟨填 HW3 實際 action space⟩`
- Reward：勝 +1、負 −1；另外記錄 shaped reward，但**只用於 PPO 的訓練，評估只看勝率**
- Transition：遊戲物理加上對手 policy（對手 policy 是非平穩的來源）

**Method**
1. **Programmatic（LLM-synth）**：仿 LLM-GS / CSRO 的做法，LLM 根據遊戲 API 文件與 rollout 摘要（勝率、死亡原因、軌跡統計）生成 Python policy → 在訓練對手上評估 → 把結果回饋給 LLM 修改 → 保留 top-k（hill climbing / 小型 population）。
2. **Code-space PSRO-lite**：把對手池擴充成「歷代程式 + scripted bot」，LLM 針對 meta-Nash 混合對手寫 best response，即 CSRO 的簡化版。
3. **Hybrid**：LLM 程式中的常數（例如射擊角度門檻、閃避距離）以 CEM 或 PPO 微調，類似 PROPEL 的 neural-guided program 調參 `[verma2019propel]`。
4. **Neural**：PPO（SB3），訓練設定分別為 (a) 單一 scripted bot、(b) scripted 混合、(c) self-play + 對手池（與 G2 共用程式碼）。
- 所有方法的對手訓練集都相同：`rusher_bot` + `sniper_bot`。

**Baselines**：PPO（三種對手設定）、Random program（LLM zero-shot 不迭代）、原始 scripted bot 本身、HW3 的 forecast policy checkpoint。**每個 baseline 都給相同的 tuning budget**（例如 PPO 調 8 組超參數，LLM 法也試 8 種 prompt/搜尋設定）。

**Environment & Data**
- 主環境：Astro Party（HW3，現成）
- 公開環境（提升可信度，二選一，W1 決定）：**MicroRTS / Gym-μRTS**（有 DSL 與程式策略的文獻，也有多個 scripted bot 可當 held-out）或 PettingZoo / OpenSpiel 的小型 2P 遊戲
- **Held-out 對手池**（關鍵設計）：
  1. 由**沒參與寫 prompt 的組員**另外撰寫 4–6 個不同風格的 scripted bot（camper、kiter、berserker、random-mix…），在 W2 前凍結，LLM 和 PPO 都看不到
  2. 其他 seed 訓練出的 PPO checkpoint（neural 風格的對手）
  3. **Exploiter**：對每個最終 policy 用固定預算（例如 1M steps）訓練 PPO best response → **approximate exploitability** `[timbers2022approx]`

**Evaluation（Soundness）**
- **≥5 seeds**（LLM 方法的「seed」= LLM sampling seed + 搜尋 seed），報告 mean ± 95% bootstrap CI，以及 IQM `[agarwal2021rliable]`
- **相同 env-step 預算**：程式評估用的 rollout 也算進 env steps；LLM 的 token 數和 GPU 小時另外報告（兩種成本都要透明）
- Paired-seed 對戰：每組 (policy, opponent) 跑 N=200 局，固定 seed 配對
- Deterministic 和 stochastic 動作分開報告（延續 HW3 的發現）
- 主要指標：held-out 勝率、generalization gap、approx. exploitability、程式長度（可解釋性的代理指標）

**Expected contribution**：**Empirical insight**（受控比較加上 ablation）＋小型 **benchmark**（Astro Party held-out 對手協定，可以開源）。
**Novelty / 最接近的 3 篇**
| 論文 | 他們做了 | 我們的差異 |
|---|---|---|
| LLM-GS `[liu2025llmgs]` | LLM 引導的程式搜尋，單 agent Karel | 多 agent 對抗、對手分佈偏移、與 neural 的受控比較 |
| CSRO `[hennes2026csro]` / LLM-PSRO `[bachrach2025llmpsro]` | LLM 當 PSRO oracle；RPS、Leduc poker | 即時動作遊戲（連續物理）；CSRO 雖然有對外部 bot 群體評估，但沒有做 code vs. neural 在相同預算下的 **generalization gap** 比較（⚠️讀全文確認）；hybrid |
| Rajabpour et al. `[rajabpour2025common]` | 指出 programmatic vs neural OOD 比較有混淆因素（單 agent：TORCS/Karel/Parking） | 把受控比較延伸到**對手偏移**；加上 obs 控制組（H4） |

**Coherence check**
| 設計 | 解決的問題 |
|---|---|
| Held-out 對手由另一位組員盲寫 | 避免 LLM／我們不自覺地對測試對手過擬合 |
| 程式評估 rollout 算進 env-step | 公平比較 sample efficiency |
| 兩種 obs 都跑（H4） | 分離「表示」和「observation」兩種效應 |
| Exploiter 評估 | 「對新對手泛化」的最壞情況版本 |
| Hybrid | 檢驗 H3：能不能兼得兩邊的優點 |

**6 週時程（4 人）**
| 週 | A（LLM 程式合成） | B（PPO / 對手池） | C（評估 / 公開環境） | D（held-out bots / 寫作） |
|---|---|---|---|---|
| W1 11/19–25 | 遊戲 API 封裝成 LLM 可呼叫的介面；跑通 zero-shot | 重構 HW3 PPO、加 self-play 池 | 評估 harness（paired seed、CI） | **盲寫** held-out bots（W2 凍結） |
| W2 11/26–12/2 | 迭代 refinement loop | PPO 三種設定 × 5 seeds | 公開環境串接 | 凍結 bots；文獻 related work |
| W3 12/3–9 | Code-space PSRO-lite | Exploiter 訓練腳本 | 第一輪完整評估 | 報告骨架（NeurIPS 模板） |
| W4 12/10–16 | Hybrid（CEM 調參） | obs 控制組（H4） | 公開環境實驗 | 圖表 |
| W5 12/17–23 | 補實驗 / 可解釋性案例分析 | Ablation | 統計檢定、最終數字 | **12/23 投影片** |
| W6 12/24–30 | — 12/24 發表 — | 補 seed | 程式碼整理（code 也算分） | **12/30 報告** |

**算力估計**
- PPO：Astro Party 吞吐量 `⟨填：HW3 實測 steps/s⟩`；若約 2k steps/s，2M steps ≈ 17 分鐘，3 設定 × 2 obs × 5 seeds × 2 envs = 60 runs ≈ 17 GPU/CPU 小時 → ✅ 3090 + CPU 足夠
- Exploiter：每個最終 policy 1M steps × 約 30 個 policy ≈ 4 小時 ✅
- LLM：本地 open-weight code model（例如 Qwen2.5-Coder-32B 4-bit，可放進單張 24GB 卡；⚠️速度要實測）或 API。估計每個 run 約 100 次呼叫 × 5 seeds × 4 種設定 ≈ 2,000 次呼叫；**本地推論可能要 1–2 天 GPU 時間**，或用 API（需確認預算）
- Pro6000 不在必要路徑上，有空時可以用來加速 LLM 推論

**Risks & fallback**
| 風險 | Fallback |
|---|---|
| LLM 寫不出夠強的程式（勝率遠低於 PPO） | 本身就是 H2 的結果；改報告「同強度下的泛化比較」（把 PPO checkpoint 停在相同訓練勝率時做比較） |
| TA 不允許延伸 HW3 | 以 MicroRTS 為主環境（有現成 scripted bot 和 DSL） |
| LLM 推論太慢 | 降成較小的模型（7B/14B），並把模型大小當成一個 ablation 維度 |
| 結果是 negative | Tips p.81：negative result 也有價值；論點改為「LLM programmatic 泛化優勢被高估」 |

**最嚴厲的 reviewer 質疑（先準備好）**
- 「這不就是把 LLM-PSRO 套到另一個遊戲嗎？」→ 不是。CSRO 和 LLM-PSRO 都是回合制遊戲，重點是強度和可解釋性；據我們所知，它們沒有在相同 env-step 預算下比較 code 和 neural 的 generalization gap；我們的核心是**受控的泛化研究**加上 H4 的 confound 控制。
- 「LLM 可能看過類似遊戲的程式碼，等於作弊」→ 這正是要研究的問題（先驗 vs. 表示）。我們會加一組 ablation：遮蔽 API 函式名稱（參考 LS-LLM 的發現）。
- 「Astro Party 不是公開環境」→ 用公開環境複製主要結論，並開源 Astro Party 和對手協定。

**最適合的 TA**：**尤展鴻**（Programmatic RL + LLMs，完全吻合）；次選 王懷志（Multi-agent）。**跟老師的研究方向最接近**（LLM-GS 就是老師的論文）。

---

## G2. How Much Opponent Diversity Does a Small-Compute Agent Need — and Can We Tell Without Held-out Opponents?

**Observation**：HW3 中 PPO 對 scripted bot 過擬合；Territory Paint Wars 指出 **self-play 勝率完全看不出泛化在崩壞**，加入 opponent mixing 就能修復。AlphaStar 的 league 和 PSRO 都需要巨大算力，小算力下怎麼選對手並沒有系統性的實證。

**Question**：在固定的 env-step 預算下，(1) 對手池的**大小**與**行為多樣性**怎麼影響對未見對手的泛化？(2) 能否只用訓練時就拿得到的指標（例如 population 行為多樣性、對歷史版本的勝率矩陣），**提前預測** held-out 表現？

**Hypothesis**
- H1：held-out 勝率對「行為多樣性」的敏感度，高於對「對手數量」的敏感度：4 個行為多樣的對手 > 8 個參數擾動的對手。
- H2：訓練期間對歷史 checkpoint 勝率矩陣的 **non-transitivity 指標**（cycle 數量，參考 `[czarnecki2020spinning]`）和 held-out 勝率的 Spearman ρ ≥ 0.6。
- H3：在 OpenSpiel 小遊戲（可算精確 exploitability）中觀察到的排序，在 Astro Party 上也成立。

**Motivation & Significance**：任何在競爭環境部署的 agent（遊戲、資安、談判）都會遇到「訓練對手 ≠ 實際對手」。如果能用便宜的訓練期指標提前發現 overfitting，就能省下建立 held-out 對手池的成本。

**Relevance**：Markov game；對手的 policy 決定了 agent 面對的 MDP。這個問題的核心是「選擇哪些 MDP 來訓練」，只有 RL 框架下才會出現。

**MDP formulation**：同 G1（Astro Party）；OpenSpiel 用 Leduc poker 或 Goofspiel（⚠️看哪個比較容易和 SB3 串接）。

**Method**：比較對手選擇策略：單一 scripted、scripted mix、naive self-play、FSP（uniform past）、PFSP（AlphaStar 的 prioritized）、PSRO-lite（Nash meta-solver）、以及 ε-mixing（Territory Paint Wars）。對手池大小 k ∈ {1, 2, 4, 8}，並分成「行為多樣」與「參數擾動」兩種多樣性。再提出並驗證「訓練期預警指標」。

**Baselines**：上列每一種本身都是 baseline；統一使用 PPO（SB3），超參數相同、tuning budget 相同。

**Environment & Data**：Astro Party（主）＋ OpenSpiel（校準，可以算精確 exploitability）。

**Evaluation**：≥5 seeds、mean ± 95% CI；held-out 對手池同 G1（盲寫 bot、他 seed checkpoint、exploiter）；所有方法都用相同的 env-step 總量（例如 5M）。

**Expected contribution**：**Empirical insight** ＋ 一個**診斷工具**（預警指標）。

**Novelty / 最接近的 3 篇**
| 論文 | 差異 |
|---|---|
| Territory Paint Wars `[singh2026territory]` | 只測 ε-mixing 一種修正、只用 random 對手當泛化測試；我們系統性比較 7 種策略 × 多樣性類型，並提出預警指標 |
| NeuPL `[liu2022neupl]` / PSRO `[lanctot2017psro]` | 方法論文，目標是提升 population 效率；我們研究的是**小算力下的選擇規律**，不提新的 population 方法 |
| Czarnecki et al. `[czarnecki2020spinning]` | 分析遊戲本身的結構；我們把 non-transitivity 當作**訓練期的預測指標** |

**Coherence check**：多樣性的兩種類型 → H1；預警指標 → H2；OpenSpiel → 用精確 exploitability 驗證近似指標的可信度（H3）。

**6 週時程**：W1 對手池框架（B）+ OpenSpiel 串接（C）+ 盲寫 bots（D）+ 指標實作（A）→ W2–W3 主實驗網格（7 策略 × 4 k × 5 seeds，約 140 runs）→ W4 exploiter 評估 + 指標相關性分析 → W5 OpenSpiel 校準、圖表、12/23 投影片 → W6 報告與 code。

**算力**：140 runs × 5M steps；若吞吐量約 2k steps/s，總計約 100 小時 CPU/GPU，**需要 3 張卡平行跑約 2 天** ✅（`⟨填實測⟩`）。

**Risks & fallback**：差異不顯著 → 縮小網格、增加 seed；預警指標無效 → 報告 negative result，並分析原因。
**Reviewer 質疑**：「這只是已知方法的 ablation」→ 回應：主要貢獻是 H2 的**預警指標**加上「小算力」這個情境下的規律，並且用 OpenSpiel 的精確值校準。坦白說，novelty 是四個提案中最弱的（3/5）。

**最適合的 TA**：**王懷志**（Multi-agent RL）。

> **G1 與 G2 的關係**：G2 的 PPO 對手池程式碼與 held-out 協定就是 G1 的 neural baseline arm。**選 G1 為主打時，G2 是自然的 fallback**：如果 LLM 那條線卡住，可以直接轉成 G2，前面做的工程都不會浪費。

---

## F1. Does Inferring the Regime Help? A Controlled Study of Context-Based Meta-RL for Trading under Regime Shifts

**Observation**：市場會在牛市、熊市和高波動之間切換。2025–2026 有很多「regime-aware RL」論文（MARS、ReCAP、HMM-conditioned RL），但它們都只在**單一歷史路徑**上回測，**沒有 ground-truth regime**，因此無法分辨「表現提升」到底來自真的推斷出 regime，還是 backtest overfitting。

**Question**：Context-based meta-RL（PEARL/VariBAD 式）在 regime 已知的合成市場中，能否接近 oracle（直接告訴它真實 regime）？這個優勢到了真實資料、做完多重測試修正後，還在嗎？

**Hypothesis**
- H1（合成）：context-based agent 在 regime 切換後 K 步內的累積 regret，比 memoryless PPO 低 ≥30%，並達到 oracle 的 ≥70%。
- H2（真實）：在 walk-forward 加上 Deflated Sharpe 修正後，meta-RL 相對 1/N 的優勢**與 0 無法區分**（我們預期是 negative result，論點是「合成環境中的優勢不會自動轉移」）。
- H3：context encoder 學到的 latent 和真實 regime 的 mutual information 越高，H1 的 regret 下降越多（機制驗證）。

**Motivation & Significance**：「環境會變」是所有部署中的 RL（推薦系統、機器人、金融）共同的問題。金融提供了一個**變化真實、但 ground truth 未知**的極端案例；用合成市場可以把「適應能力」和「運氣」分開。課程主旨 *"Goals and values change over time"* 正好對應這個問題。

**Relevance**：要讓問題真的是 MDP，必須加入 **(1) 比例交易成本、(2) 線性 temporary + permanent market impact**，讓 action 影響未來 state（持倉和價格）。否則就退化成 contextual bandit，reviewer 一定會質疑。Regime 是隱藏變數，所以是 POMDP / BAMDP，這正是 meta-RL 的設定。

**MDP formulation**
- State：近 L 期報酬、目前持倉權重、現金、（meta-RL 另加）context buffer
- Action：資產權重（softmax，連續），或 Δ權重
- Reward：log return − 交易成本 − λ·(風險懲罰，例如 CVaR 的近似)
- Transition：合成市場為 Markov-switching 多資產 GBM（3 個 regime，各有不同的 μ, Σ，切換矩陣 P），加上 market impact；真實市場用 ETF 日頻資料（例如股、債、金、商品、REIT 約 6–10 檔，2005–2025）

**Method**：PPO（memoryless）、PPO-LSTM（RL²）`[duan2016rl2]`、PEARL-style context encoder `[rakelly2019pearl]`、VariBAD-style `[zintgraf2020varibad]`、兩階段 HMM regime 偵測 + PPO、Oracle（給真實 regime，作為上界）。

**Baselines**：Buy-and-hold、**1/N** `[demiguel2009naive]`、滾動 mean-variance / min-variance、時間序列 momentum、上列 RL 方法。

**Environment & Data**：自製合成環境（Gymnasium，完全可重現）＋ yfinance ETF 日頻資料（固定下載日期，存 hash，只附下載腳本不附資料）。

**Evaluation**
- 合成：100+ 條獨立路徑，指標為 regime 切換後的 adaptation time 和 regret vs. oracle
- 真實：walk-forward（例如 5 個 fold，每 fold 訓練 5 年、測試 1 年），≥5 seeds；報告 Sharpe、Sortino、MaxDD、CVaR、turnover；**PBO（CSCV）與 Deflated Sharpe** `[bailey2017pbo]` `[bailey2014deflated]`；交易成本敏感度 0/5/10/25 bps
- 所有 RL 方法都用相同 env-step 與相同的超參數搜尋次數，**並報告搜尋次數**（用於 DSR 計算）

**Expected contribution**：**Empirical insight**（受控研究）＋ **benchmark**（可重現的 regime-switching 市場環境和評估協定）。

**Novelty / 最接近的 3 篇**
| 論文 | 差異 |
|---|---|
| MARS（arXiv 2508.01173） | meta-controller 加權 ensemble，只用真實回測；我們有 ground-truth regime，可以做機制驗證 |
| ReCAP（arXiv 2606.00143，⚠️作者待查證） | continual learning；沒有合成控制實驗 |
| Regime-aware RL（arXiv 2509.14385） | HMM/GMM 標籤當輸入（就是我們的兩階段 baseline）；我們比較端到端的 context inference 與 oracle |

**Coherence check**：合成市場 → 提供 ground truth，對應 H1、H3；market impact 和交易成本 → 讓問題真的是 MDP（Relevance）；PBO/DSR → 對應 Soundness；oracle → 給出上界，讓 regret 可以解釋。

**6 週時程**：W1 合成環境（A）+ 資料 pipeline 與 walk-forward（B）+ 經典 baseline（C）+ 評估與 PBO/DSR（D）→ W2–W3 RL 方法 × 合成 → W4 真實資料 walk-forward → W5 機制分析（H3）、圖表、投影片 → W6 報告。

**算力**：日頻、小網路、合成環境向量化 → **CPU 就夠**，3090 只用來平行跑 seeds ✅（最省算力的一案）。

**Risks & fallback**：meta-RL 在合成市場也贏不了 → 把 regime 的分離度設成可調參數，畫出「regime 可辨識度 vs. 優勢」的曲線，仍然是 insight。
**Reviewer 質疑**：「合成市場太簡單，結論不適用真實市場」→ 這正是 H2 要檢驗的；「這不就是把 PEARL 套到 finance？」→ 貢獻在**可驗證的評估協定**，不在方法本身。坦白說，**老師沒興趣 + novelty 偏 empirical**，是主要劣勢。

**最適合的 TA**：**楊可**（Meta RL）；次選 王懷志（In-context RL）。

---

## F2. Mind the Simulator Gap: How Robust Are RL Execution Agents Across Limit-Order-Book Simulators?

**Observation**：RL execution / market making 的論文大多在**單一 simulator** 內訓練和測試（ABIDES、Queue-Reactive、Hawkes LOB），有的甚至報告 Sharpe > 30 這種不真實的數字（SSRN 2025 的 Hawkes LOB market making，見 survey B.4）。2025 年 España et al. 也明確寫道：「在有內生 market impact 的微結構設定中，RL 能學到什麼仍不清楚」。

**Question**：在 simulator A 訓練的 RL execution agent，到了 simulator B（不同的背景 agent 組合／不同的 simulator 實作／歷史 LOB replay）後，相對 TWAP 和 Almgren–Chriss 的優勢還剩多少？domain randomization 或 model-based RL 能補回多少？

**Hypothesis**
- H1：in-sim 時 RL 相對 TWAP 改善 X bps 的 implementation shortfall；cross-sim 後改善量下降 ≥50%，甚至變成負值。
- H2：對背景 agent population 做 domain randomization，能回收 ≥50% 的 gap。
- H3：Model-based（學 LOB 動態 + MPC）的 cross-sim 退化程度小於 model-free。

**Motivation & Significance**：Sim-to-real 是機器人學最核心的問題（L9 Sim2Real）；金融提供了「有多個獨立實作的 simulator」這種罕見的設定，可以**量化** sim-to-sim gap。這是一個方法論問題，不只是「RL 能不能賺錢」。

**Relevance**：execution 是真正的 MDP：自己的訂單會吃掉 LOB 深度、推動價格（market impact），庫存和剩餘時間都是 state。經典解（Almgren–Chriss）假設線性衝擊，RL 有理由能做得更好，這是很明確的 RL 動機。

**MDP formulation**
- State：剩餘庫存、剩餘時間、LOB 前 k 檔價量、近期成交、spread
- Action：每個 Δt 的下單量（佔剩餘量的比例）＋ 類型（market / limit 於第 j 檔）
- Reward：−(執行價 − arrival price)·量 − 未完成的懲罰（implementation shortfall）
- Transition：simulator（ABIDES 的背景 agent ／ JAX-LOB replay）

**Method**：PPO/SAC（model-free）、domain randomization over agent mix、model-based（學 dynamics + MPC，或 Dreamer-lite）、offline-to-online（先用 replay 資料 BC/CQL，再 online fine-tune）。

**Baselines**：TWAP、VWAP（如果有成交量曲線）、Almgren–Chriss、立即全部市價單。

**Environment & Data**：ABIDES-Gym `[amrouni2021abidesgym]`（不同背景 agent 組合 A/B）＋ JAX-LOB `[frey2023jaxlob]` 搭配 LOBSTER sample replay ＋（加分項）MarS `[li2025mars]`。

**Evaluation**：train × test 的 simulator 矩陣（3×3）；≥5 seeds；每格報告 IS（bps）mean ± CI；相同 env-step 預算。

**Expected contribution**：**Benchmark**（cross-simulator 評估協定）＋ **empirical insight**。

**Novelty / 最接近的 3 篇**
| 論文 | 差異 |
|---|---|
| Hafsi & Vittori（arXiv 2411.06389） | 在 ABIDES 內 train/test；我們做 cross-sim |
| España et al.（arXiv 2511.15262） | 在 QRM 內研究；我們跨多個 simulator 比較 |
| JAX-LOB `[frey2023jaxlob]` / ABIDES-MARL（arXiv 2511.02016） | 是工具，不是 robustness 研究 |

**Coherence check**：cross-sim 矩陣 → H1；DR → H2；model-based → H3；經典 baseline → 確保「RL 有贏」不是因為 baseline 太弱。

**6 週時程**：W1–W2 要串起兩個 simulator（**工程風險最高**，A+B），C 寫 baseline，D 寫評估 → W3 in-sim 訓練 → W4 cross-sim、DR → W5 model-based、圖表、投影片 → W6 報告。

**算力**：ABIDES 是 CPU 單執行緒、很慢（⚠️每 episode 可能要數秒到數十秒，需要實測）；JAX-LOB 在 3090 上可以大量平行。**ABIDES 那一端可能成為瓶頸** → 可行性只有 2/5。

**Risks & fallback**：ABIDES 太慢 → 改成只用 JAX-LOB，靠不同參數化（不同的 replay 日期／不同股票）造出「多個 simulator」；整合失敗 → 退成單一 simulator 中的 DR 研究。
**Reviewer 質疑**：「LOBSTER sample 只有一天，replay 也不會有 market impact 反應」→ 承認這個限制，replay 只當作「沒有反應的極端情況」，這也正是要量化的 gap 之一。

**最適合的 TA**：**尤展鴻**（Model-based / Offline RL）；次選 楊可（Offline RL）。

---

## (G3, 簡述) Offline-to-Online Collapse in Game Agents
從 Astro Party 的 replay（HW3 checkpoint 對戰產生的資料）做 BC / CQL / Decision Transformer，再 online fine-tune，診斷 L9 中老師提到的「offline policy 很難 online fine-tune」現象，並比較 Cal-QL 類修正 `[nakamoto2023calql]`。Novelty 風險：offline-to-online 已有大量研究（Cal-QL、IQL 等），遊戲 domain 本身的新意不夠，所以只列為備註。TA：楊可／楊智翰。

---

## 6. 評比（1–5 分，5 = 最好；「算力需求」和「資料/環境風險」也是 5 = 最輕或最安全）

| 標準 | **G1** | G2 | F1 | F2 | (G3) |
|---|---|---|---|---|---|
| **Relevance**（真的是 MDP、RL 合理） | 5 | 5 | 3 | 4 | 4 |
| Novelty | **4** | 3 | 3 | 3 | 2 |
| Significance | 4 | 3 | 4 | 4 | 3 |
| Coherence | 4 | 4 | 4 | 4 | 3 |
| Technical contribution 潛力 | 4 | 3 | 3 | 3 | 3 |
| Soundness 可達成度 | 3 | 4 | 4 | 3 | 3 |
| Presentation（圖、demo、非專業者能否聽懂） | **5**（對戰影片、程式 vs 網路） | 4 | 3 | 3 | 3 |
| 6 週可行性 | 3 | 4 | 4 | 2 | 3 |
| 算力需求（5=最輕） | 3（LLM 推論） | 4 | 5 | 3 | 4 |
| 老師／TA 興趣契合 | **5**（老師的 LLM-GS） | 4 | 2 | 3 | 3 |
| 資料／環境風險（5=最安全） | 3（需確認 HW3 可延伸） | 4 | 4 | 2 | 3 |
| **合計 /55** | **43** | **42** | 39 | 34 | 34 |

## 推薦

**⭐ 主打：G1**
1. **最貼近老師的研究**（Programmatic RL + LLM；LLM-GS 是老師 ICLR 2025 的論文），能抵銷「老師對 game AI 沒興趣」的劣勢：遊戲只是 testbed，研究問題是「程式表示 vs. 神經表示的泛化」。
2. Novelty 有清楚的一句話：*"Prior LLM-code-policy work shows comparable performance and interpretability; we are the first to test, under matched interaction budgets and controlled observations, whether code policies actually generalize better to unseen opponents."*（⚠️「first」要在 W1 再做一次文獻檢查才能寫進報告；投影片先寫 "to our knowledge"）
3. Presentation 很好做：對戰影片，加上「一段 30 行的程式打敗黑盒網路 / 或被打敗」的對照，guest reviewer 一看就懂。
4. 工程風險可以控制：環境和 PPO 都是現成的，還可以 fallback 到 G2。

**🛟 備案：G2**：與 G1 共用 80% 的基礎設施（對手池、held-out 協定、exploiter 評估），工程風險最低。缺點是 novelty 較弱，需要靠「預警指標」撐起來。

**如果最後選 Finance（建議 F1 > F2）**，要把「老師沒興趣」轉成方法論貢獻：
- **不要**把題目包裝成「RL 能不能賺錢」，要說成「**在 ground truth 已知的非平穩環境中，meta-RL 的 adaptation 是否可驗證？**」。金融只是「真實但 ground truth 未知」的壓力測試。
- 把 Soundness 做成賣點：PBO、Deflated Sharpe、walk-forward、合成控制組。這些是大多數 RL-finance 論文都沒做到的，也能讓不懂金融的 reviewer 聽懂「我們在對抗 overfitting」。
- 對應課程主旨 *"Goals and values change over time"*。
- F2 的 Relevance 較強（有 market impact，是真正的 MDP），但工程風險太高，6 週內不建議。

## 跟組員對照
這份文件提供了 4（+1）個 proposal。如果組內規定「每人至少一個 proposal」，建議分配為：A→G1、B→G2、C→F1、D→F2（或 G3），各自在組內簡報時負責說明並接受質疑。
