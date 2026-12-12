# RL Final Project 前期研究計畫：Game AI × Finance 的 Survey 與 Proposal

> 這份文件要整份貼給網頁版的 Claude（有 web search / deep research 的那個），請它接手做深入研究。
> 下面的課程規定都是從課程講義 PDF 直接讀出來的，頁碼已標在括號裡。
> L0 = Lecture 0 Course Introduction；**Tips = 「RL Course Final Project Tips Fall 2026」**（W10 發的投影片，規定以這份為準，因為比較新）。

---

## 0. 給網頁版 Claude 的任務說明（Context）

我是台大電機所「強化學習 RL（115-1, Fall 2026, 授課：孫紹華 Shao-Hua Sun）」的學生，現在開始做期末專題。
組員提出的要求是：

> 下次討論前，每個人針對 **RL application: game AI** 和 **RL application: finance** 兩個方向做 survey（關鍵字、最新研究、related works），整理成簡報分享；每人至少提出一個 proposal，跟助教討論後再決定採用誰的。

**請你做三件事：**
1. 分別對 Game AI 和 Finance 兩個方向做有引用來源的深入 survey（第 4 節）。
2. 寫出 **2 個 Game AI proposal + 2 個 Finance proposal**，用本課程的評分標準去評估，最後推薦一個（第 5、6 節）。
3. 產出可以直接拿去做投影片的內容：簡報大綱、每頁要點、需要的圖表（第 7 節）。

**今天是 2026-11-15。投影片要在 11/18 23:59 前交，Proposal 在 2026-11-19 發表**。從 proposal 到報告截止只有約 6 週，所以每個想法都要在 6 週內做得完。

---

## 1. 課程期末專題規定（已核對講義原文）

| 項目 | 配分 | 時間 / 內容 | 出處 |
|---|---|---|---|
| 和 TA、老師 meeting | 5 | 共 5 次，每次 1 分：TA ×3（W10–11、W13、W15，每次 30 分鐘），老師 ×2（W12、W14，每次 15 分鐘）；依出席和討論品質評分，**遲到會扣分**；**第一次 TA meeting 要排在 11/19 之前** | L0 p.26, p.32；Tips p.3, 39, 51 |
| **Proposal** | **10** | **W11，11/19（四）**，**1 位 presenter、5 分鐘**，內容是「observation、question、hypothesis」；由 **guest reviewers**、TA 和老師評分；當天必須出席 | L0 p.44；Tips p.28 |
| Proposal 投影片 | — | **Google Slides，16:9**，開放存取連結要在 **11/18（三）23:59 前**用 Slack 傳給負責的 TA，由 TA 合併所有組的投影片 | Tips p.30 |
| Presentation | 15 | W16，12/24（四），1 位 presenter、5 分鐘；投影片 12/23 23:59 前交 | Tips p.33, 35 |
| Report **and Code** | 20 | 12/30（三）23:59 截止，英文，**NeurIPS 2026 LaTeX**（設定成 preprint，不用附 checklist），正文最多 9 頁（不含 references，appendix 不限頁數）；**code 也會被評分** | Tips p.9, 52 |

- 組隊：**4 人一組**，W9 已截止（L0 p.30）。
- 專題目標：培養研究能力，包含 survey、brainstorm、實作、實驗設計、診斷與解釋結果、書面與口頭報告（L0 p.30）。
- **評分標準（Tips p.10–17, 29, 34，這版比 L0 p.31 細）**：

  | 標準 | Proposal | Final Pres. | Report | 重點 |
  |---|---|---|---|---|
  | **Relevance** | ✓ | ✓ | ✓ | **這真的是 MDP 嗎？RL 是最合理的做法嗎？** |
  | Novelty | ✓ | ✓ | ✓ | 新的問題、觀點、假設或方法；跟既有研究的差別。✅ 算數的有：「改良既有論文的某個元件」、「**把 RL 用在新環境或新領域**」、「對既有方法提出新的問題」。❌ 不行的有：在既有環境上套既有方法、**重做 conference/arXiv 上已有的研究**、**重用其他課程的作品** |
  | Significance | ✓ | ✓ | ✓ | 為什麼值得研究？例如「解決實際問題」好過「小資料集上 +0.5%」 |
  | Coherence | ✓ | ✓ | ✓ | 動機和方法要能接上，**每個設計都在解決你自己提出的問題**。反例：宣稱要做 generalization，卻只訓練 single-task policy |
  | Presentation | ✓ | ✓ | ✓ | 不要花 5 分鐘講背景；簡潔、有自信、準時結束 |
  | Technical Contribution |  | ✓ | ✓ | 可以是 method、tool、benchmark 或 **empirical insights**（系統性實驗、ablation）。反例：「在標準 Gym 上跑 PPO」、「調既有環境的 reward」 |
  | Soundness |  | ✓ | ✓ | **至少 3 個 seed，並報告 mean 與 confidence interval**；每個方法給**相同的 env-step 和 tuning budget**；baseline 也要調參 |
  | Clarity |  |  | ✓ | 可以重現；**不熟這個領域的人也看得懂** |
- **Guest reviewers**（Tips p.18）會給 proposal 和 final presentation 評分，他們的專長可能是 CV、LLM、speech、multimodal、robotics 等。→ **proposal 必須讓非 RL、非 game/finance 背景的人也能聽懂，並覺得重要。**
- 課程主旨（Tips p.7）：*"Don't overfit to a single objective. Goals and values change over time. The ability to learn, decide, and adapt is transferable."* 跟泛化、適應、非平穩這幾個主題相關的 proposal 會比較契合。
- 每組會依題目分配一位 TA，W10 前要 brainstorm 並定案（L0 p.32）。
- 品質夠好的專題，老師可能指導 1–2 組投稿 ICML / RLC / NeurIPS / CoRL（L0 p.34）。

### ⚠️ 重要策略資訊
- **老師在 Lecture 9 p.4 原文寫道：** *"I am NOT very interested in game AI, self-driving cars, trading and finance, … "*，他的研究方向是 robot learning，結合 RL、program synthesis、generative models 和 foundation models。
  → 兩個方向都**不是**老師偏好的主題。不過 Tips p.13 明確把「把 RL 用在新環境或新領域」列為 novelty 的一種，所以 application 本身沒問題；**問題在於「既有方法 + 既有環境」**。Proposal 必須帶出一個方法論層面的 RL 研究問題或假設，並對應到課堂教過的進階主題（見第 2 節）。
- **Final project TA 和各自的專長**（已用 Tips p.5 的投影片截圖核對；L0 p.39 的文字抽取有錯位，以這份為準）：
  - 尤展鴻：Model-based Planning、Model-based RL、Offline RL、**Programmatic RL、LLMs**
  - 楊可：Offline RL、**Meta RL**、Zero-shot RL、Generative Models
  - 王懷志：In-context RL、**Multi-agent RL**、Skill-based RL、Reward Labeling
  - 林辰宇：Skill-based RL、VLA、Agentic Robot System
  - 楊智翰：Imitation Learning、Offline RL、VLA Policy
  → 每組會分配到一位 TA（之前可以填前 3 志願，但不保證分到；表單 11/12 已截止，Tips p.2–3）。每個 proposal 都要寫出最適合哪位 TA；**如果我們組已經被分到某位 TA，就優先考慮跟他專長相符的題目。**
- **跟主題相關的 guest lecturers**（W12–15，L0 p.24, p.37）：Ti-Rong Wu（中研院，game AI / AlphaZero 類方法，例如 MiniZero，**請查證**）、Aleksei Petrenko（Apple，Sample Factory / VizDoom 等高吞吐量 RL，**請查證**）、Ping-Chun Hsieh（NYCU，RL 理論 / bandits，**請查證**）。如果題目和他們的研究有關，可以當作亮點。

---

## 2. 課程已教過的內容（proposal 要能對應到這些）

- L1–L7：MDP、DP、MC、TD、Value Function Approximation、Policy Gradient。L1 p.15/18/28 把 **portfolio management**（reward = 損益）和 **trading / poker** 當作 POMDP 的例子。
- L8：DQN → Rainbow（Double、PER、Dueling、Distributional、Noisy、n-step）、DDPG/TD3/D4PG、A2C/A3C、TRPO、PPO、SAC、SB3。老師的 two cents（p.116）：「我常用 PPO & SAC；**algorithm 不是重點，要小心 formulate MDP（state/action space、reward、transition）**」。
- L9 進階主題（各段的 "My Two Cents" 是老師的觀點，請善加利用）：
  - Exploration（ICM、RND，例子是 Montezuma、Mario）；Unsupervised RL（APT、DIAYN、URLB）
  - Multi-task RL（Distral、Soft Modularization、QMP）
  - Meta-RL（RL²、MAML、ProMP、PEARL）
  - Model-based RL（Dyna、ME-TRPO、World Models、Dreamer、Sim2Real）
  - **Programmatic RL**（VIPER、PROPEL、State Machine Policies、DSL program policies）：老師本人的研究領域
  - Hierarchical RL（Option-Critic、FeUdal、MLSH）
  - Imitation Learning（BC、GAIL、DAgger、Diffusion Policy）
  - Skill-based RL（SPiRL、SkiMo、SiMPL）
  - Offline RL（CQL、Decision Transformer）。老師批評 D4RL 是人造的 benchmark，也指出 offline 學到的 policy 很難 online fine-tune
  - LLMs + RL（SayCan、BOSS、Voyager/Minecraft、Generative Agents）。老師認為「LLM 和 RL 應該形成 feedback loop」
  - RLHF（Deep RL from Human Preferences、PPO-RLHF、DPO、DDPO）

---

## 3. 我們組手上的資源

- **算力**：3 張 RTX 3090（24 GB）的共用伺服器，加上 CPU。無法跑大規模 self-play（例如 AlphaStar 那種規模）。 我們實驗室還有pro6000 但是不一定能用 要共用
- **HW3 已完成的環境與經驗**（Stable-Baselines3 + Gymnasium）：
  - **Astro Party**：1v1 俯視角太空對戰遊戲。擊毀飛船後駕駛員會彈出，殺死駕駛員才算獲勝；有兩個 scripted 對手 `rusher_bot` 和 `sniper_bot`。我已經用 PPO 和自訂的 forecast policy 訓練出強力的 checkpoint，對 Rusher / Sniper 的勝率約 85% / 82%。另外累積了大量實驗經驗：paired-seed 評估、deterministic 和 stochastic 動作之間的落差、對手過擬合等。
  - **2048**：單人遊戲，用 DQN / Double DQN。
  - 這兩個環境可以直接當 Game AI proposal 的 testbed，大幅降低工程風險（Tips p.81 也建議「盡量用現成的環境或 codebase」）。如果是你自己提出的 proposal，請評估「用 Astro Party」和「用公開 benchmark」各自的優缺點：公開 benchmark 可信度較高，自家環境門檻較低。
  - ⚠️ Tips p.13 說「不要重用其他課程的作品」。HW3 屬於同一門課，但期末專題直接延伸作業內容是否可以接受，**需要先問 TA**。另外，只是把作業成績練高不算研究貢獻，必須提出新的研究問題。

---

## 4. 研究任務 A／B：兩個方向的 Survey

每個方向請用同樣的結構產出內容，**每個論點都附上真實的論文連結（arXiv / 會議頁面）**，並清楚區分 2024–2026 的新研究和經典研究。

**Survey 方法（照 Tips p.20–25 的建議）：**
- 兩個方向都屬於 **application-centric** 的 survey，要走這條推理鏈：領域 → 要解決的任務 → 現有方法 → **State / Action / Reward 怎麼定義？真的是 MDP 嗎？** → 現有方法的限制 → 我們可以問的新問題。（Tips 的範例鏈：Robotics → Control → Planning/IL → MDP? → 不需要 demo 或完美模型 → Reward crafting/Safety → 怎麼自動產生 reward label？）
- 也可以搭配 method-centric 的角度，例如：某方法家族有什麼問題 → A 和 B 方法沒有統一框架 → 能不能統一。
- 優先引用**主會議論文**（NeurIPS / ICML / ICLR，以及 RLC 等 RL 專門會議）；workshop 論文只當作點子來源，實驗結果要保守看待。
- 先找 survey / tutorial 論文和各論文的 related work、open questions 段落。

### A. RL for Game AI
1. **關鍵字表**（20–30 個，附一句話說明）：例如 self-play、league training、PSRO、population-based training、Nash / exploitability、CFR、MCTS + RL（AlphaZero、MuZero、Gumbel MuZero）、opponent modeling、zero-shot coordination、ad-hoc teamwork、curriculum、procedural generation、game-playing LLM agents、world models for games……
2. **里程碑工作**：DQN/Atari、AlphaGo/Zero、MuZero、AlphaStar、OpenAI Five、Pluribus/Libratus、DeepNash（Stratego）、Cicero（Diplomacy）、GT Sophy、Agent57、DreamerV3（Minecraft diamond）等。每個用一行說明：用了什麼方法、解決了什麼問題。
3. **2024–2026 最新趨勢**：例如 LLM agents 玩遊戲、world model / generative game engine（如 GameNGen、Genie 系列）、programmatic / LLM 生成 policy、大規模 open-ended learning、少量 compute 的 self-play、human-like / 風格化 AI、遊戲測試 / 平衡性設計。請自行搜尋並補上實際存在的新研究。
4. **常用環境 / benchmark**（並註明在單張 3090 上的可行性）：ALE/Atari、Procgen、Crafter/Craftax（JAX）、NetHack/MiniHack、MicroRTS、PettingZoo、OpenSpiel、Melting Pot、Overcooked、VizDoom、Pokémon Showdown、MineDojo 等。
5. **Open problems**：可以讓 4 人團隊在 6 週內做出貢獻的缺口。

### B. RL for Finance
1. **關鍵字表**：portfolio optimization、optimal execution（Almgren–Chriss）、market making（Avellaneda–Stoikov）、limit order book（LOB）、hedging / deep hedging、risk-sensitive RL（CVaR）、distributional RL in finance、non-stationarity / regime shift、transaction cost、slippage、backtest overfitting、look-ahead / survivorship bias、agent-based market simulation、offline RL on historical data……
2. **里程碑與綜述**：例如 Deep Hedging（Buehler et al.）、FinRL 系列、ABIDES、TradeMaster、JAX-LOB、Hambly et al. 的 RL in finance survey 等。**請自行查證並補充。**
3. **2024–2026 最新趨勢**：LLM + RL trading agents、FinRL contests、market simulator 的進展、generative market models、foundation models for time series + RL 等。
4. **資料與環境**：免費且合法可取得的資料（yfinance、加密貨幣交易所 API、LOBSTER sample、Kaggle 等）與 simulator，並註明授權和可重現性。
5. **方法論陷阱**：說明為什麼大部分「RL 賺錢」的論文不可信，包括 backtest overfitting、train/test 切分方式、手續費、benchmark（buy-and-hold、等權重、mean-variance）等。**這直接影響 Soundness 的分數**，proposal 必須有對策。
6. **Open problems** 和 6 週內可以做的缺口。

---

## 5. Proposal 種子（請研究、改良，或換成更好的想法）

這幾個想法是依「老師沒興趣純應用」的限制，刻意對應到課程進階主題和 TA 專長而設計的。請查證 novelty（有沒有人做過），並調整到真正有新意的版本。

**Game AI**
- **G1. Programmatic / LLM 合成 policy vs. neural policy 的泛化與對手魯棒性**（Programmatic RL + LLMs+RL，最貼近老師的研究）：在 Astro Party 或 MicroRTS 上，讓 LLM 生成並迭代修正 programmatic policy（DSL 或 Python），和 PPO 比較對「訓練時沒見過的對手」的泛化能力、可解釋性與 sample efficiency。可能的 TA：尤展鴻。
- **G2. 小算力下的 opponent-diverse 訓練與 exploitability**（Multi-agent RL）：在 HW3 的 Astro Party 中，我們觀察到 PPO 容易過擬合 scripted bot。可以比較 self-play、fictitious self-play、PSRO-lite、population + opponent modeling，衡量對 held-out 對手的勝率和 exploitability。可能的 TA：王懷志。
- （可選）G3. 從 replay 做 Offline RL / Decision Transformer，再 online fine-tune 的困難（直接回應老師的 Offline RL two cents）。

**Finance**
- **F1. Regime-adaptive trading / portfolio 的 Meta-RL / in-context RL**：用 PEARL-style 的 context 推論市場 regime，在嚴格的 walk-forward 切分與交易成本下，和 PPO/SAC 以及經典 baseline 比較。這也呼應課程主旨的「Goals and values change over time」。可能的 TA：楊可（Meta RL）或王懷志（In-context RL）。
- **F2. 在 LOB simulator 中用 model-based RL 或 offline-to-online 做 market making / optimal execution**：用 ABIDES 或 JAX-LOB 之類的 simulator，研究 sim-to-real 的落差（對應 L9 的 Sim2Real 與 Offline RL 討論）。可能的 TA：尤展鴻（Model-based / Offline RL）或楊可（Offline RL）。
- （可選）F3. 從歷史交易員行為做 reward learning / preference-based RL（對應 RLHF 與 reward labeling）。可能的 TA：王懷志（Reward Labeling）。

**每個 proposal 請用以下欄位撰寫（約 1 頁）：**
Title／**Observation**（我們觀察到什麼現象或缺口）／**Question**（研究問題，1–2 句）／**Hypothesis**（可以被證偽的假設）／Motivation & Significance（為什麼重要，要讓非 RL 背景的 reviewer 也聽得懂）／**Relevance**（為什麼這是 MDP、為什麼 RL 比監督學習或規則式方法更合理）／MDP formulation（state、action、reward、transition）／Method／Baselines／Environment & Data（優先用現成的 codebase）／Evaluation（**≥3 seeds、mean ± CI、每個方法相同的 env-step 和 tuning budget**，paired comparison）／Expected contribution（標明屬於 method、tool、benchmark 或 empirical insight 哪一類）& novelty（列出最接近的 3 篇 related work 並說明差異，**確認不是在重做既有研究**）／Coherence check（每個設計元件分別解決哪個問題）／6 週時程（4 人分工）／算力估計（單張 3090 是否可行）／Risks 與 fallback plan（Tips p.81 提到 negative result 也有價值）／最適合的 TA。

---

## 6. 評比與推薦

做一張比較表，列出所有 proposal，以 1–5 分評估：
**Relevance**、Novelty、Significance、Coherence、Technical Contribution 潛力、Soundness 可達成度、Presentation（能不能做出好看的圖和 demo，非專業的 guest reviewer 能不能聽懂）、6 週可行性、算力需求、和老師 / TA 興趣的契合度、資料 / 環境風險。

接著**推薦一個主打案和一個備案**，並說明理由。也請誠實指出：如果最後選 finance，要怎麼把「老師沒興趣」的劣勢轉成方法論上的貢獻。

---

## 7. 交付格式

1. **Survey 簡報大綱**（組內分享用，約 12–16 頁）：A、B 兩個方向各約 6 頁（關鍵字地圖、里程碑時間軸、最新趨勢、benchmark 表、open problems），加上 proposal 總覽 2–3 頁。每頁附 3–5 個要點和建議的圖表。
2. **5 分鐘 proposal 發表大綱**（11/19 用，約 5–6 頁，16:9 Google Slides）：針對推薦的主打案，依照 Tips p.31 的結構：
   - Title page（proposal 標題、組別編號、組名、組員）
   - Problem Statement / Motivation（observation → question）
   - Background / Existing Baselines（只放 1 頁，**不要把時間花在背景**）
   - Sketch of Proposed Method（加上 hypothesis）
   - Expected Contributions
   - 原則：one figure, one idea；每頁第一句就是重點；字體要夠大；要預留排練時間（Tips p.29, 32）。
   - 另外附**講稿**（約 600–700 個英文字，剛好 5 分鐘），以及 reviewer 可能問的 3–5 個問題和回答。
3. **References**：BibTeX 格式，之後可以直接放進 NeurIPS LaTeX 報告。**請遵守 Tips p.67–77 的引用規則**：
   - 論文有被會議或期刊接受的話，引用正式版本，不要引 arXiv 版。
   - **不要直接複製 arXiv 或 GitHub 上的 BibTeX**；不要引用 CoRR。
   - 只用這些欄位：key、title、author、booktitle/journal、year（期刊加 volume）。
4. **第一次 TA meeting 的投影片大綱**（要在 11/19 前開）：簡短 outline、兩個方向各自的候選 proposal，以及**想請 TA 給意見的關鍵問題或決策**。例如：「延伸 HW3 的環境可以嗎？」「game 和 finance 你比較推哪個？」
5. 文字用繁體中文，專有名詞保留英文；投影片的文字用英文（因為最後的報告是英文）。

**時程提醒（今天之後）**：組內 survey 分享 → 第一次 TA meeting（11/19 前）→ **11/18 23:59 交 Google Slides 連結給 TA** → **11/19 發表 proposal**。

## 8. 品質要求

- **不要捏造論文**。每篇引用都要附連結；不確定的請標「待查證」。
- 2025–2026 的新研究請實際搜尋確認，不要只靠訓練資料。
- 數字（例如勝率、Sharpe ratio）要註明出處和實驗設定。
- 對每個 proposal 都要扮演 reviewer 提出最嚴厲的質疑：例如「這不就是把 X 套到 Y 上嗎？」「沒有 baseline」「overfitting 怎麼處理？」

---

## Verification（我拿到結果後要自己檢查的事）
- 隨機抽 5 篇引用打開連結，確認論文存在、作者和年份正確。
- 每個 proposal 都有寫 MDP formulation、baseline 和 6 週分工。
- 推薦的 proposal 能說清楚它對應哪個課堂主題、哪位 TA，以及 novelty 的一句話說法。
- 跟組員對照：每個人都至少有一個 proposal。
