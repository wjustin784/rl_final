# 簡報大綱（Survey 組內分享／11/19 Proposal／第一次 TA Meeting）

> 依 `FINAL_PROJECT_PLAN.md` 第 7 節產出。**投影片上的文字用英文**，〔〕內是給做投影片的人的中文備註。
> 所有投影片：16:9 Google Slides、每頁一個重點、第一句就是結論、字級 ≥ 24pt（標題 ≥ 36pt）。

---

# Part 1. Survey Deck（組內分享用，16 頁）

### Slide 1 — Title
- **RL for Game AI × Finance: Survey & Proposal Candidates**
- Team ⟨組名⟩ · ⟨日期⟩
- 〔副標：一句話結論 "Both are allowed — but only as testbeds for a methodological RL question."〕

### Slide 2 — Constraints that shape everything
- Prof. Sun: *"I am NOT very interested in game AI, … trading and finance"* (L9 p.4)
- Novelty counts if: new domain / new question on existing method (Tips p.13)
- 6 weeks · 3× RTX 3090 · ≥3 seeds + CI · equal env-step budget
- Guest reviewers are **non-RL** experts
- 〔圖：四個限制的 icon 排一列〕

## A. Game AI（Slides 3–8）

### Slide 3 — Game AI keyword map
- Self-play → FSP → PSRO → League (population axis)
- MCTS + RL: AlphaZero → MuZero → Gumbel MuZero (planning axis)
- Opponent modeling · ZSC · ad hoc teamwork (generalization axis)
- Programmatic / LLM code policies (representation axis) ← *new in 2025–26*
- 〔圖：2D 關鍵字地圖，x = 單 agent ↔ 多 agent，y = neural ↔ programmatic；把 01_survey A.2 的 28 個詞放上去〕

### Slide 4 — Milestones timeline (2015–2025)
- DQN '15 → AlphaGo '16 → AlphaZero '18 → Libratus/Pluribus '18–19 → AlphaStar/OpenAI Five '19 → MuZero/Agent57 '20 → GT Sophy/DeepNash/Cicero '22 → DreamerV3 (Nature) '25
- Common thread: **massive compute + self-play/population**
- 〔圖：橫向時間軸；每個節點放遊戲 icon 和「方法」一行字〕

### Slide 5 — 2024–2026 trends
- LLM agents play games — still fail at NetHack (BALROG, ICLR'25)
- **LLMs write policy code**: LLM-GS (ICLR'25, *Sun lab*), LLM-PSRO (IJCAI'25), CSRO (AAMAS'26)
- Generative game engines: GameNGen (ICLR'25), Genie (ICML'24 Best Paper)
- Human-like / strength-adjustable AI: Wu lab (ICLR'25 ×2, NeurIPS'25)
- 〔圖：4 格，每格一張論文主圖的截圖並附出處〕

### Slide 6 — Benchmarks & feasibility on one 3090
- ✅ Craftax (1B steps < 1 h), MiniHack, MicroRTS, OpenSpiel, Overcooked, Astro Party (ours)
- ⚠️ Procgen (~1 day/game), Melting Pot
- ❌ MineDojo, full StarCraft/Dota
- 〔圖：01_survey A.5 表格的精簡版，用紅黃綠標示〕

### Slide 7 — Evidence: opponent overfitting is real (and silent)
- Ours (HW3): PPO 85% / 82% vs. training bots, drops vs. new styles
- Territory Paint Wars '26: win rate vs. random 73.5% → 21.6%, self-play metric shows nothing
- SMAC-Hard '24: default opponents too narrow → overfit
- 〔圖：我們自己 HW3 的「訓練對手 vs. 新對手」勝率長條圖（要補跑新對手）〕

### Slide 8 — Game AI open problems (6-week sized)
- Do code policies generalize better to **unseen opponents**? (no controlled study)
- How much opponent diversity is enough at small compute?
- Offline replay → online fine-tune collapse
- 〔每一點右邊標對應的 proposal：G1 / G2 / G3〕

## B. Finance（Slides 9–14）

### Slide 9 — Finance keyword map
- Tasks: portfolio · execution · market making · hedging
- Classic solutions: Markowitz, Almgren–Chriss, Avellaneda–Stoikov, Deep Hedging
- Challenges: non-stationarity, transaction cost, market impact, backtest overfitting
- 〔圖：任務（列）× 是不是真的 MDP（action 影不影響未來）矩陣〕

### Slide 10 — Is it really an MDP?
- Price-taker portfolio: action ≠> future price → nearly a **contextual bandit**
- Execution / market making: your orders move the book → **true MDP**
- Takeaway: we must add costs/impact or pick execution
- 〔圖：兩個小 MDP 圖對照，箭頭 a_t → s_{t+1} 有或沒有〕

### Slide 11 — Milestones & surveys
- Moody & Saffell '01 → Nevmyvaka '06 → Deep Hedging '19 → ABIDES '20 → FinRL '21 → Hambly et al. survey '23 → JAX-LOB, TradeMaster '23
- 〔時間軸，標出 3 個 simulator / 3 個框架〕

### Slide 12 — 2024–2026 trends
- Generative market simulators: MarS (ICLR'25)
- LLM signals + RL: FinRL Contest 2025, TradingAgents (workshop)
- Regime-aware / meta-adaptive portfolios: MARS, ReCAP (2025–26 arXiv)
- Execution in realistic LOB models (QRM, ABIDES-MARL, 2025)
- 〔標註：大多是 arXiv → 這個領域主會議論文很少〕

### Slide 13 — Why most "RL makes money" papers fail
- Try N configs, report the best → inflated Sharpe (Deflated Sharpe, PBO)
- Single historical path · look-ahead · survivorship · no transaction cost
- Weak baselines: always include **1/N, buy-and-hold, TWAP, Almgren–Chriss**
- 〔圖：模擬示意「N 個隨機策略中最好的 Sharpe 會隨 N 上升」的曲線（用純隨機策略自己畫，不要引別人的圖）〕

### Slide 14 — Data, simulators & open problems
- Data: yfinance (no redistribution), LOBSTER samples, crypto APIs
- Sims: ABIDES (slow CPU), JAX-LOB (GPU), MarS
- Gaps: verifiable adaptation (F1) · sim-to-sim gap (F2)

## Proposals（Slides 15–16）

### Slide 15 — Four candidates at a glance
- G1 Code vs. Weights (unseen opponents) — TA 尤展鴻
- G2 Opponent diversity & early warning — TA 王懷志
- F1 Verifiable regime adaptation — TA 楊可
- F2 Sim-to-sim gap in execution — TA 尤展鴻
- 〔圖：02_proposals 第 6 節的評分表做成 heatmap〕

### Slide 16 — Recommendation & decisions needed
- **Main: G1** (closest to Prof. Sun's LLM-GS; strong demo), **Backup: G2** (shares 80% infra)
- Finance option: F1 framed as non-stationarity methodology
- Decide today: (1) G1 or not (2) who writes held-out bots blind (3) LLM: local vs. API

---

# Part 2. 11/19 Proposal Pitch（5 分鐘、6 頁，主打 G1）

> 原則：one figure, one idea；背景只放 1 頁；每頁第一句就是重點。時間分配大約 0:30 / 1:00 / 0:40 / 1:30 / 0:50 / 0:30。

### Slide P1 — Title（0:30）
- **Code vs. Weights: Do LLM-Written Policies Generalize Better to Unseen Opponents?**
- Group ⟨#⟩ · ⟨組名⟩ · ⟨成員 A, B, C, D⟩
- 〔背景圖：Astro Party 遊戲截圖，左半邊放一段 Python 程式、右半邊放神經網路圖示〕

### Slide P2 — Observation → Question（1:00）
- **Our PPO agent wins 85% against bots it trained on — and much less against new ones.** 〔⟨填 HW3 新對手勝率⟩〕
- LLM-written code policies are interpretable and sample-efficient — but nobody has tested whether they generalize to **unseen opponents** under a fair budget
- **Question:** With matched observations and interaction budgets, do code policies generalize better than neural policies?
- 〔圖：一張長條圖，兩組 bar：train opponents vs. held-out opponents，PPO 那一組明顯下降〕

### Slide P3 — Background & baselines（0:40）
- Neural: PPO + self-play / opponent pools (PSRO, league)
- Code: LLM-GS (ICLR'25), LLM-PSRO (IJCAI'25), CSRO (AAMAS'26) — single-agent or turn-based; focus on strength & interpretability, **no matched-budget code-vs-neural generalization test** (to our knowledge)
- Caution: Rajabpour et al. '25 — past "programs generalize better" results were confounded
- 〔一張三欄表：Method / Multi-agent? / Held-out opponents? / Matched budget? → 我們那一列全打勾〕

### Slide P4 — Method sketch + hypotheses（1:30）
- LLM writes Python policy → play → feedback → revise (+ code-space PSRO-lite)
- Hybrid: LLM skeleton, RL-tuned parameters
- Held-out pool: blind-written bots · other-seed PPO agents · trained exploiters
- **H1:** generalization gap ≥10 pp smaller for code policies
- **H4 (control):** give PPO the same symbolic observations → is the gap from *representation* or *observation*?
- 〔圖：pipeline 流程圖：LLM → code → env rollouts → summary → LLM 的循環，下方是 PPO 分支，兩者匯入「held-out arena」〕

### Slide P5 — Expected contributions（0:50）
- **Empirical insight:** first controlled test of code vs. neural policies under opponent shift (to our knowledge)
- **Benchmark:** open-source Astro Party + held-out opponent protocol; replicated on a public env (MicroRTS)
- **Soundness built in:** 5 seeds, 95% CI, equal env-steps (program evaluation rollouts counted)
- A negative result is also informative: "the generalization advantage of LLM code policies is overstated"

### Slide P6 — Plan（0:30）
- 6-week timeline (one row per member) · 3× RTX 3090 sufficient · fallback: opponent-diversity study (G2)
- 〔Gantt 圖；最後一行寫 "Thank you — questions?"〕

## 講稿（English, ~620 words, ~5 min）

> **[P1]** Hi everyone, we are Group ⟨#⟩. Our question is simple: when an AI faces an opponent it has never seen before, is it better to have a neural network, or a short program written by a language model?
>
> **[P2]** Here is what started this. In our homework, we trained a PPO agent for a two-player space-combat game called Astro Party. Against the two scripted bots it trained on, it wins about eighty-five percent of the time. But when we put it against opponents with a different style, its win rate drops sharply. The agent did not learn to play the game. It learned to beat those particular two bots. This is called opponent overfitting, and recent papers show it often happens silently: the training curves look perfect while generalization collapses.
>
> Meanwhile, a new line of work in 2025 and 2026 uses large language models to write policies as code, including LLM-guided search from this lab, LLM-PSRO, and Code-Space Response Oracles from DeepMind. These programs are readable and need few interactions. But no one has asked the obvious question: do they generalize better to unseen opponents when the comparison is fair? So our question is this: with the same observations and the same interaction budget, do code policies generalize better than neural policies?
>
> **[P3]** Briefly, on prior work. Neural agents usually handle opponent diversity with self-play or population methods like PSRO, which need a lot of compute. Code-policy papers so far study single-agent tasks or turn-based games and focus on strength and interpretability. To our knowledge, none measures the generalization gap of code versus neural policies under the same budget in a real-time game. We also take a warning seriously. A 2025 study showed that earlier claims that programs generalize better were partly caused by uncontrolled factors, such as giving programs cleaner observations. Our design controls for exactly that.
>
> **[P4]** Here is our method. On one side, a language model writes a Python policy, watches a summary of how it played, and revises it. We also run a small population version, where the model writes a best response against a mix of earlier programs. A hybrid variant keeps the model's program structure but tunes its numeric parameters with reinforcement learning. On the other side, we train PPO with three opponent setups: a single bot, a mix of bots, and self-play.
>
> The key is evaluation. A teammate who never sees the prompts writes a set of new opponent bots, and we freeze them in week two. We also test against PPO agents from other seeds, and against an exploiter trained specifically to beat each final policy.
>
> We have two main hypotheses. First, the generalization gap, meaning training win rate minus held-out win rate, will be at least ten percentage points smaller for code policies. Second, as a control, if we give PPO the same symbolic observations, that difference should shrink, which tells us how much of the effect comes from the representation and how much from the inputs.
>
> **[P5]** What will we contribute? First, to our knowledge, the first controlled test of code versus neural policies under opponent shift. Second, an open benchmark: the game plus a held-out opponent protocol, replicated on a public environment, MicroRTS. Third, sound evaluation: five seeds, ninety-five percent confidence intervals, and equal environment-step budgets, where every rollout used to select a program counts against the budget. And if the hypothesis turns out to be false, that is also useful, because it means the generalization claims for LLM-written policies are overstated.
>
> **[P6]** Our plan fits in six weeks on three 3090 GPUs, with one workstream per member. If the language-model side stalls, we fall back to a systematic study of opponent diversity using the same infrastructure. Thank you, we are happy to take questions.

〔字數約 620，正常語速 5 分鐘左右；排練時用碼表，P4 最容易超時〕

## Reviewer 可能問的問題與回答

| # | Question | Answer（英文，口頭可直接講） |
|---|---|---|
| 1 | *Isn't this just applying LLM-PSRO to another game?* | No. LLM-PSRO and CSRO study turn-based games and focus on strength and interpretability; to our knowledge, neither compares the generalization gap of code vs. neural policies at a matched budget. Our contribution is the controlled generalization study, including the observation control (H4), not a new game. |
| 2 | *The LLM may have seen similar game code — isn't that cheating?* | That is part of what we measure. We include an ablation that obfuscates API names (prior MicroRTS work found LLMs rely heavily on names), separating prior knowledge from representation. |
| 3 | *How is the comparison fair if LLM calls cost compute?* | We match environment steps, counting evaluation rollouts, and separately report LLM tokens and GPU hours, so readers can judge both costs. |
| 4 | *Astro Party is your own environment — why trust it?* | We replicate the main result on MicroRTS, a public benchmark with existing scripted bots, and we will open-source Astro Party and the protocol. |
| 5 | *What if code policies are just weaker overall?* | That is H2, and we expect it. We also compare at matched training win rates by stopping PPO checkpoints at the same in-distribution strength, so the gap is compared fairly. |

---

# Part 3. 第一次 TA Meeting（11/19 前，30 分鐘，約 6 頁）

### T1 — Team & status (2 min)
- Members & roles · HW3 assets (Astro Party PPO 85/82%, 2048 DQN)
- Surveyed: Game AI & Finance → 4 candidates

### T2 — Candidates at a glance (5 min)
- G1 / G2 / F1 / F2 one-liners + score heatmap (from proposals §6)
- Our ranking: G1 > G2 > F1 > F2

### T3 — G1 in one slide (5 min)
- Observation → Question → H1/H4 → held-out protocol
- Closest work: LLM-GS, CSRO, Rajabpour et al.

### T4 — Backup & finance option (3 min)
- G2 shares infra; F1 = "verifiable adaptation" framing

### T5 — Key questions for the TA (10 min) ← **重點頁**
1. **Is extending our HW3 Astro Party environment acceptable** for the final project (Tips p.13 "no reuse")? If not, is MicroRTS alone OK?
2. Game vs. finance: which do you think better fits Prof. Sun's expectations, given L9 p.4?
3. For G1: is it acceptable to **count LLM calls separately** from env steps, or should we normalize by wall-clock/GPU-hours too?
4. Is a likely **negative result** (H1 false) acceptable as the main contribution?
5. LLM access: any course/lab guidance on using commercial APIs vs. local open-weight models?
6. Is one public environment enough for "credibility", or do you expect two?

### T6 — Next steps & deadlines (2 min)
- 11/18 23:59 Google Slides link → TA (Slack)
- 11/19 pitch (1 presenter, 5 min) · W12 Prof. meeting
- 〔會議後 24 小時內在組內頻道貼出 TA 回覆的會議紀錄〕
