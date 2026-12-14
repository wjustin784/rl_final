# RL Final Project Survey：Game AI × Finance

> 依 `FINAL_PROJECT_PLAN.md` 第 4 節產出。日期：2026-11-15。
> 標記說明：🆕 = 2024–2026 新研究；📜 = 經典研究；⚠️待查證 = 作者 / venue / 數字未完整核對，引用前請打開連結確認。
> BibTeX key 對應 `references.bib`（例如 `[silver2018alphazero]`）。
> 數字一律附出處；本文件**未**自己重現任何數字。

---

## 0. TL;DR（給組員 1 分鐘版）

- **Game AI**：大規模里程碑（AlphaZero、AlphaStar、OpenAI Five、Pluribus）都已做完，我們的算力不可能跟它們比。真正適合 6 週、3×3090 的缺口有兩個：
  1. **Programmatic / LLM 生成的 policy** 在**多人對抗**中對「沒見過的對手」到底泛化得如何（2025–2026 才剛出現 LLM-PSRO、CSRO、PolicyEvolve，**沒有人在相同 env-step 預算下跟 neural policy 做受控比較**）。而且老師本人有 LLM-GS（ICLR 2025）。
  2. **小算力下的 opponent diversity**：self-play / scripted bot 造成 opponent overfitting 是公認問題，但「多少 diversity 才夠」缺系統性實證。
- **Finance**：RL 論文最大的問題是 **Soundness**，包括 backtest overfitting、look-ahead bias 和沒有算交易成本。如果要做，比較能說服人的題目是：(a) **合成的 regime-switching 市場**，因為有 ground-truth regime，能精確衡量 adaptation；(b) **optimal execution 的 sim-to-sim robustness**，有清楚的 Almgren–Chriss / TWAP baseline，也不需要「預測漲跌」。
- 老師明說對 game / finance 沒興趣（L9 p.4），所以兩個方向都要包裝成**方法論問題**：泛化、適應、programmatic policy。

---

# A. RL for Game AI

## A.1 推理鏈（application-centric，照 Tips p.20–25）

```
Game AI → 任務：對抗 / 合作 / 單人解謎
  → 現有方法：Self-play + MCTS（board）、Population/League（RTS/MOBA）、CFR（poker）、Model-free/Model-based（Atari）
  → MDP? 單人遊戲 = MDP / POMDP；多人遊戲 = Markov game（固定對手時才退化成 MDP，對手一變 transition 就變 → 非平穩）
  → 限制：(1) 算力需求巨大 (2) 對訓練對手過擬合、對新對手泛化差 (3) neural policy 不可解釋、難修改
  → 新問題：小算力下怎麼得到「對未知對手魯棒」的 policy？programmatic / LLM-written policy 能否用更少的 interaction 做到？
```

## A.2 關鍵字表（28 個）

| # | Keyword | 一句話說明 | 代表文獻 |
|---|---|---|---|
| 1 | Self-play | 跟自己（或歷史版本）對打產生訓練資料 | `[silver2018alphazero]` |
| 2 | Fictitious self-play (FSP / NFSP) | 對「歷史 policy 的平均」做 best response，理論上收斂到 Nash | `[heinrich2015fsp]` `[heinrich2016nfsp]` |
| 3 | PSRO | Policy-Space Response Oracles：維護 policy 群體，用 meta-solver 決定混合，再訓練 best response | `[lanctot2017psro]` |
| 4 | Pipeline / Neural PSRO | 平行化 PSRO、把群體放進單一網路以省算力 | `[mcaleer2020pipeline]` `[liu2022neupl]` |
| 5 | League training | AlphaStar 的 main agent + exploiter 結構 | `[vinyals2019alphastar]` |
| 6 | Population-based training (PBT) | 群體同時訓練並演化超參數 | `[jaderberg2017pbt]` `[jaderberg2019ctf]` |
| 7 | Nash equilibrium / exploitability | 最強對手能從你的 policy 拿到多少額外收益；= 0 即 Nash | `[lanctot2017psro]` |
| 8 | Approximate exploitability | 大遊戲無法精確算，用訓練 RL best-response 估計 | `[timbers2022approx]` |
| 9 | Non-transitivity | 剪刀石頭布式結構，「贏 A 贏 B 不代表贏 C」 | `[balduzzi2019openended]` `[czarnecki2020spinning]` |
| 10 | CFR | Counterfactual regret minimization，不完全資訊賽局（poker）的標準方法 | `[zinkevich2007cfr]` |
| 11 | MCTS + RL | AlphaZero 用 MCTS 做 policy improvement operator | `[silver2017alphagozero]` |
| 12 | MuZero / Gumbel MuZero | 學 latent dynamics 再在其上做 MCTS；Gumbel 版小 simulation 數也能保證 policy improvement | `[schrittwieser2020muzero]` `[danihelka2022gumbel]` |
| 13 | Opponent modeling | 推斷對手類型 / 策略並調整自身行為 | `[albrecht2018modelling]` `[foerster2018lola]` |
| 14 | Zero-shot coordination (ZSC) | 與「從未見過的隊友」合作 | `[hu2020otherplay]` `[strouse2021fcp]` |
| 15 | Ad hoc teamwork | 無預先協調的團隊合作 | `[stone2010adhoc]` |
| 16 | Curriculum / UED | 自動產生難度剛好的環境 / 對手 | `[dennis2020paired]` `[jiang2021plr]` |
| 17 | Procedural generation | 程序化生成關卡以測泛化 | `[cobbe2020procgen]` |
| 18 | Open-ended learning | 無固定終點的持續學習（XLand） | `[oel2021xland]` |
| 19 | Intrinsic motivation | ICM / RND 解 sparse reward | `[pathak2017icm]` `[burda2019rnd]` |
| 20 | World models | 在學到的模型中想像訓練 | `[ha2018worldmodels]` `[hafner2025dreamerv3]` |
| 21 | Generative game engine | 用 diffusion / autoregressive 模型「生成」可互動遊戲 | `[valevski2025gamengen]` `[bruce2024genie]` |
| 22 | Programmatic policy | Policy 是 DSL / Python 程式，可解釋、可驗證 | `[verma2019propel]` `[trivedi2021leaps]` `[liu2025llmgs]` |
| 23 | LLM code-as-policy | 用 LLM 直接寫控制程式 | `[liang2023codeaspolicies]` |
| 24 | LLM-PSRO / CSRO | 把 PSRO 的 RL oracle 換成「LLM 寫程式」 | `[bachrach2025llmpsro]` `[hennes2026csro]` |
| 25 | LLM / VLM game agents | 用 prompting 讓 LLM 直接玩遊戲 | `[paglieri2025balrog]` `[wang2024voyager]` |
| 26 | Human-like AI / strength adjustment | 讓 AI 像人、可調棋力 | `[mcilroy2020maia]` `[chen2025strength]` `[guo2025humanlike]` |
| 27 | Opponent overfitting | 只對訓練對手強，換對手就崩 | `[bansal2018emergent]` ⚠️ 另見 A.3 |
| 28 | Paired-seed evaluation / CI | 同 seed 配對比較、報告 CI（Soundness 必備） | `[agarwal2021rliable]` |

## A.3 里程碑（📜 經典）

| 年 | 工作 | 方法 | 解決了什麼 | Ref |
|---|---|---|---|---|
| 2015 | DQN (Atari) | CNN + Q-learning + replay + target net | 從像素學會 49 款 Atari | `[mnih2015dqn]` |
| 2016 | AlphaGo | 人類棋譜 SL + RL + MCTS | 擊敗職業圍棋棋士 | `[silver2016alphago]` |
| 2017 | AlphaGo Zero | 純 self-play + MCTS | 不需人類資料 | `[silver2017alphagozero]` |
| 2018 | AlphaZero | 同一演算法通吃 Go / Chess / Shogi | 通用性 | `[silver2018alphazero]` |
| 2018 | Libratus | CFR + endgame solving | 雙人無限注德州撲克勝職業選手 | `[brown2018libratus]` |
| 2019 | Pluribus | CFR + depth-limited search | **六人**撲克 | `[brown2019pluribus]` |
| 2019 | AlphaStar | League training + IL + RL | StarCraft II Grandmaster | `[vinyals2019alphastar]` |
| 2019 | OpenAI Five | 大規模 PPO self-play | Dota 2 擊敗世界冠軍 | `[berner2019dota]` |
| 2019 | Capture the Flag (FTW) | PBT + 內在 reward | 3D 多人 FPS 團隊 | `[jaderberg2019ctf]` |
| 2020 | MuZero | 學 latent model + MCTS | 不知規則也能規劃 | `[schrittwieser2020muzero]` |
| 2020 | Agent57 | Meta-controller 選 exploration 程度 | 57 款 Atari 全超越人類基準 | `[badia2020agent57]` |
| 2022 | GT Sophy | 大規模 SAC 變體 + 賽車禮儀 reward | Gran Turismo 擊敗頂尖玩家 | `[wurman2022sophy]` |
| 2022 | DeepNash | R-NaD（model-free, regularized Nash dynamics） | Stratego（巨大不完全資訊） | `[perolat2022deepnash]` |
| 2022 | Cicero | LLM + strategic planning | Diplomacy（需談判的 7 人賽局） | `[fair2022cicero]` |
| 2025 | DreamerV3（Nature 版） | World model + imagined actor-critic | 單一設定 150+ 任務；Minecraft 從零挖鑽石 | `[hafner2025dreamerv3]` |

## A.4 2024–2026 趨勢（🆕，均已搜尋確認存在）

1. **LLM / VLM agents 直接玩遊戲**：BALROG（ICLR 2025）把 BabyAI、Crafter、TextWorld、Baba Is AI、MiniHack、NetHack 統一成 benchmark；結果是 LLM 在 NetHack / MiniHack 幾乎沒有進展，而且加上視覺輸入反而常常變差 `[paglieri2025balrog]` — <https://arxiv.org/abs/2411.13543>
2. **LLM 寫 programmatic policy（本專題最相關）**
   - 🆕 **LLM-GS**（ICLR 2025，**作者包含孫紹華老師**）：LLM 先寫 Python 再轉 DSL，接著用 Scheduled Hill Climbing 搜尋；Karel domain、單一 agent `[liu2025llmgs]` — <https://arxiv.org/abs/2405.16450>
   - 🆕 **LLM-PSRO**（Bachrach et al., IJCAI 2025）：讓 LLM 生成 bot code，再用 PSRO 組織 tournament `[bachrach2025llmpsro]` — <https://mlanthology.org/ijcai/2025/bachrach2025ijcai-combining>
   - 🆕 **CSRO: Code-Space Response Oracles**（Hennes, Li, Schultz, Lanctot；AAMAS 2026 extended abstract）：把 PSRO 的 RL oracle 換成 LLM（zero-shot、iterative refinement、AlphaEvolve 三種）；測試環境是 Repeated RPS 和 Repeated Leduc Poker `[hennes2026csro]` — <https://arxiv.org/abs/2603.10098>
   - 🆕 PolicyEvolve（arXiv 2509.06053，2025）：LLM 生成 programmatic policy，搭配 population-based training，設有 Global/Local pool 與 Trajectory Critic `[lv2025policyevolve]` — <https://arxiv.org/abs/2509.06053>
   - 🆕 Policy-Conditioned Policies / Programmatic Iterated Best Response（arXiv 2512.21024，2025-12；作者⚠️待查證）：測試環境是 coordination matrix games 和 Level-Based Foraging — <https://arxiv.org/abs/2512.21024>
   - 🆕 Learning Game-Playing Agents with Generative Code Optimization（arXiv 2508.19506，ICML 2025 workshop；作者⚠️待查證）：在 Atari 上用 LLM 優化 Python policy，宣稱只用遠少於 deep RL 的 interaction 就能接近其表現 — <https://arxiv.org/abs/2508.19506>
   - 🆕 Cooperation and Exploitation in LLM Policy Synthesis for Sequential Social Dilemmas（Gallego，arXiv 2603.19453，2026）— <https://arxiv.org/abs/2603.19453>
   - 🆕 LLM + local search 合成 MicroRTS 程式策略（LS-LLM，TMLR 2024，⚠️作者待查證）；**發現：DSL 的函式名稱被加密後，效能大幅下降** → 顯示 LLM 依賴的是語意先驗。InnateCoder（arXiv 2505.12508）在 MicroRTS 和 Karel 上用 foundation model 生成 programmatic options — <https://arxiv.org/abs/2505.12508>
   - 🆕 **反面觀點**：Rajabpour, Aghakasiri, Zilles, Lelis（arXiv 2506.14162，2025；有 ICML 2026 poster「Revisiting OOD Generalization in Programmatic RL」，⚠️需確認是否為同一篇）指出，過去「programmatic 泛化比 neural 好」的結論，**很多來自沒控制好的實驗因素**，例如 observation 設計、reward。這篇是 G1 必須正面回應的論文 `[rajabpour2025common]` — <https://arxiv.org/abs/2506.14162>
3. **World model / generative game engine**：GameNGen（ICLR 2025）用 diffusion 模擬 DOOM，在單張 TPU 上跑到 20 FPS `[valevski2025gamengen]`；Genie（ICML 2024 Best Paper）從 20 萬小時以上無標註的遊戲影片學到 latent action `[bruce2024genie]`；Genie 3（DeepMind 2025-08，blog，**沒有論文**）可以 720p/24fps 即時生成互動 3D 世界；DIAMOND（NeurIPS 2024）是 diffusion world model on Atari `[alonso2024diamond]`。
4. **Human-like / 可調強度 AI**（**跟 guest lecturer 吳迪融、謝秉均直接相關**）：
   - 🆕 Strength Estimation and Human-Like Strength Adjustment in Games（Chen, Shih, Wu；ICLR 2025）`[chen2025strength]`
   - 🆕 OptionZero: Planning with Learned Options（Huang, Peng, Guei, Wu；ICLR 2025 oral）`[huang2025optionzero]`
   - 🆕 Learning Human-like RL Agents Through Trajectory Optimization with Action Quantization（Guo, …, Hsieh, …, Ti-Rong Wu, I-Chen Wu；NeurIPS 2025）`[guo2025humanlike]`
   - MiniZero（Wu et al.）：AlphaZero / MuZero / Gumbel 版本的比較框架；IEEE Trans. on Games（⚠️年份：lab 頁面寫 2025，部分索引寫 2023/2024，請以 IEEE Xplore 為準）`[wu2025minizero]` — <https://github.com/rlglab/minizero>
5. **JAX 化的高吞吐 RL**：Craftax（ICML 2024 spotlight）在單張 GPU 上一小時內跑完 1B steps PPO `[matthews2024craftax]`。另一位 guest lecturer Petrenko 的 Sample Factory（ICML 2020）也屬於高吞吐 RL，他 2025 年的研究轉向 LLM agent 的 RL（LOOP，Apple）。
6. **小規模 opponent overfitting 診斷**：🆕 Territory Paint Wars（Singh，arXiv 2604.04983，2026）`[singh2026territory]`：competitive PPO 對 random 對手的勝率從 73.5% 掉到 21.6%，self-play 勝率卻完全看不出來；加入 ε=0.2 的 opponent mixing 後恢復到 77.1%（數字取自該論文摘要）。🆕 SMAC-Hard（arXiv 2412.17707）：預設對手缺乏多樣性，導致 MARL 過擬合。**這和我們在 HW3 Astro Party 觀察到的現象一致。**

## A.5 環境 / Benchmark 與單張 3090 可行性

| Env | 類型 | 單張 3090 可行性 | 備註 | Ref |
|---|---|---|---|---|
| **Astro Party（HW3 自製）** | 1v1 即時對戰 | ✅ 已驗證 | 有 2 個 scripted bot 和強 checkpoint；**可信度低（非公開）、需先問 TA 是否可延伸作業** | — |
| ALE / Atari | 單人 | ✅ 單一遊戲 10M steps 約數小時；全套 57 款 ❌ | 經典但被認為「舊」 | `[bellemare2013ale]` |
| Procgen | 單人泛化 | ✅ 每個遊戲 25M steps 約 1 天 | 測 train/test level 泛化 | `[cobbe2020procgen]` |
| Crafter / **Craftax** | 開放世界 | ✅✅ JAX，1B steps < 1 hr | 最適合小算力 | `[hafner2022crafter]` `[matthews2024craftax]` |
| NetHack / MiniHack | Roguelike | ⚠️ MiniHack ✅；NetHack 全遊戲很難 | | `[kuttler2020nle]` `[samvelyan2021minihack]` |
| **MicroRTS（Gym-μRTS）** | 2P RTS | ✅ 小地圖 | **已有 DSL 和程式策略文獻、每年有競賽與 scripted bot**，適合 G1 的公開 benchmark | `[huang2021gymmicrorts]` |
| PettingZoo | 多 agent 介面 | ✅ | 收錄很多小型 2P 環境 | `[terry2021pettingzoo]` |
| **OpenSpiel** | 賽局（poker、board） | ✅ CPU 即可 | **可以精確計算 exploitability**（小遊戲），G2 的 sanity check 首選 | `[lanctot2019openspiel]` |
| Melting Pot | 社會困境 MARL | ⚠️ 多個 substrate 需多卡 | 有標準 held-out 對手 scenario | `[leibo2021meltingpot]` |
| Overcooked-AI | 2P 合作 | ✅ | ZSC 標準環境 | `[carroll2019overcooked]` |
| VizDoom | FPS | ✅（Sample Factory 很快） | | `[kempka2016vizdoom]` `[petrenko2020samplefactory]` |
| Pokémon Showdown | 回合制 POMDP | ⚠️ 需要自建 server | LLM agent 熱門 | ⚠️待查證 |
| MineDojo / Minecraft | 開放世界 | ❌ 太重 | | `[fan2022minedojo]` |

## A.6 Open problems（4 人、6 週可做）

1. **Programmatic vs. neural 在「多人、未見過對手」下的泛化，並在受控預算下比較**：LLM-PSRO 和 CSRO 只做到「跟 baseline 相當」與「可解釋」，Rajabpour et al. 只研究單 agent 的 OOD。**兩者交集（對手分佈偏移 × 受控比較）是空白** → G1。
2. **小算力 opponent diversity 的 scaling**：到底需要多少個對手、哪種多樣性（行為多樣 vs. 參數多樣）？可以拿 OpenSpiel 的精確 exploitability 當校準，再推到即時遊戲 → G2。
3. **Offline（replay）→ online fine-tune 的崩壞**：老師在 L9 Offline RL 的 two cents 提過；遊戲 replay 資料很容易取得 → G3（可選）。
4. **Deterministic vs. stochastic 評估落差**：HW3 有觀察到，但比較像是評估方法的 insight，規模不夠撐起一整個題目，可以放進 G1/G2 的 appendix。

---

# B. RL for Finance

## B.1 推理鏈

```
Finance → 任務：portfolio allocation / optimal execution / market making / hedging
  → 現有方法：經典隨機控制（Merton、Almgren–Chriss、Avellaneda–Stoikov）、Deep Hedging、DRL（PPO/SAC/DDPG on FinRL）
  → MDP? portfolio：state = 價格歷史 + 持倉，action = 權重；若自己的交易不影響價格，transition 與 action 無關 → 幾乎是「contextual bandit + 交易成本」（!!）
           execution / market making：自己的訂單會改變 LOB → 真正的 MDP（market impact）
  → 限制：(1) 非平穩（regime shift）(2) 歷史資料只有一條路徑 → 極易 backtest overfit (3) 模擬器 realism 不足 (4) 評估方式常常不嚴謹
  → 新問題：怎麼「可驗證地」衡量 adaptation？sim-to-real gap 怎麼量化？
```

> **Relevance 的關鍵警告**：純粹的「價格接受者 portfolio」問題中，action 不影響未來價格，唯一的 sequential 成分是**交易成本 + 持倉**。Reviewer 很可能問：「這為什麼不是監督學習 + 最佳化？」→ proposal 必須讓 action 真的影響未來，例如 market impact、交易成本、持倉限制，或 execution 的庫存。

## B.2 關鍵字表（26 個）

| # | Keyword | 一句話說明 | Ref |
|---|---|---|---|
| 1 | Portfolio optimization / mean-variance | Markowitz 的報酬–風險取捨 | `[markowitz1952portfolio]` |
| 2 | 1/N（equal weight） | 簡單等權重常常打敗複雜模型，是必備 baseline | `[demiguel2009naive]` |
| 3 | Optimal execution | 在時間 T 內把大單賣完，同時把成本降到最低 | `[almgren2001execution]` `[nevmyvaka2006execution]` |
| 4 | Almgren–Chriss | 線性衝擊下的閉式解 execution 策略 | `[almgren2001execution]` |
| 5 | TWAP / VWAP | 時間或成交量加權的平均下單，execution 的基本 baseline | — |
| 6 | Market making | 同時掛買賣單賺 spread，同時控制庫存風險 | `[avellaneda2008highfreq]` `[spooner2018marketmaking]` |
| 7 | Avellaneda–Stoikov | 隨機控制的 market making 閉式解 | `[avellaneda2008highfreq]` |
| 8 | Limit order book (LOB) | 所有限價單的買賣佇列 | `[huang2011lobster]` |
| 9 | Market impact | 自己的交易推動價格，是 execution 成為 MDP 的原因 | `[almgren2001execution]` |
| 10 | Deep hedging | 用 NN 在有摩擦的市場中直接最佳化 hedging 的風險度量 | `[buehler2019deephedging]` |
| 11 | Risk-sensitive RL / CVaR | 最佳化尾端風險，而不是期望值 | `[chow2015cvar]` |
| 12 | Distributional RL | 學 return 分佈，可以接風險度量 | `[bellemare2017distributional]` |
| 13 | Direct reinforcement / recurrent RL | 早期直接最佳化 Sharpe 的 RL trader | `[moody2001direct]` |
| 14 | Non-stationarity / regime shift | 市場統計性質會變（牛市 / 熊市 / 高波動） | `[hamilton1989regime]` |
| 15 | Meta-RL / context inference | 從近期經驗推斷 task（regime） | `[rakelly2019pearl]` `[zintgraf2020varibad]` |
| 16 | Transaction cost / slippage | 手續費與成交價偏離；忽略它的論文多半不可信 | — |
| 17 | Backtest overfitting / PBO | 嘗試越多策略，回測最好的那個越可能是假的 | `[bailey2017pbo]` |
| 18 | Deflated Sharpe ratio | 針對多重測試修正後的 Sharpe | `[bailey2014deflated]` |
| 19 | Multiple testing in finance | 因子研究 t-stat 門檻應 > 3 | `[harvey2016cross]` |
| 20 | Look-ahead / survivorship bias | 用到未來資訊 / 只看存活下來的股票 | — |
| 21 | Walk-forward / purged CV | 依時間滾動切分，並清除重疊樣本 | `[bailey2017pbo]` |
| 22 | Agent-based market simulation | 用多個 agent 產生市場動態（ABIDES） | `[byrd2020abides]` `[amrouni2021abidesgym]` |
| 23 | Simulator realism metrics | 檢查模擬器能否重現 stylized facts | `[vyetrenko2020getreal]` |
| 24 | Generative market model | 用 foundation model 生成 order flow | `[li2025mars]` |
| 25 | Offline RL on historical data | 只能用歷史 log；CQL 等方法 | `[kumar2020cql]` |
| 26 | LLM trading agents | LLM 讀新聞和財報做決策 | `[xiao2024tradingagents]` |

## B.3 里程碑與綜述

| 年 | 工作 | 重點 | Ref |
|---|---|---|---|
| 2001 | Moody & Saffell, Direct RL | 直接最佳化 differential Sharpe | `[moody2001direct]` |
| 2001 | Almgren & Chriss | execution 的理論基準 | `[almgren2001execution]` |
| 2006 | Nevmyvaka, Feng, Kearns | 最早用 RL 做 trade execution 的 ICML 論文 | `[nevmyvaka2006execution]` |
| 2008 | Avellaneda & Stoikov | market making 的理論基準 | `[avellaneda2008highfreq]` |
| 2017 | Bailey et al., PBO | backtest overfitting 的量化框架 | `[bailey2017pbo]` |
| 2017 | Jiang, Xu, Liang | DRL portfolio management（EIIE） | `[jiang2017portfolio]` |
| 2018 | Spooner et al. | RL market making | `[spooner2018marketmaking]` |
| 2019 | **Deep Hedging**（Buehler et al., Quant. Finance） | 有摩擦市場中的 hedging | `[buehler2019deephedging]` |
| 2020 | ABIDES | 高 fidelity 的 agent-based market simulator | `[byrd2020abides]` |
| 2021 | ABIDES-Gym（ICAIF） | Gym 介面版 | `[amrouni2021abidesgym]` |
| 2021 | FinRL（ICAIF） | DRL trading 框架 | `[liu2021finrl]` |
| 2022 | FinRL-Meta（NeurIPS D&B） | 資料到環境的 pipeline 與 benchmark | `[liu2022finrlmeta]` |
| 2023 | **Hambly, Xu, Yang survey**（Math. Finance 33(3)） | RL in finance 最完整的綜述 | `[hambly2023recent]` |
| 2023 | JAX-LOB（ICAIF） | GPU 平行化的 LOB simulator | `[frey2023jaxlob]` |
| 2023 | TradeMaster（NeurIPS D&B） | 13 個資料集、6 種任務、15 種演算法的平台 | `[sun2023trademaster]` |

## B.4 2024–2026 趨勢（🆕）

1. **Generative market model**：🆕 **MarS**（Microsoft，ICLR 2025）提出 order-level 的 Large Market Model，可以當 agent 訓練環境，也能模擬 market impact `[li2025mars]` — <https://arxiv.org/abs/2409.07486>
2. **LLM + RL trading**：🆕 FinRL Contest 2025 的 Task 1 是把 LLM（DeepSeek）產生的新聞 sentiment / risk 訊號放進 RL trading `[wang2025finrlcontests]` — <https://arxiv.org/abs/2504.02281>；🆕 TradingAgents（arXiv 2412.20138，workshop oral，**沒有主會議 venue**）`[xiao2024tradingagents]`；FinMem、FinAgent（⚠️ venue 待查證）。這些多半用一條歷史路徑回測，Soundness 很弱。
3. **Execution / LOB RL 在更真實的 simulator 中**：🆕 ABIDES-MARL（Cheridito, Dupret, Wu，arXiv 2511.02016）；🆕 Queue-Reactive Model 下的 execution（España, Hafsi, Lillo, Vittori，arXiv 2511.15262），作者明確指出「在有內生 market impact 的微結構設定中，RL 能學到什麼仍不清楚」；🆕 Cheridito & Weiss（arXiv 2507.06345）同時下 market 和 limit order 的 execution；Hafsi & Vittori（arXiv 2411.06389）在 ABIDES 中做 execution。
4. **Regime-adaptive / meta-learning portfolio**：🆕 MARS（arXiv 2508.01173）用 meta-controller 動態加權 risk-profiled agents；🆕 ReCAP（arXiv 2606.00143，2026，⚠️作者待查證）把 regime 轉換視為 continual learning；🆕 Regime-aware RL（arXiv 2509.14385）用 HMM/GMM 標 regime 再當條件輸入；🆕 macro-conditioned rollout（arXiv 2602.24037）；🆕 ICON-OCnet（arXiv 2501.15106）用 in-context 學習推斷 price-impact regime（execution）。**沒有找到「PEARL-style context encoder + 可驗證 regime ground truth」的受控研究。**
5. **Time-series foundation models**：Chronos（TMLR 2024）`[ansari2024chronos]`、TimesFM（ICML 2024）`[das2024timesfm]`，可以拿來當 RL 的 state encoder，但「預測好 ≠ 決策好」本身就是一個值得研究的問題。

## B.5 資料與環境（免費、可合法取得）

| 來源 | 內容 | 授權 / 可重現性 |
|---|---|---|
| yfinance | 日頻股價 | 非官方 Yahoo API，**條款禁止再散布**；論文只能附下載腳本，資料可能會被修訂 → 要固定下載日期並存 hash |
| Binance / 交易所 public API | 加密貨幣 K 線、部分 order book 快照 | 免費，但歷史深度有限；要遵守各交易所的 ToS |
| LOBSTER sample files | NASDAQ 的 LOB 樣本（少數股票、1 天） | 學術樣本免費，完整資料需付費 `[huang2011lobster]` |
| FI-2010 | 芬蘭 5 檔股票、10 天 LOB | 公開 benchmark，但太小也太舊 `[ntakaris2018fi2010]` |
| Kaggle（Optiver 等） | 競賽用的 LOB 資料 | 依各競賽規則，通常僅限非商業使用 |
| **ABIDES / ABIDES-Gym** | Agent-based 模擬 | 開源；CPU 單執行緒、**很慢** |
| **JAX-LOB** | GPU LOB simulator | 開源；可以搭配 LOBSTER 資料 replay `[frey2023jaxlob]` |
| MarS | 生成式市場模擬 | 開源（microsoft/MarS）；預訓練模型的大小和授權需確認 ⚠️ |
| FinRL / FinRL-Meta / TradeMaster | 日頻 trading 環境 | 開源；baseline 齊全，但預設評估方式要自己強化 |
| **合成 regime-switching 市場**（自製） | 例如 Markov-switching GBM / HMM | 完全可重現、有 ground-truth regime → **F1 的核心** |

## B.6 方法論陷阱（直接影響 Soundness）

| 陷阱 | 為什麼讓「RL 賺錢」的結果不可信 | 對策（proposal 必須寫進去） |
|---|---|---|
| Backtest overfitting | 試 N 組超參數 / seed 後挑最好的，期望最大 Sharpe 會隨 N 上升，即使所有策略真實 Sharpe 都是 0 `[bailey2014deflated]` | 報告**所有**試過的設定數；計算 **PBO**（CSCV）`[bailey2017pbo]` 和 Deflated Sharpe |
| 單一路徑的歷史 | 歷史只有一條，test 期只有一個 regime | **walk-forward（多個 fold）**＋**合成市場**（可抽多條路徑） |
| Look-ahead bias | 用收盤價下單、指標用到未來資料、正規化時用了全期統計量 | 決策只能用 t−1 之前的資料；normalizer 只 fit 在 train 段 |
| Survivorship bias | 只挑現存的大型股（例如現在的 DJIA 30） | 固定歷史成分股，或改用指數 / ETF universe |
| 忽略交易成本 | 高換手策略在扣成本前看起來很好 | 預設 10 bps，並做 0/5/10/25 bps 的敏感度分析 |
| 弱 baseline | 只跟 DJIA 比 | **Buy-and-hold、1/N、mean-variance（滾動估計）、min-variance**、momentum；execution 則比 **TWAP、Almgren–Chriss** |
| Seed 數不足 | DRL trading 的變異極大 | ≥5 seeds，報告 mean ± 95% CI（bootstrap）`[agarwal2021rliable]` |
| 模擬器 realism | 在模擬器中很賺不代表真實市場也會 | 報告 stylized facts `[vyetrenko2020getreal]`；做 **sim-to-sim** 交叉評估 |

## B.7 Open problems（6 週可做）

1. **可驗證的 adaptation**：在合成 regime-switching 市場中測量 meta-RL「偵測 regime 並調整」的速度與遺憾值，再看這個能力能否轉移到真實資料 → F1。
2. **Execution 的 sim-to-sim gap**：在 simulator A（例如 ABIDES 背景 agent 組合 X）訓練、在 B（組合 Y／JAX-LOB replay／MarS）測試，量化 robustness，並測試 domain randomization over agent population 是否有效 → F2。
3. **「預測準 ≠ 決策好」**：比較 time-series foundation model 作為 state encoder 時，預測誤差與 RL 決策品質之間的相關性（較偏 empirical insight，容易流於調參）。
4. **從交易員 / 機構行為學 reward（IRL / preference）**：資料取得困難，6 週風險高 → F3（只列為備註）。

---

## 附錄：本次查證時使用的關鍵連結

- LLM-GS（孫紹華老師，ICLR 2025）：<https://proceedings.iclr.cc/paper_files/paper/2025/hash/dcf887f2bfe2776584e3bce80ed206ef-Abstract-Conference.html>
- CSRO：<https://arxiv.org/abs/2603.10098>；LLM-PSRO（IJCAI 2025）：<https://mlanthology.org/ijcai/2025/bachrach2025ijcai-combining>
- PolicyEvolve：<https://arxiv.org/abs/2509.06053>；Rajabpour et al.：<https://arxiv.org/abs/2506.14162>
- BALROG：<https://iclr.cc/virtual/2025/poster/28856>；Craftax：<https://icml.cc/virtual/2024/poster/33383>
- GameNGen：<https://iclr.cc/virtual/2025/poster/29770>；Genie：<https://icml.cc/virtual/2024/poster/33646>；DreamerV3 Nature：<https://danijar.com/project/dreamerv3/>
- MiniZero：<https://arxiv.org/abs/2310.11305>；吳迪融 lab 論文列表：<https://rlg.iis.sinica.edu.tw/papers>
- 謝秉均論文（NeurIPS 2025 human-like）：<https://mlanthology.org/authors/h/hsieh-ping-chun/>
- Petrenko 個人頁：<https://alex-petrenko.github.io>
- Territory Paint Wars：<https://arxiv.org/abs/2604.04983>；SMAC-Hard：<https://arxiv.org/abs/2412.17707>
- MarS：<https://arxiv.org/abs/2409.07486>；JAX-LOB：<https://arxiv.org/abs/2308.13289>；TradeMaster：<https://proceedings.neurips.cc/paper_files/paper/2023/hash/b8f6f7f2ba4137124ac976286eacb611-Abstract.html>
- Hambly et al.：<https://arxiv.org/abs/2112.04553>；Deep Hedging：<https://arxiv.org/abs/1802.03042>；PBO：<https://papers.ssrn.com/abstract=2326253>
- FinRL Contests：<https://arxiv.org/abs/2504.02281>；TradingAgents：<https://arxiv.org/abs/2412.20138>
- MARS：<https://arxiv.org/abs/2508.01173>；ICON-OCnet：<https://arxiv.org/abs/2501.15106>；ABIDES-MARL：<https://arxiv.org/abs/2511.02016>；QRM execution：<https://arxiv.org/abs/2511.15262>
