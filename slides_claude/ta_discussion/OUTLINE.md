# Do "Adaptive" Teammates Really Adapt?
## Group 15 — One-Hour Discussion with the TA

**Members:** Hsin-Yi Wu · Tun-Yi Chi · Yu-Han Chiu · Ting-Xuan Wu  
**Source:** REPORT-4.pdf, 2026-12-22 (36 pages)  
**Purpose:** 60-minute research discussion: four speakers, approximately 15 minutes each (10–12 minutes of presentation + 3–5 minutes for questions).

---

## 0. How to turn this Markdown into slides

This is a **slide-by-slide production outline**, not a script to paste wholesale into each slide.

- **On-slide content:** English; directly usable as slide text. Keep it concise.
- **Visual:** Instructions and exact data for editable figures/tables. Use the diagrams and figures in REPORT-4.pdf when suitable.
- **Speaker notes:** Traditional Chinese; for presenters to study and speak from. Do not display these paragraphs on the slide.
- **TA challenge:** Likely questions and suggested responses. Put them in presenter notes or use the backup slides.
- **Source:** PDF page numbers refer to the printed page numbers of REPORT-4.pdf.
- Slide titles should express the finding, not merely name the topic.
- Graphs: clearly label units (points per game, unless otherwise indicated), 95% bootstrap CIs, and the precise comparison. Draw error bars from the provided CI endpoints, not symmetric error estimates.
- In results slides, distinguish **observations**, **hypotheses**, and **limitations**. Do not phrase untested explanations as established facts.
- Visual language: consistent 16:9 layout, light background, dark text, teal for HSP/history-dependent adaptation, amber for E3T/no memory, gray for baselines. Prefer direct labels and diagrams over decorative icons.

### Speaker assignment and schedule

| Speaker | Slides | Time | Focus |
|---|---|---:|---|
| 1 | 01–05 | 00:00–15:00 | Background, S2, research questions |
| 2 | 06–10 | 15:00–30:00 | Memory transplantation, implementation, agent-side findings |
| 3 | 11–15 | 30:00–45:00 | Benchmark headroom, specialists/generalists, positive controls |
| 4 | 16–20 | 45:00–60:00 | Applying the metrics, ranking, replication, limitations and conclusion |

There are **20 main slides** (five per speaker) and **8 optional backup slides**. Allow interruptions. If time is short, skip secondary implementation details, not the qualifications on the main findings.

---

# PART I — Motivation and Research Questions
## Speaker 1 (Slides 01–05)

### Slide 01 — Do "Adaptive" Teammates Really Adapt?
**Time:** 1.5 min  
**Source:** pp. 3, 5–6, 30

**On-slide content**

**High collaboration scores do not necessarily imply history-dependent adaptation.**

- Can agents recognize and adapt to unfamiliar partners?
- Or do they simply react well to the current situation?
- Group 15

**Visual**

A simple two-column contrast: two agents achieve similar team scores; one sees only the current observation, the other also uses interaction history. Use this as a motivating conceptual illustration, not actual measured data.

**Speaker notes**

我們研究的是 ad-hoc teamwork：當 agent 遇到從未一起訓練過的隊友時，它是否真的能夠從互動過程中理解對方的行為，並且調整自己？現有研究通常用合作分數做評估，但同樣的分數可以由不同能力產生。反應快、策略穩健的 agent，不一定會辨識隊友。我們希望區分這兩種能力，而不是單純提出又一個分數更高的 RL 演算法。

---

### Slide 02 — Overcooked tests coordination between unfamiliar partners
**Time:** 2 min  
**Source:** pp. 4–5

**On-slide content**

- Two agents; shared reward; 400 steps per episode.
- Six actions: move in four directions, stay, interact.
- 3 onions → cook for 20 steps → plate → deliver.
- A delivered soup earns **20 points**.
- Zero-shot coordination: cooperate with a previously unseen partner without joint training.

**Visual**

Use the three source-map screenshots from p. 4, with labels:

| Environment | Main challenge |
|---|---|
| Coordination Ring (random1) | Congestion and blocking |
| Counter Circuit (random3) | Coordination through counters |
| Asymmetric Advantages (unident_s) | Complementary roles |

Add a small soup-production sequence, with 3 onions and 20 steps clearly visible.

**Speaker notes**

這是兩人合作的格子遊戲，不是競爭遊戲。兩人同時選擇動作並共享分數。拿洋蔥、煮湯、取盤、盛湯、送餐都需要協調。例如兩人同時拿洋蔥可能是浪費時間；一個人拿洋蔥時，另一個人可以負責盤子或送餐。三張地圖具有不同的空間限制，因此測量不同的合作場景。

ZSC 的關鍵是測試時搭配陌生隊友，而不是兩個 agent 一起訓練固定默契後再測試。

---

### Slide 03 — Reacting to a partner is not the same as using its history
**Time:** 2.5 min  
**Source:** pp. 3–6, 9–10

**On-slide content**

| Reactive policy | History-dependent policy |
|---|---|
| Current observation only | Observation + interaction history |
| $\pi(a_t\mid o_t)$ | $\pi(a_t\mid o_t,h_{t-1})$ |
| "My partner is holding onions, so I fetch plates." | "My partner tends not to deliver soup, so I take over delivery." |

**Seven publicly released methods:** SP, E3T (no memory); FCP, MEP, TrajeDi, HSP, COLE (GRU).

**Visual**

Side-by-side network diagrams: observation → action versus observation + prior hidden state → action. Highlight the historical information path.

**Speaker notes**

我們使用一個比較明確、較狹義的 adaptation 定義：從過去互動累積資訊，並利用資訊調整行為，而不是任何看到隊友就做出不同動作的情況。例如看到隊友正在拿洋蔥，我拿盤子，不需要記憶；但如果過去看到隊友經常不送湯，現在即使畫面沒有足夠線索，我也會提前處理送餐，才是想研究的 history-dependent adaptation。

七個 publicly released methods 沒有重訓。SP、E3T 的公開權重沒有 GRU；其餘五個都有 GRU。這不表示有 GRU 一定會適應，而只是具備使用歷史的結構。

**TA challenge:** "Is reacting to current observations also adaptation?"  
廣義上可能是，但本研究明確把 history-dependent adaptation 與 current-observation reaction 分開，避免用同一個詞指兩種能力。

---

### Slide 04 — Our original role-switching benchmark exposed a problem
**Time:** 3 min  
**Source:** pp. 5–6, 14, 26

**On-slide content**

**Original S2 hypothesis:** role-switching partners should reward adaptation.

- Stochastic: randomly changes partner policy.
- Reactive: changes behavior in response to ego's activity.
- E3T has no memory, yet matches the strongest methods on S2 Reactive.

**Visual**

Editable grouped-bar chart, y-axis "Points per game". Display all seven methods; highlight E3T and HSP.

| Method | Official R | S2 Reactive (original environment) |
|---|---:|---:|
| MEP | 184.7 | 168.4 |
| FCP | 180.2 | 166.5 |
| TrajeDi | 173.5 | 161.5 |
| HSP | 173.1 | 140.2 |
| E3T | 161.7 | 169.1 |
| COLE | 154.7 | 142.9 |
| SP | 86.9 | 79.8 |

Footnote: Original 12/15 evaluation. In the new simulator MEP 164.1, FCP 164.0, E3T 163.2 — near-tied leaders, not a definitive E3T win.

**Speaker notes**

原本教授希望新隊友符合：(a) 真人有此特性，(b) 官方隊友沒有，(c) 高分應代表想測的能力。S2 讓隊友隨時間切換角色；Reactive 還根據 ego 當前行為決定切換方向。我們原以為這個環境會獎勵會適應的 agent。但沒有 GRU 的 E3T 原本最高平均分 169.1，MEP 168.4、FCP 166.5；重跑後三者仍很接近。所以不能說沒有記憶就一定表現不好，原本的 iff 條件沒達成。

前半段其他研究：S3-A 模仿真人動停節奏，S3-B 限制動作可靠度；S5 用真人資料訓練 behavior-cloning agent。它們不是這次新方法的主軸。S2 的觀察直接驅動接下來的研究。

**TA challenge:** "Was S2 a failed project?"  
不是，S2 是有用的 robustness test，但不能只因有角色切換就稱它是在檢驗 history-dependent adaptation。

---

### Slide 05 — We need to measure two different things
**Time:** 2 min + discussion  
**Source:** pp. 3, 6–7, 22–23

**On-slide content**

| Agent-side question | Benchmark-side question |
|---|---|
| Does the agent use partner-related memory? | How useful is knowing the partner? |
| Memory transplantation | Adaptation headroom |
| Same-partner memory vs. different-partner memory | Partner-specific specialists vs. a strong memoryless policy |

**Goal:** separate adaptation capability from a benchmark's demand for adaptation.

**Visual**

A two-axis diagnostic framework: horizontal axis benchmark's demand, vertical axis agent's use of history. Four quadrants for conceptual understanding; do not assign specific methods or imply calibrated values.

**Speaker notes**

這兩個量不能互相替代。即使 agent 有適應能力，如果環境不需要辨認隊友，分數也不會明顯增加。反過來，benchmark 很需要辨認隊友，但 agent 不會使用歷史資訊，也可能拿不到高分。接下來分別用實驗解決 agent 和 benchmark 端的診斷問題。主要貢獻是量測方法及發現，而不是 PPO、DAgger 或 Bayes filter 本身。

**Transition to Speaker 2:**  
"First, if scores cannot tell us whether an agent uses partner history, can we intervene directly on its memory?"

---

# PART II — Memory Transplantation
## Speaker 2 (Slides 06–10)

### Slide 06 — A recurrent agent can remember more than its partner
**Time:** 2 min  
**Source:** pp. 8–10

**On-slide content**

- Observation: 20 spatial channels.
- CNN → MLP → GRU (64 hidden dimensions) → action distribution.
- $h_t=\mathrm{GRU}(f(o_t),h_{t-1})$
- Memory may encode episode progress, current plans, or partner behavior.
- Removing all memory does not isolate partner-specific information.

**Visual**

Use a diagram of the repeated recurrent cell over time. Highlight the hidden-state connection (64-dimensional vector) in teal. Below, show three possible kinds of information: pot progress, own plan, partner behavior.

**Speaker notes**

GRU 每一步把上一時間點 hidden state 和當下 observation 結合，產生新的 hidden state。這讓歷史資訊可以影響現在的行動。但是 memory 可以記住很多事情，例如鍋子煮多久、自己計畫接下來做什麼，也可能記住隊友的偏好。直接清空記憶，只能知道 agent 有沒有依賴整體記憶，不能證明它真的在使用隊友相關資訊。

---

### Slide 07 — Transplant memory while leaving the actual partner unchanged
**Time:** 3 min  
**Source:** pp. 10–11

**On-slide content**

| Condition | Hidden state supplied to ego | Observation |
|---|---|---|
| Own | Its own episode | Normal |
| Same | Another episode with the same partner | Normal |
| Other | Another episode with a different partner | Normal |
| Wipe | Zero at every step | Normal |
| Ghost | Its own episode | Partner position, orientation and held items replaced |

**Core contrast:** $D_{partner}=J_{same}-J_{other}$

**Additional contrasts:** $J_{own}-J_{same}$ (episode-memory disruption); $J_{own}-J_{ghost}$ (present-partner observation disruption).

**Visual**

Three parallel trajectories, all with receiver partnering A; donor trajectory same A versus different B. Draw hidden state arrows at each timestep, not just at initialization.

**Speaker notes**

Own 正常玩；Same 跟隊友 A 合作，但是進 GRU 的舊記憶改成另一局與 A 合作的記憶；Other 跟 A 玩，但記憶換成另一局與 B 合作的記憶。兩種移植都破壞了自己這一局的記憶，因此比較 Same − Other，希望隔離與隊友有關的資訊。Wipe 清空所有記憶；Ghost 不修改真實環境，只修改看到的隊友部分。

公式中的 J 是各條件平均的遊戲分數。三個差值不是嚴格可加、互相獨立的資訊分解。Same 與 Other 在 episode 相似度上也可能不同，這是需要用額外檢查處理的混淆。

---

### Slide 08 — Controlled implementation and 87,000 evaluation episodes
**Time:** 2 min  
**Source:** pp. 8–11, 15–16, 27–28

**On-slide content**

- Donors: same ego checkpoint, seat and time step; normal donor episodes.
- Intervention: every step, not just once.
- 3 layouts × 5 checkpoints × 20 partners × 2 seats × 5 repetitions.
- 5 recurrent methods × 5 conditions; 2 memoryless methods × 2 conditions.
- **87,000 episodes total.**
- Custom C batch simulator checked against ZSC-Eval over 6,000 steps.

**Visual**

Data-flow diagram:

```text
Official checkpoints and partners
        ↓
Batch simulator (C) + reconstructed PyTorch network
        ↓
Select donor state using h[donor] at each time step
        ↓
Raw episode data (.npz) → bootstrap analysis → result tables
```

Small code snippet:

```python
for t in range(400):
    h_in = h[donor]
    h_in[wipe] = 0
    logp, h = ego(obs, avail, h_in)
    action = sample(logp)
```

**Speaker notes**

用同 ego checkpoint，確保 hidden state 維度與意義盡可能一致；同座位及同時間點，降低因角色和進度造成的差異。每一步重新取得 donor state，而不是只換一次，所以 Same 和 Other 不會重新累積自己的記憶。Donor 為正常對局。原 Python 環境一次只能跑一局，C batch simulator 讓多局同步進行並交換狀態。

統計不把 87,000 局當成 87,000 個獨立 agent。記憶移植的 bootstrap 對 checkpoint 和隊友偏好家族重抽樣，三張地圖等權重，2,000–4,000 次。新舊模擬器在 6,000 步的 observation、valid action、reward、event、network output 一致，公開方法平均分數最多差 1.4 分。這些是報告記載的驗證結果。

---

### Slide 09 — Current observations matter more than partner history
**Time:** 2 min  
**Source:** pp. 17, 30–31

**On-slide content**

**Average over five recurrent methods**

| Intervention contrast | Points lost per episode | 95% CI |
|---|---:|---|
| Own − Ghost (current partner) | 45.1 | [37.7, 53.2] |
| Own − Same (episode memory) | 30.0 | [26.0, 33.9] |
| Same − Other (partner-related memory) | 4.8 | [3.3, 6.4] |

**History-dependent memory is not the dominant measured contributor to the current evaluation scores.**

**Visual**

Three horizontal bars with asymmetric CI error bars. Label all values; separate the amber/teal partner-memory bar. The bars are intervention effects, not additive contributions to score.

**Speaker notes**

結果說明目前 observation 和一般 episode memory 的干預影響比較大，特定隊友記憶的差值平均只有 4.8 分，95% CI 不含零。原本 H1「幾乎不靠適應」的事先判準沒有成立，尤其不能宣稱全部 agent 都不會適應。Ghost 可能建立非自然 observation，所以它是對目前資訊依賴的診斷，不是完全純粹的 reaction 測量。

---

### Slide 10 — HSP uses partner-related memory the most, but is not the top scorer
**Time:** 2.5 min + discussion  
**Source:** pp. 17, 21–22, 24–25, 31

**On-slide content**

| Method | Team score (rounded) | Same − Other | 95% CI |
|---|---:|---:|---|
| MEP | 184 | 4.3 | [1.6, 7.0] |
| FCP | 182 | 2.3 | [0.3, 4.2] |
| TrajeDi | 174 | 2.9 | [0.7, 5.3] |
| HSP | 174 (4th) | **13.7** | [9.0, 18.7] |
| COLE | 154 | 1.0 | [−1.8, 3.5] |

Other four recurrent methods: mean **2.6 [1.3, 3.9]** points.

**Stale-memory check (HSP only):** 13.7 → 9.5 [5.5, 14.1] points with 20–80-step-old memory.

**Visual**

Two aligned horizontal charts by method: normal score on the left, partner-memory contrast on the right. Emphasize HSP's different rank. Include an inset comparing 13.7 vs. 9.5 with CI.

**Speaker notes**

HSP 在三張圖的 Same − Other 分別為 6.0、6.9、28.3，三圖等權平均 13.7，bootstrapping 得到 CI。其他四個方法平均不是零，而是 2.6。報告中跨 75 個 checkpoint × map（地圖內標準化）的相關 r = 0.10，CI [−0.12, 0.30]，沒有支持強相關，但不能證明完全不存在關聯。

同隊友的兩局可能比較相似，導致 Same 記憶比較合適。所以用舊 20–80 步的記憶，HSP 仍有約七成的點估計效果；這使結果較不容易只用同步解釋，但並非完全排除混淆。檢查只做 HSP。HSP 在有偏好隊友上訓練可能解釋其效果，但並未證明原因。

**TA challenge:** "Does this prove the agent identifies a partner's identity?"  
不能。它支持使用與隊友相關的歷史資訊，也可能是近期行為方式而非固定 identity。Probing 尚未做完。Same − Other 是干預差，不是精確自然適應收益，也不是經證明的嚴格數學下限。

**Transition to Speaker 3:**  
"Why do many agents obtain high scores even with little measured partner-history effect? Perhaps the benchmark does not strongly require it."

---

# PART III — Benchmark Headroom and Validation
## Speaker 3 (Slides 11–15)

### Slide 11 — How valuable is knowing the partner?
**Time:** 2 min  
**Source:** pp. 11–13, 18

**On-slide content**

**Specialist**: a policy trained specifically for partner $p_i$.

**Generalist**: a single memoryless policy used across all partners.

$$
H=\frac{1}{N}\sum_{i=1}^{N}
[J(\pi_i,p_i)-J(\pi_g,p_i)]
$$

Empirical value of knowing partner identity, relative to trained policies.

**Visual**

Many specialist-to-partner arrows (one to one) versus a single generalist-to-all-partners diagram. Mark partner identity is explicitly used to choose each specialist, while the generalist receives the current observation only.

**Speaker notes**

如果知道現在和哪個隊友合作，就能直接使用該隊友的專家，對照不使用記憶也不被告知身分的共同 policy。兩者平均分數差是我們的 headroom 估計。這是用目前訓練得出的 policy 測量，不是理論最佳策略上限，也不是真正參賽的 zero-shot 成績。

---

### Slide 12 — Build strong specialists and a strong memoryless comparator
**Time:** 3 min  
**Source:** pp. 11–15, 25, 27

**On-slide content**

1. Train **30 specialists**, one per final partner across 3 maps.
2. PPO generalist: train on all ten partners per map (5× one specialist's interaction budget).
3. Merge specialists via DAgger-style distillation; reset GRU state at every step.
4. Use the stronger single policy (PPO generalist or merged network) per map.

| PPO specialist | Setting |
|---|---|
| Initialization | Best public E3T checkpoint on each map |
| Training | 20 × 48 episodes = 384,000 steps |
| Frozen layers | CNN feature layers |
| Reward | Delivered soups only |
| Evaluation | New episodes |

**Visual**

A flow chart: shared E3T initialization → ten individual specialists → expert labels on student-visited observations → KL distillation → single memoryless policy. Mark "partner identity selects teacher only; never input to student."

**Speaker notes**

先用 PPO 訓練專家（同一位 partner），使用已經有能力煮湯的 E3T 起點，凍結 CNN 降低運算。PPO generalist 使用所有 partner，訓練總步數較單一 specialist 多，但 optimization 仍可能比較困難，因此另外用 distillation 提升無記憶 comparator。

DAgger 與只照著專家軌跡做 behavior cloning 不同：student 自己選動作、走到自己會遇到的狀態，由對應 specialist 標註該狀態應有的 action probability distribution。Loss 是 KL(teacher || student)。w0 每步 h=0，GRU 只相當於非循環的轉換，已驗證任意 input hidden state 都不會改變輸出。主要的 merged network 訓練三次。

---

### Slide 13 — A memoryless network reaches 93% of specialist performance
**Time:** 2.5 min  
**Source:** pp. 18, 25, 31

**On-slide content**

| Policy | Points per game |
|---|---:|
| Specialist assigned to the wrong partner | 106 |
| PPO generalist | 229 |
| Merged memoryless network | ~235 |
| Correctly assigned specialist | 253 |

**Estimated headroom: 17.5 [10.9, 24.8] points.**

**Partner diversity ≠ need for adaptation.**

**Visual**

Four bars with direct labels; highlight ~235 vs 253 with the "93%" figure. Use the correct rounded displayed values; official 17.5 is calculated from unrounded per-map results and strongest comparator, not by subtracting rounded integers. Below, contrast left/right partners that require different specialist actions but are identifiable from current observation.

**Speaker notes**

Wrong specialist 只有 106 分，說明隊友真的不同，而且策略不一定適合其他人。但是 merged network 約 235 分，已經是專家的 93%，所以策略多樣並不代表 agent 需要歷史。例如隊友站左邊就去右邊；站右邊就去左邊，完全不需要記得身分。只有當 observation 相似、正確動作卻因隊友隱含偏好不同時，辨識才有額外價值。

例如 unident_s bias10 隊友常端湯但不送，沒認識它的 merged 約 85 分，專家搶先送湯可到約 141 分。30 個隊友中，headroom 集中於前幾個隊友。

**TA challenge:** "Is the 93% robust if specialists are undertrained?"  
random1 追加一倍訓練後，專家 255.1→277.1、merged 234.2→251.9，比例 91.8%→90.9%。只驗證 random1；其餘兩圖待完成。

---

### Slide 14 — Positive controls show that memory transplantation can detect adaptation
**Time:** 2.5 min  
**Source:** pp. 13–14, 19, 22, 25

**On-slide content**

- Explicit adaptive agent: Bayesian partner inference → select specialist if confidence > 0.8; otherwise generalist.
- 98% of episodes identify the correct partner within 25 steps.
- Second control: w400 recurrent student trained by whole-episode distillation.

| Agent | Normal score | Same − Other |
|---|---:|---:|
| Memoryless merged | 235 | 0 |
| Infer partner + select specialist | 250 | **141.4 [130.3, 151.9]** |
| Learned w400 student | — | **21.6 [16.1, 27.4]** |

**Similar scores can hide very different dependencies on partner memory.**

**Visual**

Two grouped bar panels: normal score (235, 250); memory-transplant loss (0, 141.4). Show w400 as a separate validation note so that an unavailable normal score is never invented.

**Speaker notes**

Bayesian filter 依觀察到的 partner action 更新十種身分的 belief，信心超過 0.8 用對應專家，否則用 generalist。它的 belief 就是可移植的記憶。因此這個已知會使用歷史的 positive control 對錯誤記憶非常敏感，而 w0 完全不敏感，雖然正常分數很接近。第二個 w400 正對照使用與公開 agent 相同 GRU 結構，不直接提供身分，梯度沿 400 步傳播，錯誤記憶也造成 21.6 分的下降，但只訓練一次。這證明目前幾個對照有鑑別力，不應宣稱所有 policy 都滿足嚴格 iff。

原先設定 adaptation rate = memory effect / headroom 不成立為比例：錯誤資訊可造成額外傷害（141 分），不等於自然適應多拿的分數（約 15 分）。務必分開報兩個量。

---

### Slide 15 — A controlled game separates diversity from information availability
**Time:** 2 min + discussion  
**Source:** pp. 14–15, 21

**On-slide content**

Four distinct partner types; observe the partner with probability $p$.

$$
J_{memoryless}^*=p+\frac{1-p}{4}
\qquad
H^*=0.75(1-p)
$$

| Hidden probability | Theoretical headroom | With memory | Without memory |
|---:|---:|---:|---:|
| 0% | 0.00 | 1.00 | 1.00 |
| 25% | 0.19 | 0.98 | 0.81 |
| 50% | 0.38 | 0.96 | 0.62 |
| 75% | 0.56 | 0.89 | 0.44 |

**Partner diversity stays fixed; the need for adaptation changes.**

**Visual**

Line chart x-axis "Partner hidden (%)", y-axis "Normalized score (1 = perfect)", two measured curves and optional analytical memoryless reference. In a small second panel show Same − Other for recurrent agent [0.95, 0.93, 0.89, 0.79] and zero for memoryless counterpart.

**Speaker notes**

在最小合作遊戲中，四種 partner 各自固定在不同站；ego 必須前往 partner 的下一站。隊友看得見時可以必定答對；看不見又沒有記憶，只能四選一，正確率 1/4。因此無記憶上限 p+(1−p)/4，已知身分的上限 1。兩者相減得 0.75(1−p)。

有記憶 agent 起初也需要先觀察到身分，所以分數不一定達理論 1。這是控制變因的驗證：多樣性固定，只調 observation informativeness。p=1 時兩種 agent 同樣取得滿分，但錯記憶仍能讓 recurrent agent 大幅掉分，也說明 agent 使用記憶與 benchmark 需要記憶是不同的量。

**Transition to Speaker 4:**  
"With both an agent-side diagnostic and a benchmark-side diagnostic, we can revisit our role-switching benchmark and rethink partner selection."

---

# PART IV — Implications, Replication and Future Work
## Speaker 4 (Slides 16–20)

### Slide 16 — Frequent role switching did not reward partner identity in S2
**Time:** 2 min  
**Source:** pp. 14, 19, 23, 26

**On-slide content**

- S2 Reactive partners switch roles 22–37 times per episode.
- Oracle: know the active partner at every time step and choose its specialist.
- Compare against the strong single memoryless policy.
- **Estimated S2 headroom: −5.3 [−9.8, −0.5] points.**

**Interpretation:** identity-conditioned switching did not improve score with the available policies.

**Caveat:** specialists were trained for fixed partners, not rapidly switching partners.

**Visual**

Role timeline (illustrative, label as conceptual): onion → delivery → onion → delivery. Align specialist switching below. Show a small result card −5.3 points with CI. Do not imply an optimal oracle must have negative information value.

**Speaker notes**

回到開場 S2：每局 22–37 次切換。即使直接告訴 agent 當前隊友是哪位、立刻換 specialist，分數也沒有改善，這使無記憶 E3T 表現接近第一名並不奇怪。但 specialist 為固定隊友訓練，且部分 mid 隊友用同家族專家，所以這不代表知道資訊在理論上有負價值；只能說目前的策略集合與切換方式沒有賺到分數。

---

### Slide 17 — Selecting high-headroom partners can change the ranking
**Time:** 2.5 min  
**Source:** pp. 19–20, 25–26

**On-slide content**

Select top/bottom 3 partners per map by specialist–merged score difference, not by public-method rankings.

| Partner pool | Headroom (95% CI) | HSP rank | E3T rank |
|---|---|---:|---:|
| S2 Reactive | −5.3 [−9.8, −0.5] | 6 | 1 |
| Low-headroom final partners | 4.7 [2.2, 7.0] | 4 | 5 |
| High-headroom final partners | 35.8 [31.2, 41.2] | 1 | 6 |

**Proposal:** distinguish robustness-oriented from adaptation-oriented evaluation.

**Visual**

Two aligned charts: headroom bars for the three pools; slope chart for HSP and E3T's ranks (rank 1 at top). Mark S2 ranks from original evaluation, E3T near-tied in simulator re-evaluation.

**Speaker notes**

只用我們自己的 specialist 和 merged 來分類，沒有用公開方法的分數挑隊友。原始完整訓練隊友中，每張圖取 3、4、5 個 High Headroom 隊友 HSP 都是第一，三次 merged training 分別挑出來也是第一（其中一次只領先 1 分）。分一半對局挑隊友、另一半估計差值，high/low 約 36/5 分，降低 selection bias 的疑慮。但不是新隊友驗證，也不能證明 HSP 上升是因為它記憶較強。

---

### Slide 18 — The ranking result only partially replicated
**Time:** 3 min  
**Source:** pp. 20, 23, 26, 35–36

**On-slide content**

**30 additional mid-training partner versions. Two predictions written before results:**

| Preregistered prediction | Result (95% CI) | Status |
|---|---|---|
| Headroom positively correlates with HSP's relative advantage | r = 0.21 [−0.09, 0.47] | Not supported |
| HSP–MEP gap improves from low to high headroom (top/bottom 3) | +9.2 [1.8, 16.4] points | Supported |

| Group size per map | Final partners, HSP rank low→high | Mid partners, HSP rank low→high |
|---:|---|---|
| 3 | 4→1 | 5→3 |
| 4 | 3→1 | 5→4 |
| 5 | 3→1 | 5→5 |

**Conclusion: ranking changes are possible, but robustness on further partners is not established.**

**Visual**

Use compact tables or paired rank diagrams. Clearly label full versions vs mid versions and success vs failure; don't hide the negative results. Asterisk: mid headroom mean 12.8 [10.2, 15.5]; result for group sizes 4 and 5 has CIs including zero.

**Speaker notes**

另一批 30 個 mid 版本與 final 同偏好家族，不是完全獨立的新家族。為時程考量，merged 不是從頭 12 輪訓練，而是從 final merged 接續 6 輪。兩個預測只成立一個。當取每圖 4、5 位時 HSP–MEP 改善的 CI 也包含 0。HSP 在新的 High Headroom 組排名第三（每圖取 3 位），不是第一。

可能 HSP 的訓練隊友分布更符合這些環境，或 mid 組的 headroom 本來就較低；這些只是可能解釋。High/low 組 HSP 的記憶效果分別約 18 與 22 分，也不支持簡單把排名變化歸因於記憶。應按照事先判準誠實縮小 claim。

---

### Slide 19 — Supporting evidence, unresolved causes, and limitations
**Time:** 2.5 min  
**Source:** pp. 20–23, 25–29

**On-slide content**

| Check | Finding | Limitation |
|---|---|---|
| Human behavior-cloned partners | Merged 161 vs specialists 166 (97%); headroom 4.6 [0.8, 8.4] | Not validated as human-like; no new human study |
| HSP switch at step 200 | Single-transplant effect −0.6 [−1.6, 0.5] | No clear support for obsolete memory causing switch-related loss |
| Longer specialist training (random1) | 91.8% → 90.9% merged/specialist ratio | Other two maps unchecked |

**Unresolved:** generalization beyond three maps, independent partner families, training-seed variability, partner identity probing.

**Visual**

Three small evidence rows; place limitations adjacent to the result. Don't label non-significant findings as exact absence of effect.

**Speaker notes**

真人資料方面，每張圖 6 個 BC 個人代理，一共 18 位，merged 約 161、正確專家 166、錯誤專家 153。這只能視為 proxy evidence，因為未驗證代理是否像真人。HSP 在 S2 掉分最多，原本認為舊記憶造成包袱。中途換人只移植一次的檢驗沒有支持這個假設，可能更新快但不宜斷言確切記憶時間。知道 HSP 的記憶效果最大不等於理解其 ranking 的機制。專家再練一倍的比例基本不變，但只驗證 random1，不能外推全部。

正式 preregistration H1 不成立、H2/H3/H5 成立（H3 量小）、H4 未執行。沒有多重比較校正；多項結果屬 exploratory。這些限制應主動交代。

---

### Slide 20 — Report both capability and demand, not just scores
**Time:** 2 min + discussion  
**Source:** pp. 22, 28–29

**On-slide content**

| What to report | Metric | Our observed estimate |
|---|---|---:|
| Performance | Team score | Method-dependent |
| Agent's use of partner-related memory | Same − Other | 4.8 [3.3, 6.4] points |
| Benchmark demand for partner information | Specialist − strong memoryless comparator | 17.5 [10.9, 24.8] points |

**Takeaway:** good coordination is not sufficient evidence of history-dependent adaptation.

**Next steps:** independent partner pools and training seeds; stronger specialist validation; probing; environments requiring hidden partner information.

**Question for TA:** Which validation should we prioritize before the final report?

**Visual**

Two distinct metric cards next to team score, with formulas and CIs visible. Do not combine them as a ratio.

**Speaker notes**

總結：我們不是說適應不重要，而是目前評估分數不足以測量這種能力。提出 agent-side memory intervention 與 benchmark-side headroom，兩個量測分別回答不同問題。對應應用是把 benchmark 分成 robustness 和 adaptation-oriented tracks，但 ranking 效果還需要更多獨立驗證。下一步可請助教建議：優先完成 headroom 的量尺與獨立樣本、更多 random seed，或先完成 GRU probing 了解記憶資訊？

**Closing sentence:**  
"We should evaluate not only how well agents coordinate, but also whether they use partner history and whether the task rewards such use."

---

# BACKUP SLIDES — use only if the TA asks
## Backup B1 — Seven evaluated methods and partner pool
**Owner:** Speaker 1 | Source: pp. 4–6

| Method | Training idea (high-level) | Recurrent public checkpoint? |
|---|---|---|
| SP | Self-play | No |
| E3T | Mixture of own and random behavior as partner | No |
| FCP | Self-play population, multiple training stages | Yes |
| MEP | Encourage diversity via maximum entropy | Yes |
| TrajeDi | Encourage diverse trajectories | Yes |
| HSP | Train with diverse hidden-reward biases | Yes |
| COLE | Focus training on incompatible partners | Yes |

Official R: 20 partners per layout, 10 bias families × final/mid versions. All are fixed memoryless policies in this evaluation; 5 public checkpoint seeds per method. These checkpoints were not retrained.

## Backup B2 — Simulator equivalence and exact episode count
**Owner:** Speaker 2 | Source: pp. 8–11, 15–16

- 3 × 5 × 20 × 2 × 5 × (5×5 + 2×2) = 87,000 episodes.
- C simulator: interaction processing in slot order, simultaneous movement/collision handling, then cooking timer.
- Match original environment, including observation hiding behavior from object-dictionary merging.
- 6,000-step comparison of observations, available actions, reward, events and action probabilities (tolerance 1e−4).
- New simulator normal scores: MEP 184.2, FCP 181.6, TrajeDi 174.3, HSP 173.9, E3T 161.0, COLE 154.1, SP 86.7.
- Bootstrap over checkpoints and bias families; final/mid are grouped within family. 95% intervals from 2.5th and 97.5th percentiles.
- Own/Same/Other use independent episodes; they do not share identical random draws. Difference includes episode-level variability.

## Backup B3 — What memory transplantation does and does not identify
**Owner:** Speaker 2 | Source: pp. 21–25, 27

| Alternative explanation | Check / response |
|---|---|
| Same episodes are synchronized | Stale memory 20–80 steps earlier: HSP effect 9.5 [5.5, 14.1] vs 13.7 |
| HSP simply depends more on memory | Own−Same 60.2; additional Same−Other 13.7 (~19% of their sum). Other methods ~8–12%. |
| Hidden-state/observation pair may be off distribution | Normal donor states and matched ego/seat/time help, but do not guarantee joint in-distribution inputs. |
| Model remembers identity vs. recent behavior | Not yet established; probe.py was written but not run. |
| Swapping memory once after a switch should hurt | Step-200 experiment did not find a clear effect: −0.6 [−1.6, 0.5]. |

Same−Other measures a specific intervention contrast. Do not claim exact benefit, perfect sensitivity/specificity, a formal lower bound, or isolated semantic identity.

## Backup B4 — PPO and distillation settings
**Owner:** Speaker 3 | Source: pp. 11–13

- Specialist: 48 episodes × 20 iterations × 400 steps = 384,000 steps.
- PPO generalist: 160 episodes × 30 iterations × 400 = 1,920,000 steps.
- PPO: gamma 0.99, GAE lambda 0.95, clip 0.2, entropy 0.005, 6 epochs/iteration, batch size 1024, grad clip 0.5, actor/critic LR 1e−3.
- PPO actor: frozen CNN, train dense layers and output; critic 128–128–1.
- If final score is below 90% of peak or below starting score, rerun using LR 3e−4 and retain best training checkpoint; rule defined before comparison results.
- Merged: DAgger-style collection, 12 rounds, 10 partners × 24 games × 400 steps each round (96,000 states); keep latest three rounds; 6 epochs; KL from teacher to student; 3 training runs.
- Teacher action distribution is selected using known partner ID; student receives only current observation and has hidden state reset each step.

## Backup B5 — By-map headroom and specialist training-length check
**Owner:** Speaker 3 | Source: pp. 18, 25, 31

| Layout | Correct specialist | Merged (rounded) | PPO generalist | Headroom (95% CI) |
|---|---:|---:|---:|---|
| random1 | 256 | 235 | 222 | 21.2 [16.3, 26.3] |
| random3 | 135 | 127 | 121 | 8.1 [1.6, 16.5] |
| unident_s | 367 | 342 | 344 | 23.1 [5.4, 44.2] |

Mean headroom reported is 17.5 points, using the stronger comparator per layout and unrounded results. Merged-network training runs: 234.6, 233.9, 234.9 average points.

| random1 new held-out evaluation | Specialist | Merged | Ratio |
|---|---:|---:|---:|
| 20 specialist iterations | 255.1 | 234.2 | 91.8% |
| 40 specialist iterations | 277.1 | 251.9 | 90.9% |

Ratio changes by 0.9 percentage points, within the predefined 3 pp tolerance; only one map tested.

## Backup B6 — Why rankings are not causal evidence about memory
**Owner:** Speaker 4 | Source: pp. 20, 25–26

- On high-headroom final partners HSP leads MEP by 11.7 [3.2, 20.5] points (uncertainty over checkpoints, partners fixed).
- HSP memory effect: ~18 on high-headroom group, ~22 on low-headroom group.
- HSP trained with bias-diverse partners. Public code intends to exclude evaluation partners, but released files lack exact training names; cannot independently verify overlap.
- HSP adaptation may matter, but distributional compatibility/confounds remain.
- 30 mid versions are not independent new bias families; incomplete replication.

| Partners per map | Final gap shift (HSP relative to MEP) | Mid gap shift |
|---:|---|---|
| 3 | 27.6 [17.6, 37.8] | 9.2 [1.8, 16.4] |
| 4 | 14.7 [6.0, 22.5] | 5.3 [−2.9, 13.2] |
| 5 | 15.5 [5.9, 24.6] | 6.1 [−1.0, 13.1] |

## Backup B7 — Hypotheses and evidence status
**Owner:** All | Source: pp. 7, 22–23, 33–36

| Hypothesis | Original question | Outcome |
|---|---|---|
| H1 | Recurrent methods obtain negligible adaptation benefit (original ratio CI upper <10%) | Not supported; ratio definition problematic, mean contrast nonzero |
| H2 | Intervention detects current-partner effects | Supported: Ghost loss 45.1 [37.7, 53.2] |
| H3 | R has headroom | Supported: 17.5 [10.9, 24.8], small relative to trained specialists |
| H4 | Partner ID decodable from memory better than observation alone | Not tested |
| H5 | Explicit adaptive agent detects wrong memory and beats single policy | Supported: effect 141.4; beats merged by 14.8 [8.3, 22.2] |

Appendix C documents timing of changes. Exploratory HSP mechanism, correlations, ranking and some checks are not all original preregistered hypotheses. No multiple-comparison correction. Report negative results explicitly.

## Backup B8 — Next experiments and reproducibility
**Owner:** Speaker 4 | Source: pp. 28–29, 33–36

Priority:
1. Properly train mid merged comparator from scratch with multiple seeds; evaluate newly generated independent partner families.
2. Repeat specialist and PPO/learned controls with multiple seeds.
3. Extend training-length validation to remaining layouts.
4. Run probe.py (partner ID classification from GRU state vs observation features; episode-wise split).
5. Test stale-memory effects for other recurrent methods.
6. Evaluate tasks with concealed partner intentions and conduct actual human-partner experiments.

Replay commands documented in source:

```bash
cd experiments/claude
python verify_sim.py
./pipeline.sh
python behaviour.py && python minimal.py
./make.sh
```

Experiment outcomes and CIs are reported from REPORT-4.pdf; this slide outline has not independently rerun the experiments.

---

# Team rehearsal checklist

- [ ] All speakers can distinguish reaction from history-dependent adaptation.
- [ ] Speaker 1 can explain why S2 was a diagnostic motivation rather than evidence that adaptation works.
- [ ] Speaker 2 can draw Own, Same, Other and explain the intervention every step.
- [ ] Speaker 3 can explain why specialists and memoryless comparators are diagnostic tools, not competing ZSC submissions.
- [ ] Speaker 3 can derive the minimal-game formula p+(1−p)/4 and 0.75(1−p).
- [ ] Speaker 4 reports partial replication and the failed switch hypothesis openly.
- [ ] All speakers distinguish 4.8 agent-side effect and 17.5 benchmark-side gap; never call their quotient an adaptation rate.
- [ ] All figures show the correct units and available CIs; illustrative drawings are clearly labeled.
- [ ] In Q&A avoid claiming adaptation is unnecessary everywhere, that HSP wins because of memory, or that BC proxies prove human collaboration performance.
- [ ] Save 3–5 minutes for discussion in each 15-minute section.
