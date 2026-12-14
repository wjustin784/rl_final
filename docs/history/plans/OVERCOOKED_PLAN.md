# 研究計畫（新方向）：Overcooked 多智能體協作 — 「Unseen partner」到底多 unseen？

## Context
11/16 和助教楊可開完 kick-off 後，組內決定放棄 G1（Code vs. Weights / Astro Party），改做**多智能體協作（multi-agent coordination）**，環境用 **Overcooked**。助教另外請 TA 莊翔鈞（熟 multi-agent 和 Overcooked）協助我們。

助教的 TODO：
1. 依 problem formulation 分類方法：zero-shot coordination（ZSC）、ad-hoc teamwork（AHT），以及其他假設。
2. 整理現有 benchmark 和 evaluation 方法。
3. Brainstorm：既有 benchmark 沒有涵蓋哪些重要面向？

Notion 會議紀錄的重點：
- final 挑**一個**最好用的 benchmark 就好。
- 現有研究的實驗設計和現實脫節，問題在三個定義：unseen 的定義、環境過於簡單、合作的定義。
- 和 human 合作時，其實很難判斷 agent 本身的合作表現。
- 先找 hypothesis 和 assumption，整理大家怎麼 train、怎麼 evaluate。
- 缺什麼：evaluation 少了哪些 aspect；可以用 LLM 生成 code。
- 報 paper 時不要只列 title，要 criticize。

已經很急的期限：**11/18 23:59 交投影片連結**，**11/19 pitch**。

**我們的切入點：從 evaluation 下手，而不是再提一個新的 ZSC 演算法。**
- 這樣直接回應助教指出的三個問題：unseen 定義、合作定義、human 難評估。
- 只評估公開的 pretrained 模型，不必重新訓練 population，在**算力有限**下可行。
- G1 留下的方法（盲寫 held-out 對手、凍結對手池、paired seeds、CI、LLM 寫 code policy）可以直接沿用。

## 文獻現況（已查證）
- **Overcooked-AI**（Carroll et al. 2019）：human-AI coordination 的經典環境，用 BC 學人類資料當 human proxy。
- **ZSC 演算法**：Other-Play（Hu 2020，定義 ZSC）、FCP、TrajeDi、MEP、HSP、COLE、E3T，以及 CoMeDi / BRDiv / LBRDiv。
- **ZSC-Eval**（Wang et al., NeurIPS 2024 D&B）[arXiv 2310.05208]
  - 用 behavior-preferring reward 產生評估 partner，用 BR-Div 挑選 partner，用 BR-Prox 衡量表現。
  - 有 human study。
  - **在 Hugging Face 釋出 SP/FCP/MEP/TrajeDi/HSP/COLE/E3T 的 pretrained policy pool**（`Leoxxxxh/ZSC-Eval-policy_pool`）。
- **OvercookedV2**（Gessler et al., ICLR 2025）[arXiv 2503.17821]
  - 指出原版 Overcooked 的 SP–XP gap 主要來自 **state coverage 不足**，而不是協作本身，所以原版「不適合當 ZSC benchmark」。
  - 新增資訊不對稱和隨機性，實作在 JaxMARL。
- **Overcooked Generalisation Challenge**（Ruhdorfer et al. 2024/TMLR 2025）：同時泛化到新 partner 和新 layout。
- **JaxAHT**（LARG, 2026）：AHT 的統一 JAX 函式庫，包含 Overcooked、LBF、Hanabi 的評估 teammate。
- **ICRL4AHT**（Jing et al., 2026）[arXiv 2605.24423]
  - 在 OvercookedV2 上，**訓練用 RL teammates，測試用 4 類 heuristic teammates**。
  - in-context RL 幾乎打不贏 random；作者自己承認 teammate suite 有限。
- **Co-π-tree**（Zhang et al., 2026/06）[arXiv 2606.08596]
  - LLM 把推理蒸餾成 Python policy tree，測試時不用呼叫 LLM。
  - unseen partners 是 {SP, PBT, FCP, MEP, COLE, BC}。
  - → 「LLM 寫 code 當 ego agent」**已經有人做了**，我們不把它當主要新意。
- **AHT survey**（Mirsky et al. 2022）[arXiv 2202.10450]
  - AHT 的三個假設：no prior coordination 等。
  - 相關變體：N-agent AHT（Wang et al. 2024）、open AHT（Rahman et al.）。
- **LLM 協作 benchmark**：LLM-Coordination（NAACL Findings 2025）、ProAgent、Collab-Overcooked。

**我們看到的 gap**：各篇的「unseen partner」定義都不同。
- 有的是其他 seed，有的是其他演算法，有的是 BC-human，有的是 heuristic。
- 而且大多**來自和訓練 population 相近的產生方式**，沒有人系統性地比較「換一種 unseen 的定義，方法排名會不會改變」。
- 據我們所知，目前沒有一篇沿著**明確的 shift 軸**建立對手池，再去檢驗排名穩定性。

## 研究問題與假設
**RQ**：ZSC/AHT 方法的優劣結論，有多大程度取決於「unseen partner」怎麼定義？

我們把 unseen 拆成可以控制的 shift 軸（這本身也是 TODO 3 的產出）：

| 軸 | 例子 | 現有文獻常用嗎 |
|---|---|---|
| S0 同演算法、不同 seed | SP seed 2 | 很常見 |
| S1 不同演算法 family | 用 FCP 測 MEP | 常見 |
| S2 慣例（convention）不同 | 只拿洋蔥、只送盤、固定繞行方向、佔走道 | 少（HSP 的 hidden reward 有部分涵蓋） |
| S3 能力 / 失誤不同 | ε 隨機動作、反應延遲、偶爾發呆 | 少 |
| S4 非定常 | 回合中途換策略 | 幾乎沒有 |
| S5 人類 / human proxy | Overcooked-AI 人類資料的 BC、ZSC-Eval 的 human benchmark | 有，但有雜訊 |

S2–S4 的 partner 用兩種方式產生，互相對照：
- **(a) 組員盲寫的 scripted bots**，在 W2 凍結。
- **(b) LLM 寫的 code partners**：給 LLM 一句風格描述，請它寫出 policy。這種 partner 便宜、可解釋、風格明確，可以當「human-like style」的 proxy。

**假設**
- **H1（排名不穩定）**：S0/S1 pool 的方法排名，和 S2–S4 pool 的排名不一致（Kendall τ < 0.5，或第一名換人）。
- **H2（距離–效能）**：partner 和訓練 population 的行為距離越大，效能越差；標準的評估 pool 集中在低距離區。行為距離用 state-action 分佈距離或 cross-play 來估。
- **H3（human proxy）**：比較哪一種 pool 的方法排名最接近 human / BC-human 的排名，藉此回答「什麼樣的 unseen 定義最貼近現實」。

H1 不成立也是有意義的結果：代表現有的 evaluation 其實夠穩健，我們照樣報告。

## Benchmark 選擇（建議）
**主線用 Overcooked-AI + ZSC-Eval 的 pretrained policy pool。**
- 理由 1：已經有 7 種方法的 checkpoint，我們只做 evaluation、不重新訓練 population，最省算力。
- 理由 2：有 human 相關資料可以用來回答 H3。
- 理由 3：layout 包含經典 5 張和多食譜的新 layout。

OvercookedV2 的批評（state coverage）放進 related work 和 discussion。我們的 S2/S3 軸可以部分檢驗這個批評。

**備案**（W1 若 ZSC-Eval 的 checkpoint 跑不起來或缺 layout）：改用 JaxAHT 的 Overcooked。它內建評估 teammates，JAX 版訓練 SP/FCP 也快，單張 GPU 就能跑。

## 實驗設計
- **受測方法**：SP、FCP、TrajeDi、MEP、HSP、COLE、E3T（ZSC-Eval checkpoints）。
  - 選做：一個 Co-π-tree 風格的 LLM-code ego agent，當作額外對照。
- **Layout**：先做 3 張（Coord. Ring、Counter Circ.、Forced Coord.），有餘力再加多食譜 layout。
- **Partner pool**：S0–S5，每軸 4–8 個 partner。
  - 盲寫者（D）不能看任何方法的行為分析。
  - pool 在 W2 結束時凍結，之後不再修改。
- **協定**：
  - 兩個玩家位置都要測。
  - 每組（方法 × partner × layout）跑 ≥50 個 paired episodes。
  - 報告 95% bootstrap CI。
  - 指標同時報原始 reward 和 BR-Prox（ZSC-Eval 的定義）。
- **分析**：
  - 各 pool 之間的排名相關（Kendall τ）。
  - 效能對行為距離的散點圖和回歸。
  - 和 human proxy 的排名一致性。
  - 案例：哪種 convention 會讓哪個方法崩掉。

## 時程與分工
| 期間 | 工作 |
|---|---|
| **11/17–18** | 完成 TODO 1–3 的初版（見下）；改寫 pitch 投影片；**11/18 23:59 交連結** |
| **11/19** | 5 分鐘 pitch；找莊翔鈞助教確認 benchmark 和 gap |
| W1 11/19–25 | 架好 ZSC-Eval，載入 checkpoints，重現論文的 cross-play 數字（過關檢查點）；寫 partner 介面；寫 LLM-code partner 產生器 |
| W2 11/26–12/2 | 寫 S2–S4 partner（盲寫 + LLM），**凍結 pool**；接上 BC-human |
| W3 12/3–9 | 第一輪完整評估 |
| W4 12/10–16 | 行為距離、H2/H3 分析；決定是否加做 LLM-code ego 或多食譜 layout |
| W5 12/17–23 | 補實驗、做圖；**12/23 交期末投影片** |
| W6 12/24–30 | 12/24 發表；**12/30 交報告和 code** |

**分工（A–D）**
- **A**：problem formulation 分類 + LLM-code partners
- **B**：ZSC-Eval 環境、checkpoints、評估執行
- **C**：評估協定、統計、行為距離
- **D**：盲寫 scripted partners + human 資料 / BC

## TODO 1–3 的具體產出（11/18 前）
1. **Formulation 分類表**
   - 欄位：設定（ZSC / AHT / N-agent AHT / open AHT / human-AI / ICRL-AHT）、假設、訓練時能看到什麼、測試時能不能適應、partner 是否固定、代表論文。
   - 每篇論文附一句**批評**，不能只列 title。
2. **Benchmark 與 evaluation 表**
   - Benchmark：Overcooked-AI、ZSC-Eval、OvercookedV2、OGC、JaxAHT、ICRL4AHT、Hanabi、Melting Pot、LBF、LLM-Coordination。
   - 每個 benchmark 記錄：partner 怎麼產生、指標、有沒有人類資料、已知的問題。
   - Evaluation 方法：cross-play matrix、held-out seeds、BR-Prox、BC-human、真人 study，各自的缺點。
3. **Gap brainstorm**：上面的 S0–S5 表，加上 environment 太簡單（OvercookedV2 的批評）、合作定義只看 reward，還有 human 評估的雜訊問題。

## 這次核准後要動的檔案 / Artifacts
- **新增** `final/OVERCOOKED_PLAN.md`（現已移到 `final/docs/plan/`）：本計畫，加上 TODO 1–3 的表格初版。
  - `G1_PLAN.md`、`G1_EXPLAINED.md`、`MEETING_BRIEF.md`、`pilot/` 移到 `final/archive/g1/`，不刪除。
- **新增一份組內 doc**：新方向說明（formulation 表、benchmark 表、gap、計畫），用 Claude Docs。
  - 舊的 G1 完整版和精簡版不動，只在開頭加一行「已改方向」，連到新 doc。
- **改寫投影片** https://claude.ai/artifact/FTvbVTWvhQQkBPke1TqCmC 成新方向的 pitch。
  - 保留封面（第 15 組）和自我介紹頁，其餘換掉。
  - 因為簡報是公開分享的，重新發布前會先跟你確認。
- **更新 memory**：project 方向改為 Overcooked 協作評估、新增協助助教莊翔鈞；G1 標記為已放棄。
- HW3 原始檔案仍然不改。

## Verification
- **文獻**：表格裡每篇論文都附 arXiv 或會議連結；寫進表格前再查證一次年份和內容，不憑記憶。
- **W1 過關檢查點**：用 ZSC-Eval checkpoints 重現論文中至少一張 layout 的 cross-play / BR-Prox 數字，誤差在 CI 內。做不到就切換到 JaxAHT 備案。
- **Partner pool 檢查**：凍結前確認每個 partner 單獨能完成送餐，不是壞掉的 bot；並用 SP partner 檢查它們的行為距離確實分散。
- **投影片**：發布前逐頁預覽，確認沒有殘留的 G1 內容或錯誤數字。

---

# 附錄：TODO 1–3 初版（給組內分頭補）

> 標 ✅ 的連結本次已查證；標 ⚠️ 的是憑記憶列出、寫進投影片或報告前要再查一次。

## TODO 1：Problem formulation 分類

| 設定 | 核心假設 | 訓練時能看到 | 測試時可否適應 | Partner | 代表論文 | 一句批評 |
|---|---|---|---|---|---|---|
| Zero-shot coordination（ZSC） | 所有人用同一套演算法、各自獨立訓練；無事先溝通 | 只有自己的訓練過程 | 通常不行（固定 policy） | 固定 | Other-Play（Hu et al., ICML 2020）⚠️ | 「unseen」= 同演算法其他 seed，和真人差很遠 |
| Population-based ZSC（實務上的 ZSC） | 訓練時用一個多樣化的 partner population 近似測試分佈 | 自建的 population | 不行 | 固定 | FCP（Strouse 2021）⚠️、TrajeDi（Lupu 2021）⚠️、MEP（Zhao 2023）⚠️、HSP（Yu 2023）⚠️、COLE（Li 2023）⚠️、E3T（Yan 2023）⚠️ | 測試 partner 常常也是同類 population 產生的 → train/test 沒真的分開 |
| Ad-hoc teamwork（AHT） | 無事先協調；ego 不控制隊友；隊友有一定能力 | 可以有一組「已知類型」的隊友 | 可以（推論隊友類型 / 線上適應） | 固定或有限類型 | Mirsky et al. survey 2022 ✅ [2202.10450](https://arxiv.org/abs/2202.10450)、PLASTIC ⚠️ | 測試隊友多是手寫 heuristic，類型數有限 |
| N-agent / Open AHT | 隊伍裡多個受控 agent，或隊友會進出 | 同上 | 可以 | 數量和組成會變 | N-Agent AHT（Wang et al. 2024）⚠️、GPL / open AHT（Rahman et al.）⚠️ | Overcooked 多半只有兩人，不適用 |
| In-context AHT | 用序列模型從互動歷史推論隊友，不做 gradient update | 大量 (隊友, 軌跡) 資料 | 可以（in-context） | 固定 | ICRL4AHT（Jing et al. 2026）✅ [2605.24423](https://arxiv.org/abs/2605.24423) | 結果幾乎不如 random；teammate suite 有限 |
| Human-AI coordination | 目標 partner 是人類 | 人類資料（BC）或無 | 視方法 | 人類 | Overcooked-AI（Carroll et al., NeurIPS 2019）⚠️ | BC-human proxy 偏弱、真人 study 樣本小且雜訊大 |
| LLM-based coordination | 用 LLM 推理或寫 code 當 ego | 少量 rollout + 文字描述 | 線上 LLM 可；code 版不行 | 固定 | Co-π-tree（2026）✅ [2606.08596](https://arxiv.org/abs/2606.08596)、ProAgent ⚠️、LLM-Coordination（NAACL Findings 2025）✅ | 依賴手工定義的高階 action 與 executor |

**要回答助教的「其他假設」**：partner 是否定常、能否觀察 partner 動作、可否溝通、是否 fully observable、隊伍人數、測試時有沒有 adaptation 時間。

## TODO 2：Benchmark 與 evaluation 方法

| Benchmark | 測試 partner 怎麼來 | 指標 | 人類資料 | 已知問題 |
|---|---|---|---|---|
| Overcooked-AI ⚠️ | SP/PBT/BC-human | 送餐數 | 有（BC） | 被 OvercookedV2 批評：SP–XP gap 主要是 state coverage |
| ZSC-Eval ✅ [2310.05208](https://arxiv.org/abs/2310.05208) | behavior-preferring reward 產生 → BR-Div 選 | BR-Prox | human study 平台 | partner 仍由 RL 產生；釋出 pretrained pool（[GitHub](https://github.com/sjtu-marl/ZSC-Eval)） |
| OvercookedV2 ✅ [2503.17821](https://arxiv.org/abs/2503.17821) | 獨立訓練的 agent | 送餐數 | 無 | 新環境，方法基線少 |
| Overcooked Generalisation Challenge ✅ [2406.17949](https://arxiv.org/abs/2406.17949) | 新 partner + 新 layout（UED） | 送餐數 | 無 | 同時改 partner 和 layout，難歸因 |
| JaxAHT ✅ [larg.github.io/jax-aht](https://larg.github.io/jax-aht) | 內建評估 teammates（LBF/Overcooked/Hanabi） | return | 無 | 新函式庫 |
| ICRL4AHT ✅ | 訓練 RL teammates、測試 4 類 heuristic | return、adaptation gain | 無 | 兩人、固定 partner |
| Hanabi / HOAD ⚠️ | 其他 seed、BC | 分數 | 有部分 | 部分可觀察的卡牌遊戲，和 Overcooked 差很多 |
| Melting Pot ⚠️ | background populations | focal reward | 無 | 偏 social dilemma |
| LLM-Coordination ✅ | 固定 partner | 送餐數 / QA | 無 | 給 LLM 的 benchmark |

**Evaluation 方法與缺點**
- **Cross-play matrix**（全部互打）：只能比同一批模型，換一批就不能比。
- **Held-out seeds**：近分佈，高估泛化。
- **BR-Prox**（ZSC-Eval）：要先訓練 best response，成本高。
- **BC-human proxy**：BC 本身很弱，partner 太差會讓「會救場」的方法吃虧或占便宜。
- **真人 study**：人會適應 agent，「合作好」到底是 agent 好還是人好分不清（對應會議紀錄）。

## TODO 3：Gap brainstorm（初版）
1. **Unseen 的定義**：見正文 S0–S5；現有評估集中在 S0/S1。
2. **環境過於簡單**：OvercookedV2 證明原版主要考 state coverage → 我們的 S2/S3 partner 可以檢驗「是不是只要多看過狀態就能合作」。
3. **合作的定義只看 reward**：可補充「分工程度、互相擋路次數、閒置時間」等行為指標。
4. **Human 評估的雜訊**：用 S5 對照，說明哪種合成 pool 最接近 human 排名。
5. **非定常 partner**：幾乎沒有 benchmark 測。
