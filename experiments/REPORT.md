# Pilot 實驗報告（v1）：換一種「陌生隊友」，ZSC 方法的排名會變嗎？

> 第 15 組 · 實驗負責人整理 · 2026/11/22–23
> 所有程式、原始資料與圖表都在 `RL/final/experiments/`；重跑方式見文末。

---


## 0. 一句話結論

1. **Pipeline 可行**：直接載入 ZSC-Eval 的 90 個 checkpoints（3 layouts × 6 方法 × 5 seeds），和官方數字的平均誤差只有 1.1%。go/no-go 通過。
2. **在 ZSC-Eval 自己的隊友 R 上，排名三張圖都一樣**：MEP ≈ FCP > HSP > COLE/E3T > SP。
3. **換成其他類型的隊友，這個排名就不成立**，而且不同 shift 的效果不一樣：
   - **Capability shift（隊友會隨機失誤，S3 ε-noise）最一致**：E3T 在 R 排第 4–5，在 S3 三張圖都升到第 1。三張圖中 E3T 都**顯著**贏過 FCP（paired bootstrap）。在 Counter Circuit 和 Asymmetric Advantages，隊友失誤越多（ε 越大），E3T 領先越多。
   - **換 seed（S0 cross-play）**：COLE 在 R 排第 4–5，在 S0 三張圖都排第 1。
   - **Convention shift（硬性分工的 bot，S2 role）**：分數大幅改變（「只送餐」的隊友是所有方法最難配合的），但三張圖都**沒有任何顯著的排名翻轉**。
4. 一句話：**「方法 A 比 B 好」這個結論，取決於拿什麼樣的陌生隊友來測；其中「隊友會不會失誤」影響最大，「隊友習慣什麼分工」反而影響最小。**這是 pilot：scripted pool 每個只有 2–3 個隊友，統計檢定力有限（見第 6 節）。

---

## 1. 為什麼要跑這個實驗？

proposal 的核心問題：**用不同類型的陌生隊友評估同一批 AHT/ZSC 方法，原本的排名會不會改變？**

這輪 pilot 有三個目的：

1. **Go/no-go**：確認我們能在有限的計算資源下，直接載入 ZSC-Eval 的 pretrained agents，並得到和原論文一致的分數。不行的話，整個題目要換 benchmark。
2. **RQ1（排名穩定性）的第一版真實數據**：在 ZSC-Eval 自己的評估隊友 R 上得到參考排名，再換成 S0–S4 各類隊友，看排名是否改變，而且改變幅度是否超出抽樣雜訊。
3. **RQ2（哪種 shift 影響最大）的初步觀察**：看每種隊友 shift 對各方法的 team reward 有什麼影響。

RQ3（和真人排名的一致性）需要真人或 BC 數據，這輪先不做（見第 7 節）。

---

## 2. 實驗設定

### 2.1 環境

- Overcooked-AI（ZSC-Eval 內建的「old」版本）。每局 400 步，送出一碗湯得 20 分，team reward = 兩人共用的分數。
- **Layouts**：

| 代號 | 名稱 | 為什麼選 |
|---|---|---|
| random1 | Coordination Ring | 需要繞圈協調走位；ZSC-Eval 有真人實驗，之後 RQ3 可以用 |
| random3 | Counter Circuit | 最難的 layout 之一，需要透過檯面傳遞物件；同樣有真人實驗 |
| unident_s | Asymmetric Advantages | 兩人位置不對稱，分工特別重要 |

### 2.2 被評估的方法（ego agents）

全部直接用 ZSC-Eval 在 HuggingFace 公開的 checkpoints，**沒有重新訓練任何模型**。

| 方法 | 類型 | 使用的 checkpoint |
|---|---|---|
| SP | Self-play | `fcp/s1/sp/sp{1-5}_final` |
| E3T | End-to-end（訓練時隊友 = 自己和隨機策略的混合） | `e3t/{1-5}` |
| FCP | Population（SP 隊友 + 歷史 checkpoints） | `fcp-S2-s36/{1-5}` |
| MEP | Population（entropy bonus） | `mep-S2-s36/{1-5}` |
| HSP | Population（hidden-utility 隊友） | `hsp-S2-s36/{1-5}` |
| COLE | Open-ended population | `cole-S2-s75/{1-5}` |

- 每個方法 5 個 training seeds，**排名以「方法」為單位**（5 個 seed 平均），而不是單一 checkpoint。
- **TrajeDi 沒有放進來**：HuggingFace 上只有 random0 有 TrajeDi 的 S2 模型。proposal 寫 7 個方法，實際能用的是 6 個。

### 2.3 隊友 pools（partner pools）

| Pool | 內容 | 數量 | 想測什麼 |
|---|---|---|---|
| **R**（參考） | ZSC-Eval 官方選出的評估隊友：10 個 behavior-preferring（bias）agents × {mid, final} | 20 | 現有 benchmark 給出的排名 |
| **S0** seed | 同方法、不同 seed 的 checkpoint（cross-play） | 4 | 同一演算法換 seed 是否就不相容 |
| **S1** algorithm | 其他 5 種方法，各取 2 個 seed | 10 | 換成不同訓練方法的隊友 |
| **S2** role | 硬性分工的 scripted bot：只放洋蔥 / 平衡 / 只送餐 | 3 | Convention shift |
| S2 soft（附錄） | 「偏好」型 bot，p ∈ {0.1, 0.5, 0.9}（ZSC-Eval 的 `Noisy_Agent`） | 3 | 同上，但 manipulation check 不通過，見 3.2 |
| **S3** ε-noise | 平衡 bot + ε 機率隨機動作，ε ∈ {0.1, 0.2, 0.4} | 3 | Capability shift |
| S3 SP-mid | SP 訓練到一半的 checkpoints（seed 6–10） | 5 | Capability shift（但 FCP 訓練時看過，見限制） |
| **S4** role-switch | 第 200 步把分工從「只放洋蔥」換成「只送餐」，以及反過來 | 2 | Non-stationary |
| S4 soft（附錄） | 第 200 步把偏好 p 從 0.1 換成 0.9，以及反過來 | 2 | 同上，但行為變化太小 |
| self-play | ego 和自己配對 | 1 | Sanity check，不算 unseen |
| S5 BC-human | — | — | 這輪沒做（見第 7 節） |

S2–S4 的 scripted bots 都建立在 ZSC-Eval 內建的 `script_agent` 上，每次只改一個因素：S2 改分工，S3 改「失誤率」，S4 改「分工是否中途改變」。

### 2.4 評估流程

- 每一組（ego, partner）：**兩個位置都跑**（ego 當 player 0 / player 1），每個位置 10 局，所以每組 20 局。
- Policy 用 stochastic sampling，和 ZSC-Eval 官方評估一樣（`--eval_stochastic`）。
- 每局記錄 team reward，以及兩人各自的事件次數（放洋蔥進鍋、拿盤子、拿湯、送餐、無效移動…）。

### 2.5 統計方法

| 指標 | 做法 | 為什麼 |
|---|---|---|
| 方法分數 | 該 pool 中，所有 seeds × partners × 位置 × episodes 的平均 team reward | proposal 的主要 metric |
| 95% CI | **Hierarchical bootstrap**（1000 次）：先抽 partner，再抽 episode；R、S2–S4 這類所有方法共用同一批 partner 的 pool，用 paired 抽樣 | 變異主要來自「選了哪些隊友」，不只是 episode 的隨機性 |
| 排名一致性 | 各 pool 排名和 R 排名的 **Kendall's τ-b** | proposal 的 RQ1 metric |
| **雜訊基準（noise floor）** | 從 R 隨機抽兩組不重疊、大小和該 pool 相同（k 個）的隊友，算兩組排名的 τ，重複 1000 次，取第 5 百分位 | 回答「就算隊友類型完全一樣，只是換一批，τ 會低到哪裡？」τ 低於這條線，才算真正的排名改變 |
| 成對排名翻轉 | 每對方法 (A, B)：P(rank flip) = bootstrap 中在該 pool 的順序和 R 相反的比例。**顯著翻轉**的條件：在 R 中 A−B 的 CI 不含 0，且在該 pool 中 A−B 的 CI 也不含 0、方向相反 | 只有 6 個方法時，τ 很粗（每次交換 τ 就跳 0.13），成對翻轉更好解讀 |

---

## 3. 驗證：pipeline 可信嗎？

### 3.1 Go/no-go：和 ZSC-Eval 官方數字比對 ✅

我們用自己寫的 harness（直接呼叫 ZSC-Eval 的環境和 policy class），重跑 6 個方法 × 5 seeds × R 的 20 個隊友，和 repo 裡官方的評估 JSON（`zsceval/scripts/overcooked/eval/results/`）逐一比對。

| Layout | 我們 vs. 官方（6 方法的平均 reward） | Partner 層級相關係數 |
|---|---|---|
| random1 | SP 62.0/62.0 · E3T 127.9/128.4 · FCP 153.7/153.5 · MEP 155.2/155.8 · HSP 144.6/144.2 · COLE 135.9/134.3 | 0.981 |
| random3 | SP 20.9/20.9 · E3T 76.7/77.0 · FCP 89.4/88.8 · MEP 91.9/91.4 · HSP 87.0/87.1 · COLE 75.2/75.0 | 0.992 |
| unident_s | SP 179.7/181.4 · E3T 275.8/275.0 · FCP 303.7/304.0 · MEP 304.8/305.4 · HSP 290.4/290.3 · COLE 253.4/252.6 | 0.996 |

- 90 個 checkpoints 逐一比對：相對誤差介於 −5.3% 和 +4.0% 之間，平均 |誤差| 1.1%。
- 1,800 組（checkpoint × partner）的相關係數是 0.997。
- 剩下的差異來自 stochastic policy 的抽樣（每組我們跑 20 局）。
- Sanity check 也通過：SP 和自己配對（self-play）的分數遠高於和 R 配對（random1：327 vs. 62），符合「SP 只會和自己合作」的已知現象。

**結論：pipeline 和官方實作一致，可以繼續。**

### 3.2 Manipulation check：scripted 隊友真的只改了我們想改的東西嗎？

我們把每個 bot 和同一個 ego（FCP seed 1）配對，分別計算 bot 在前半局和後半局的事件次數（`validate_bots.py`）。

「onion share」= 放洋蔥進鍋 ÷（放洋蔥 + 拿盤子）。1 表示只做洋蔥，0 表示只送餐。數字是 6 局的平均（`results/analysis/bot_validation.csv`）。

| Bot | random1 | random3 | unident_s | 判定 |
|---|---|---|---|---|
| S2 soft p=0.1 / p=0.9（前半局 onion share） | 0.83 / 0.91 | 0.82 / 0.96 | 0.25 / 0.61 | ❌ 前兩張圖幾乎沒差 |
| S2 role：只放洋蔥 / 只送餐 | 1.00 / 0.00 | 1.00 / 0.00 | 1.00 / 0.00 | ✅ |
| S3 ε = 0.1 → 0.4（無效移動次數，前半局） | 7.2 → 12.8 | 5.7 → 10.8 | 12.7 → 21.0 | ✅ 失誤明顯增加，team reward 也隨之下降 |
| S4 soft switch 0.1→0.9（onion share，前半 → 後半） | 0.81 → 0.95 | 0.81 → 0.92 | 0.28 → 0.60 | ⚠️ 變化太小 |
| S4 role switch 洋蔥→送餐（前半 → 後半） | 1.00 → 0.00 | 1.00 → 0.00 | 1.00 → 0.00 | ✅ |

**這是這輪最重要的「方法學」發現之一**：
- 原本照 proposal 做的「偏好參數 p」bot（ZSC-Eval 的 `Noisy_Agent`）在 Coordination Ring 和 Counter Circuit 幾乎不改變分工。原因是它的程式寫成「沒有湯在煮的時候就去放洋蔥」，所以分工主要由當下的遊戲狀態決定，不是由 p 決定。
- 如果沒有做這個檢查，就會以為「convention shift 不影響排名」，但其實是 shift 本身根本沒發生。
- 所以我們把主分析的 S2 和 S4 換成**硬性分工**的 bot（ZSC-Eval 內建的單一任務 script agent），soft 版本只放在附錄對照。
- **建議**：proposal 和最終報告都要寫進「每個 partner pool 都要做 manipulation check」。

另外，ZSC-Eval 的 script agent 在 Counter Circuit 偶爾會因為路徑搜尋失敗而報錯。我們把那一步改成隨機移動。這在 scripted 隊友的 864 萬步中只發生 21 步，影響可忽略。

---

## 4. 結果

資料量：3 layouts × 30 egos × 52 partners × 2 位置 × 10 局 = **93,600 局**（`results/pilot_v1.csv`）。

### 4.1 各 pool 的方法排名（1 = 最好）

| 方法 | R | S0 seed | S1 algo | S2 role | S3 ε-noise | S3 SP-mid | S4 role-switch |
|---|---|---|---|---|---|---|---|
| **random1** | | | | | | | |
| SP | 6 | 2 | 5 | 6 | 6 | 6 | 6 |
| E3T | 5 | 6 | 6 | **1** | **1** | 4 | **1** |
| FCP | 2 | 5 | 2 | 4 | 4 | 2 | 4 |
| MEP | **1** | 3 | 3 | 3 | 2 | 3 | 3 |
| HSP | 3 | 4 | 4 | 5 | 5 | 5 | 5 |
| COLE | 4 | **1** | **1** | 2 | 3 | 1 | 2 |
| **random3** | | | | | | | |
| SP | 6 | 5 | 6 | 6 | 6 | 6 | 6 |
| E3T | 4 | 6 | 3 | 3 | **1** | 4 | 3 |
| FCP | 2 | 2 | 1 | **1** | 3 | 1 | 1 |
| MEP | **1** | 3 | 4 | 2 | 2 | 3 | 2 |
| HSP | 3 | 4 | 5 | 5 | 4 | 5 | 5 |
| COLE | 5 | **1** | 2 | 4 | 5 | 2 | 4 |
| **unident_s** | | | | | | | |
| SP | 6 | 3 | 1 | 6 | 6 | 5 | 6 |
| E3T | 4 | 5 | 6 | 4 | **1** | 6 | 5 |
| FCP | 2 | 6 | 5 | 2 | 2 | 1 | 3 |
| MEP | **1** | 4 | 3 | 1 | 3 | 2 | 2 |
| HSP | 3 | 2 | 2 | 3 | 4 | 4 | 1 |
| COLE | 5 | **1** | 4 | 5 | 5 | 3 | 4 |

（random1 S2 role 中 COLE 196.5、MEP 195.8 幾乎同分。完整分數和 95% CI 在 `results/analysis/scores.csv`；圖在 `figs/{layout}_heatmap.png` 和 `figs/{layout}_ranks.png`。）

### 4.2 RQ1：排名改變是否超出雜訊？（Kendall τ-b vs. R）

| Pool | random1 τ（雜訊線） | random3 τ（雜訊線） | unident_s τ（雜訊線） |
|---|---|---|---|
| S0 seed | **−0.07**（0.33） | **0.20**（0.33） | **−0.33**（0.60） |
| S1 algorithm | **0.33**（0.60） | **0.20**（0.47） | **−0.20**（0.73） |
| S2 role | **0.07**（0.20） | 0.60（0.20） | 1.00（0.33） |
| S3 ε-noise | 0.20（0.20） | 0.60（0.20） | 0.47（0.33） |
| S3 SP-mid | 0.33（0.33） | 0.33（0.20） | **0.55**（0.60） |
| S4 role-switch | 0.07（0.07） | 0.60（0.07） | 0.60（0.20） |

粗體 = τ 低於雜訊線（size-matched split-half 的第 5 百分位）= 排名改變超出「只是換一批隊友」能解釋的範圍。圖：`figs/tau_vs_noise.png`。

讀法：
- **S0 和 S1 三張圖都超出雜訊**。用 RL 訓練出來的其他 agent 當隊友，排名和 R 幾乎無關，甚至負相關。
- **Scripted pools 大多沒有超出雜訊**，但這主要是因為它們只有 2–3 個隊友，雜訊線本身就很低（0.07–0.33），檢定力不足。下面的成對分析更敏感。

### 4.3 成對排名翻轉（顯著 = R 和該 pool 中兩方法差距的 95% CI 都不含 0，且方向相反）

| Pool | random1 | random3 | unident_s | 三張圖都出現的翻轉 |
|---|---|---|---|---|
| S0 seed | 6 | 4 | 6 | **COLE > FCP、COLE > MEP**（R 中相反） |
| S1 algorithm | 2 | 0 | 2 | — |
| S2 role | 0 | 0 | 0 | — |
| S3 ε-noise | 2 | 1 | 2 | **E3T > FCP**（R 中 FCP 領先 13–28 分） |
| S3 SP-mid | 1 | 2 | 2 | — |
| S4 role-switch | 3 | 0 | 0 | — |

（每個 pool 有 15 對方法。self-play 不列入，因為它不是 unseen。完整列表見 `flips.csv`。）

### 4.4 RQ2：各種 shift 對分數的影響（方法 × 個別 bot，`per_bot.csv`）

**E3T 和 FCP 的差距（E3T − FCP），隨隊友失誤率 ε 變化：**

| Layout | R | ε = 0 | ε = 0.1 | ε = 0.2 | ε = 0.4 |
|---|---|---|---|---|---|
| random1 | −26 | +26 | +19 | +21 | +18 |
| random3 | −13 | −1 | +6 | +6 | +8 |
| unident_s | −28 | +8 | +11 | +13 | +17 |

在 random3 和 unident_s 有清楚的**劑量反應關係**：隊友不失誤時兩者差不多（random3 −1、unident_s +8），失誤越多 E3T 領先越多。在 random1，E3T 對所有 scripted bot 都比較好。

**最難配合的隊友是「只送餐」bot**。它完全不放洋蔥，所以 ego 必須獨自負責所有洋蔥。
- random3 上：FCP 110、COLE 101、MEP 104，HSP 只有 76，SP 只有 36。
- HSP 在這個 bot 上的落差，是所有方法中最大的（random1：HSP 110 vs. MEP 147）。

---

## 5. 解讀

1. **R 給出的排名很穩，但它只代表「某一類」陌生隊友。**
   - R 的 20 個隊友都是 RL 訓練出來、有特定偏好但動作「乾淨」的 agents。
   - 在這類隊友上，FCP、MEP 這種 population-based 方法最好。
   - 一旦隊友是會失誤的（S3），或是另一種演算法（S1），排名就換了。
   - 所以 benchmark 報告「方法 A > B」時，應該同時說明「在哪一類隊友上」。

2. **為什麼 E3T 在會失誤的隊友上特別好？**
   - E3T 訓練時的隊友是「自己的策略和隨機策略的混合」，等於一直在和會亂動的隊友練習。
   - 這正好對應 S3 的 shift，所以 E3T 對失誤的隊友特別穩。
   - FCP 和 MEP 的訓練隊友都是會好好合作的 SP agents，所以在 R 上表現好，但遇到失誤的隊友就掉得比較多。
   - **這是「訓練隊友分布 vs. 測試隊友分布」的一個具體例子**，也直接支持 proposal 的動機。

3. **Convention shift 反而影響最小。**
   - 硬性分工的 bot 讓每個方法的分數都大幅改變，但改變的方向和幅度在各方法之間差不多，所以排名沒有顯著翻轉。
   - 合理的解讀：現在的 population-based 方法訓練時已經看過多種分工，所以「隊友習慣什麼分工」不太能區分它們。
   - 這和 docs/plan/NEW.md 裡 H1 的預測一致（capability > convention）。

4. **S0（換 seed）測的是另一件事。**
   - COLE 的不同 seed 彼此非常相容（random1 cross-play 307，接近 self-play 339），所以在 S0 排第 1，但它在 R 上排第 4–5。
   - 注意 S0 和 S1 的隊友會隨 ego 而不同：FCP 是和 FCP 家族配對，COLE 是和 COLE 家族配對。它們**不是同一份考卷**。這需要和負責 framework 的組員討論：最終要不要把它們當成排名的 pool，還是只當作描述性的結果。

5. **「Unseen」的難度差很多。**
   - 在 random1 和 random3，scripted bots 給的分數普遍比 R 高（例如 random3 FCP：R 89 vs. S2 role 127），代表 R 的 bias agents 其實是更難配合的隊友。
   - 只用一種 pool 的平均分數來比較方法，會把「隊友有多難」和「方法有多好」混在一起。這也是 proposal 為什麼要拆 shift 類型的理由。

---

## 6. 限制（報告時要主動講）

1. **Scripted pools 太小，檢定力不足。**
   - S2–S4 每個只有 2–3 個隊友，所以 τ 的 CI 很寬，雜訊線也很低。
   - 「沒有超出雜訊」不能解讀成「排名很穩」。下一輪要把每個 shift 做成更多強度等級（例如 ε 0 到 0.6 共 7 級），畫成曲線。
2. **只有 6 個方法**：TrajeDi 缺 checkpoint。6 個方法的 τ 很粗，交換一對方法 τ 就跳 0.13。
3. **Scripted bots 都來自同一個實作**（ZSC-Eval 的 script_agent）。結論可能有一部分是這個實作的特性，換一種 bot 實作要再驗證。
4. **某些 pool 對某些方法不算 unseen**：
   - HSP 訓練時就是和 bias agents 配對，所以 R 對 HSP 有利。
   - FCP 訓練時用過 SP 的 mid checkpoints，所以 S3 SP-mid 對 FCP 有利；FCP 在 SP-mid 排第 1–2，也符合這一點。
5. **多重比較**：15 對 × 8 個 pool × 3 張圖，偶然出現幾個「顯著」翻轉是可以預期的。所以結論只強調**三張圖都出現**的模式（E3T > FCP 在 S3、COLE > FCP/MEP 在 S0）。
6. **S0/S1 是 ego-dependent 的 pool**（見 5.4），和 R 的比較方式要再討論。
7. **RQ3 還沒做**：沒有 BC-human pool，也沒有每個 layout 的真人排名數字（ZSC-Eval 只公開了跨 layout 合併的排名分布圖）。那張圖裡 E3T 常排在前段，和我們在 scripted pools 看到的方向一致，但這只是定性觀察，**不能當作結論**。

---

## 7. 下一步

依優先順序：

1. **把 S2–S4 做成「強度曲線」**：
   - ε ∈ {0, 0.1, …, 0.6}、多種分工組合、不同的切換時間點（100/200/300 步）。
   - 每個 shift 用 6–8 個隊友，提高檢定力，並畫成「shift 強度 → E3T−FCP 差距 / τ」的曲線。這是最直接把 RQ2 做完整的方法。
   - 成本：每個 layout 約 1–2 小時 CPU。
2. **S5 BC-human 和 RQ3**：
   - 用 Overcooked-AI 的人類資料訓練 BC 模型（或找現成的 BC checkpoint），當作 S5。
   - 寫信給 ZSC-Eval 作者，或從論文附錄找每個 layout 的真人排名，算 τ（pool vs. 真人）。
3. **和負責 framework 的組員一起凍結 protocol**：
   - S0/S1 這種 ego-dependent pool 要怎麼處理。
   - 每個 pool 都要做 manipulation check（這輪的教訓）。
   - 主要統計量：建議用 P(rank flip) 加上三張圖一致性，τ 為輔。
4. **給 survey S0–S5 的組員**：
   - S2/S4 的 soft-preference bot 不能用，要用硬性分工的版本，或自己寫更有區分度的 bot。
   - 也可以找文獻中其他 rule-based 隊友的定義來對照。
5. （可選）random0（Forced Coordination）有 TrajeDi 的 checkpoints，可以把第 7 個方法補進來。

---

## 報告時的三句話版本

> 我們先確認可以完整重現 ZSC-Eval 的評估：90 個 checkpoints，平均誤差 1.1%。接著把同一批方法換成不同類型的陌生隊友：ZSC-Eval 原本的排名在它自己的隊友上三張圖都一致，但換成會失誤的隊友時，E3T 從第 4–5 名升到第 1 名，而且三張圖都顯著贏過 FCP；換成固定分工的隊友，分數變很多，排名卻不太變。所以「哪個方法比較會和陌生人合作」取決於陌生人是哪一種，而在我們測的這幾種 shift 裡，影響最大的是隊友的能力（會不會失誤），不是隊友的習慣。

---

## 附錄 A：檔案與重跑方式

```
experiments/
├── harness.py           # 環境、policy 載入、scripted bots（ε、switch、Safe wrapper）、單組 rollout
├── pools.py             # ego checkpoint 路徑、各 partner pool 的定義
├── run.py               # 平行、可續跑的 sweep，每局一列寫入 CSV
├── compare_official.py  # go/no-go：和 ZSC-Eval 官方 JSON 比對
├── validate_bots.py     # manipulation check（前後半局事件次數）
├── analyze.py           # 分數、bootstrap CI、τ、noise floor、成對翻轉、圖
├── per_partner.py       # 方法 × 個別 bot 的分數表
├── results/
│   ├── pilot_v1.csv     # 原始資料：每局一列
│   └── analysis/        # scores / ranks / tau / flips / behavior / per_bot CSV 與 figs/
└── external/            # ZSC-Eval repo 與下載的 checkpoints（不用 commit）
```

```bash
conda activate zsceval        # Python 3.9、CPU 版 torch
cd RL/final/experiments
python run.py --layouts random1 random3 unident_s --episodes 10 --out results/pilot_v1.csv --workers 15
python compare_official.py results/pilot_v1.csv
python validate_bots.py
python analyze.py results/pilot_v1.csv results/analysis
python per_partner.py results/pilot_v1.csv
```

16 核 CPU、不用 GPU。每個 layout 約 1 小時（約 3,000 組 × 20 局）。
