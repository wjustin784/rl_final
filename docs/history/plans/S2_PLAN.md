# S2（Convention / Role）重新設計：以 human 為 gold standard 的分析與計畫

## Context
上次和教授、助教開會（meeting.txt）後，專案方向要調整。你被分配負責 S2，需要：
1. 確認我們對新方向的理解；
2. 補上教授和助教提出的 challenge；
3. 規劃一個能回應這些 challenge 的 S2 版本。

---

## 1. 我對會議的理解，以及和你的理解哪裡不同

### 共識（你的理解正確）
- 教授的立場：AHT 的 ground truth 是「和 human 合作得好」，human evaluation 是 golden standard。
- 助教的重述，教授接受了：
  - 現有 proxy（ZSC-Eval 的 R pool、BR-Prox 等）只涵蓋 human 的少數幾個 aspect。
  - 我們要找出它們漏掉的 aspect，並補上這個 gap。
  - 這樣以後的研究不用做 human eval，也能評估方法。
  - 這是教授要的 **constructive** 貢獻。
- 所以每個 pool 都要說清楚兩件事：(a) human 有這個特性，而且重要；(b) 現有 pool 沒有這個特性。

### 我想補充或修正的三點
1. **目標不是「讓 partner 越像 human 越好」，而是「每個 pool 隔離出一個 human aspect」。**
   - 要整體像人是 S5（BC-human）的工作。
   - S2–S4 的價值在於可分解、可解釋：能說出「是哪一個 aspect 讓排名和 human 不一致」。
   - 如果把 S2 做得太擬真（同時帶有失誤、切換、偏好），就會違反教授要的 *if and only if*，因為分不清是哪個能力造成的。
   - 結論：**realism 和 isolation 之間有 tension**。原則是「aspect 的參數要從 human 數據取值，但一個 pool 只動一個 aspect」。
2. **教授最在意的其實是 validity，而不是 human-likeness。** 原話：「這就是這個 project 核心……驗證不了的話這個 project 的核心就沒了」。
   - 意思是：在 S_k 上表現好 ⇔ ego 具備能力 k，而且要排除其他原因。
   - 你的理解裡沒有涵蓋這一點。它應該是 S2 計畫的主軸。
3. **在 human-gold 的框架下，「和 R 排名不一樣」本身已經不是證據。**
   - 教授舉例：拿 10 個 random policy 一定也會不一樣。
   - 所以 pilot 的 τ 和 flip 結果要換一種用法：它們只能說明「這個 pool 帶來 R 沒有的資訊」，不能說明「這個資訊和 human 有關」。
   - S0/S1（換 seed、換演算法，屬於 AI–AI 的 shift）可以轉成**負對照**：示範「和 R 不一致，但和 human 無關」的 pool 長什麼樣子。

### 會議中的 challenge 清單
| # | 誰提的 | Challenge | 目前狀態 |
|---|---|---|---|
| C1 | 教授 | 非 human 的 pool 和 R 不一致，不會削弱 ZSC-Eval | pilot 的敘事踩在這裡，需要改寫 |
| C2 | 教授 | 每個 pool 要寫出「human 為什麼有」和「現有 pool 為什麼沒有」 | S2 只有口頭說「有人喜歡送餐」 |
| C3 | 教授 | **iff validity**：在 S_k 表現好 ⇔ ego 有能力 k，並排除其他原因 | 完全沒做 |
| C4 | 教授 | 不知道 S0/S1 為什麼重要 | 建議改成負對照 |
| C5 | 助教 | 報告要先寫 hypothesis 和預期結果，再看實驗 | 下次報告的格式 |
| C6 | 教授 | 不要把 Claude 生成的漂亮圖攤開；要想清楚報告順序和想要什麼 feedback | 下次由你主導敘事，我只協助整理 |

---

## 2. S2 特有的問題（我查 code 後發現的）

### 問題 1：R 其實已經部分 cover convention
- HSP 的 bias agents（也就是 R pool）在訓練時，會對以下事件加 hidden reward shaping：
  - `pickup_onion_from_O`
  - `PLACEMENT_IN_POT`
  - `pickup_dish_from_D`
  - `delivery`
  - 權重在 `[-20:0:10]` 之類的範圍抽樣
- 出處：`external/ZSC-Eval/zsceval/scripts/overcooked/shell/train_bias_agents.sh`
- 也就是說，**「偏好某個子任務的隊友」正是 HSP 設計 R 的初衷**。這直接打到 C2 的 (b)。
- 這也可能解釋 pilot 的結果：S2 有 0 個 flip。
- S2 要成立，必須指出 HSP 型 partner 和 human 在 convention 上**還差在哪裡**。候選答案：
  - **Rigidity / commitment**：HSP agent 仍然在最大化 sparse reward（權重 0.1–1），遇到情況會退回去完成任務。human 可能更「堅持自己的分工」，或者分工比較絕對。
  - **Role 分布**：human 的分工程度（specialization）分布，可能和 R 的 20 個 agent 不同，例如更偏向兩極。
  - **Layout-induced role**：human 在不同地圖上的分工方式不同，例如 unident_s 天生就有分工。
- 以上都是**要用 human 數據驗證的假設**，不是先射箭再畫靶。
- 如果驗證後發現 human 的分工 R 已經涵蓋，S2 的結論就是「convention 已被 HSP 型 pool 涵蓋」。這也是一個 constructive 的 negative finding，而且和 pilot 的 0 flip 一致。

### 問題 2：pilot 的 S2 指標沒有 isolate 能力
- 目前用的 raw reward 同時混入了 ego 的 motor skill 和 convention adaptation 兩種能力。
- 「只送餐」bot 讓所有方法都大幅掉分，可能只是因為工作量變大，和 ego 會不會補位無關。

### 可用資源
- **Human-human 軌跡**：Carroll et al. 2019（human_aware_rl repo）有舊版 layout 的 human-human 資料。
  - 地圖對應：coordination_ring = random1、counter_circuit = random3、asymmetric_advantages = unident_s。
  - 本機還沒有這份資料，需要下載並確認路徑。
- **ZSC-Eval 的 human 實驗**：
  - `zsceval/human_exp/` 有完整的 flask 遊戲網站和 agent_pool，random1 和 random3 的 benchmark config 都在。
  - 但 `data/trajs` 沒有隨 repo 釋出。
  - `assets/human_overcooked_results.png` 只有合併的排名分布。值得注意的是：在 human episode return 上，E3T 排第 1 的比例最高（約 24%），和我們 S3 的發現同方向。
- **我們現有的 code**：
  - `experiments/pools.py`：`S2_conv`、`S2_role`、`S4_role`
  - `experiments/harness.py`：rollout，以及每個 agent 的事件計數
  - `experiments/validate_bots.py`：manipulation check
  - `experiments/analyze.py`：hierarchical bootstrap、τ、flips
  - 這些都可以直接重用。

---

## 3. S2 v2 實驗計畫（hypothesis-first 格式，回應 C5）

### Aspect 定義
**Role commitment**：human 隊友常會固定負責一部分子任務（拿洋蔥、放鍋 vs. 拿盤、裝湯、送餐），而且不輕易改變。和這種隊友合作需要的能力是：**從行為推斷對方的分工，並補上互補的子任務（complementing）**。

### H 表
| H | 假設 | 預期結果 | 測法 |
|---|---|---|---|
| H2a | Human 有明顯而且持久的分工 | human 的 specialization index (SI) 明顯高於 SP 類 agent | Step 1 |
| H2b | R（HSP bias agents）的分工程度或堅持度不像 human | human 和 R 的 SI 或 persistence 分布有顯著差異；如果沒有差異，S2 就是 negative finding | Step 1 |
| H2c | 指標 M_S2 能 isolate complementing 能力（iff） | 會補位的 probe ego M_S2 高、不會補位的低，而且和 ego 的 skill 無關 | Step 3 |
| H2d | M_S2 對 human 表現提供 R 以外的資訊 | 控制 R 分數後，M_S2 仍能解釋 human 或 BC proxy 上的排名 | Step 5 |

### Step 1：Human grounding（回應 C1、C2；約 1 天）
- 下載 Carroll 2019 的 human-human 資料，用舊版 MDP 重播或直接讀取 state，數出每個玩家的子任務事件，和 harness 的事件定義一致。
- 指標：
  - **SI** = 每個玩家在「洋蔥類」vs.「盤子/送餐類」事件中的佔比，越偏向單一類越高。
  - **Persistence** = 以 50 步為窗格，主要角色切換的次數。
- 用同樣的指標算以下 agent 的分布：
  - R 的 20 個 agent
  - 6 個 ego 的 self-play
  - 現有的 S2 bots
- 產出：一張 SI × persistence 的分布圖（human vs. R vs. RL vs. bots），作為 S2 的動機，或作為 negative finding 的依據。

### Step 2：用 human 數據校準 S2 pool（約 0.5 天）
- 不再用二元的 {只放洋蔥, 只送餐}，改用 human SI 分布的分位數（例如 25/50/75/90%）決定 bot 的分工比例和堅持度。
- 一個 pool 只動 role 這個因素。motor noise 固定為 0，不做切換，以維持 isolation。
- 延續 `pools.py` 的 `SinglePeriodScriptAgent` 和我們自己的 wrapper，加入「機率 q 執行指定角色、1−q 自由行動」的參數。
- Manipulation check 沿用 `validate_bots.py`。

### Step 3：iff validity，使用 probe egos（回應 C3，**核心**；約 1–1.5 天）
- 寫一組能力已知的 scripted probe ego，做 2×2 設計：

|  | 會補位（推斷對方角色，做互補子任務） | 不會補位 |
|---|---|---|
| **高 skill** | P_adapt | P_fixed（固定做某一角色）、P_greedy（只做最近的子任務） |
| **低 skill（ε = 0.2）** | P_adapt + ε | P_fixed + ε |

- 再加一個 oracle 上限：P_oracle，直接被告知對方角色。
- 候選指標：
  - (i) raw reward
  - (ii) **M_S2 = reward(ego, role bot) / reward(ego, 同一個 bot 底子但不帶角色)**：用相同 motor 能力的 partner 當分母，抵消 skill。
  - (iii) 回歸殘差：控制 R 分數。
- **通過條件**：
  - 「if」：會補位的 probe，M_S2 在兩個 skill 層級都高。
  - 「only if」：不會補位的 probe，M_S2 都低。
  - 排除其他原因：skill 的主效應不顯著。
- 用 bootstrap CI 判斷。
- 交叉檢查（discriminant）：P_adapt 在 S3（ε）上不應該因為會補位就特別占優。
- 如果 raw reward 不通過但 M_S2 通過，就直接回答了教授「怎麼排除其他原因」。

### Step 4：套用到 6 個 RL 方法（約 0.5 天，CPU）
- 用通過 Step 3 的指標評估 SP、E3T、FCP、MEP、HSP、COLE。
- 報告兩件事：
  - 誰會補位、誰不會；
  - 和 R 相比，M_S2 是否帶來 R 以外的資訊（排名、partial correlation）。

### Step 5：Criterion validity（回應 H2d；需要和組員協調）
- 選項 A：用負責 S5 的組員做的 BC-human 當 human proxy（成本最低，但 BC 本身也是 proxy）。
- 選項 B：用 ZSC-Eval 的 flask 網站做小規模 human study（組員和朋友，random1，6 個方法）。這是 gold standard，但 n 會很小。
- 選項 C：只用論文中的 human 排名（只有 6–7 個點，檢定力很弱）。
- 我的建議：A 當主要方法，B 作為小規模 sanity check。需要在組內決定。

### (選做) RL causal probe
- 如果 compute 允許，在一張圖上用 ZSC-Eval 的 FCP 訓練腳本做兩個版本：訓練 pool 加入 role bots，和不加。
- 預期：M_S2 上升，R 分數持平。
- 這可以把「能力 → 分數」從 scripted probe 推廣到 RL ego。

---

## 4. 要修改或新增的檔案（在 experiments/ 底下，不動 HW3 原檔，也不動 ZSC-Eval 原碼）
- `human_roles.py`（新）：讀取 human-human 資料，計算 SI 和 persistence；也能對我們的 CSV 事件算同樣的指標。
- `pools.py`：新增 `S2v2_*`，用 human 分位數參數化的 role bots。
- `probes.py`（新）：P_adapt、P_fixed、P_greedy、P_oracle，以及加 ε 的版本。重用 `harness.py` 的 script agent 介面。
- `harness.py`：允許 ego 也使用 scripted probe（目前只支援 NN ego）。
- `analyze.py`：新增 M_S2 指標、2×2 validity 檢定和 partial correlation。
- `docs/plan/S2_PLAN.md`：以上 H 表和設計，作為組內的討論文件。

## 5. Verification
- **Step 1**：human 事件數的總和和每局 soup 數一致（數法正確）；R 和 bots 用同一套程式計算。
- **Step 2**：bot 的實際 SI 落在目標分位數 ±0.05 內（manipulation check）。
- **Step 3**：P_oracle ≥ P_adapt > P_fixed，P_greedy 介於兩者之間（sanity）；2×2 效應的 CI 符合通過條件。
- **全程**：hierarchical bootstrap，B = 1000，沿用 `analyze.py`。

## 6. 下次 meeting 的報告方式（回應 C5、C6）
- 順序：aspect 定義 → human 證據（Step 1 的圖）→ H 表 → validity 結果（2×2）→ 套用到 RL 方法 → 想要的 feedback。
- 由你主導敘事。圖要少，每張圖都要對應一個 H。

## 7. 待和你或組員確認
- Step 5 要選 A、B 還是 C；是否要做小型 human study。
- 其他人負責的 S3/S4 是否也採用同一套「human grounding → probe iff → 套用」框架。建議全組統一。
- S0/S1 是否正式改成負對照。
