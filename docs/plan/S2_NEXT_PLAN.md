# S2 下一階段：先把 partner 做到「可證明像 human」，再做 ranking 實驗

## Context
- 12/09 和助教 brainstorm 後的方向（使用者整理，可能有偏差）：
  - **先別跑 ranking 實驗。** 如果 partner 不 make sense，ranking 翻轉也不代表什麼，可能只是 partner 設計有問題。
  - **先確定 partner 像 human。** 用一組指標證明 S2 partner 確實接近 human，最後才拿 6 個方法去配對。
  - Carroll 2019 的 human 資料值得繼續用。
- 助教的其他 comment：
  - SI 和換邊率（SR）只能當 evaluation 指標，不能在 training 時引入，否則等於作弊。
  - 新的 S2 偏向 non-stationary，但不重新 train。
  - 之前的論文都假設隊友是 stationary policy。
  - Switching cost 不一定是最合理的算法；目前也無法量化「指標好不好」。
  - 可以從 bias reward 看出變化的快慢。
- 上週已經有的東西（可沿用）：
  - Human 事件推導，在 `experiments/human_roles.py`。
  - SI、SR，以及 50 步窗格的 trace，在 `harness.py` 的 `trace=True`。
  - `FluidRoleAgent(q)`。
  - R 的 bias agents 可載入，由 `pools.py` 解析 ZSC-Eval 的 yml。
  - Human 資料：`hh2019.csv`，每步都有 state、joint_action、button_press、timesteps_since_interact。

---

## 1. 我對助教意見的理解（和你的理解大致一致，補四點）

**同意：先驗證 partner，再跑實驗。** 這其實就是把「manipulation check」升級成正式的一步，叫 **partner validation**。

我補四點，它們決定這一步要怎麼做才站得住：

1. **「完美的 partner」不存在，要事先定義「夠像」的標準。**
   - 否則永遠無法宣布完成，或者會變成看結果再調標準。
   - 建議的標準是 **human 自己的雜訊上限（noise ceiling）**：
     - 把 human 局隨機分成兩半，算兩半之間的距離 d_hh。
     - partner 和 human 的距離 d_ph 落在 d_hh 的範圍內，就算「和 human 分不出來」。
   - 同時列出 R、RL self-play、BC 的距離當對照。
   - 這樣就能**量化** partner 有多像 human，回應助教「無法量化指標多好」。

2. **用來調參數的指標，不能拿來驗證（避免循環論證）。**
   - 上週的 fluid bot 用換邊率校準 q，又用換邊率驗證，這是循環的。
   - 改成把指標分兩組：
     - **校準指標（calibration）：** 只用來設參數，例如換邊率。
     - **驗證指標（held-out validation）：** 不參與調參，用來證明像 human。
   - 這也呼應助教的「SI/SR 不能在 training 引入」：同一個指標不能既當目標又當評分。

3. **Human 的換邊很可能是「反應式」的，不是隨機擲硬幣。** 這是目前 fluid bot 最大的疑點，也直接關係到 S2 屬於 stationary 還是 non-stationary。
   - 如果 human 換邊是因為隊友在做同一邊、或鍋子狀態改變，那就是 **reactive、stationary** 的 policy：狀態 → 行為的對應是固定的，只是看起來在換。
   - 如果換邊和當下狀態無關，那才是真正的 **non-stationary**（內在偏好隨時間漂移）。
   - 這可以從 human 資料直接量，例如 P(換邊 | 隊友正在做同一邊) 對比 P(換邊 | 隊友在做另一邊)。
   - **量出來的結果決定 S2 的 partner 要怎麼做**，也回答助教的第 3 點：「stationary partner 也會測出 non-stationary 的結果」。

4. **Partner 本身不要再用 script，改用 R 的 bias agents 組合**（呼應助教的「從 bias reward 看出變化快慢」）。
   - 做法：一局之中在不同偏好的 bias agents 之間切換，例如偏洋蔥的 agent ↔ 偏送餐的 agent。切換的時機用 human 資料校準（隨機 hazard 或 reactive 規則，看第 3 點的結果）。
   - 好處 1：每一段都是有能力的 RL policy，排除「隊友是 script」的混淆。上週 E3T > FCP 的翻轉就可能是 script 造成的。
   - 好處 2：和 R 的唯一差別是「會不會換」，正好隔離 S2 要測的面向。
   - Script 版的 fluid bot 保留，當對照組。

---

## 2. 計畫

### Phase A：Human-likeness 指標套件（先定義，不跑任何 ego 實驗）
從 human 資料能量到的指標，分三層：

| 層 | 指標 | 用途 |
|---|---|---|
| 分工 | SI 分布、換邊率、每個角色連續做多久的分布（dwell time） | 校準用換邊率；dwell time 和 SI 分布留作驗證 |
| 反應 | P(換邊 \| 隊友做同一邊 / 另一邊)、P(換邊 \| 鍋子狀態)、換邊前後的事件序列 | 驗證，也用來判斷是 reactive 還是 non-stationary |
| 低階行為 | 閒置比例（stay 動作）、每步按鍵率、互動間隔（timesteps_since_interact）、碰撞或卡住次數、每段完成幾碗湯 | 驗證，確認 partner 不會「統計對了但行為怪」 |

- **距離：** 每個指標用 Wasserstein 或 KS 距離，報告 d_ph 和 noise ceiling d_hh 的比值。
- **整體檢查（選做）：** 訓練一個分類器分辨「human 段」和「partner 段」，準確率越接近 50% 越像。
- **事先寫下**：哪些是校準指標、哪些是驗證指標、「通過」的門檻。這份寫成 `docs/plan/S2_PARTNER_VALIDATION.md`，先給助教看再動手。

### Phase B：把現有 agents 放進同一套指標（零新訓練）
- 對象：human（兩半互比得到 noise ceiling）、R 的 20 個 bias agents、RL self-play、上週的 fluid script bot（q0.1、q0.45）。
- 輸出：「誰在哪個指標上離 human 多遠」的表。這本身就是 (b) 的量化版本：R 缺什麼、缺多少。
- 註：R 和 RL 的行為要和某個隊友配對才量得到。用 RL ego 當隊友（和上週一樣），並把「human 配 human、agent 配 ego」的不對等列為限制，等 S5 的 BC 出來後補 R × BC。

### Phase C：建構候選 partner，迭代到通過驗證
- **C1 bias-switching partner：** 在 2 個或以上不同偏好的 bias agents 之間切換。切換規則依 Phase A 的反應分析決定：
  - 若 human 換邊是 reactive → 規則依隊友或鍋子狀態觸發；
  - 若接近隨機 → 用 hazard rate，從 human 的 dwell time 分布校準。
- **C2 script fluid bot：** 現有的，當對照。
- 迭代規則：只能調校準指標對應的參數；驗證指標只看、不調。
- 需要確認的技術點：`harness.py` 目前每個位置一個 net，要加一個「持有多個 actor、依規則切換」的 partner wrapper。bias agents 的偏好方向從 ZSC-Eval 的 yml 或 `train_bias_agents.sh` 的權重讀出。

### Phase D：通過驗證之後才做（這次不做）
- 6 個方法 × 通過的 partner 的實驗、指標設計（switching cost 或其他）、iff probe。
- 公平性：排除在訓練中用過類似 non-stationary partner 的方法；目前 6 個方法都沒有。

---

## 3. 已決定的事（12/09 討論）
1. **Partner 主線：bias-switching。** Script fluid bot 只當對照組。
2. **「夠像 human」的標準：** noise ceiling 加上指標分組（校準 / 驗證），事先寫下。
3. **S2 和 S4 合併成一個 non-stationary pool。** 對計畫的影響：
   - 合併後的 pool 由幾個**子元件**組成，每個子元件只改一個面向。
     - 你負責的：換角色的頻率和觸發方式（bias-switching）。
     - S4 組員原本的：其他行為變化。開工前先問清楚他目前做到哪、用什麼 partner。
   - 這正好對應助教第 7 點：「最後分析是 pool 中的哪個細項不好」。所以 Phase D 的分析單位是子元件，不是整個 pool。
   - Phase A 的指標套件改成兩人共用；validation 文件也一起寫。
   - **開工前要先做的一件事：** 和 S4 組員對齊子元件清單和分工，並確認共用同一套 harness 和指標程式。
4. **這一階段的交付物：** validation 文件，加上一張「各 agent 在各指標上離 human 多遠」的表，下次給助教看。

## 4. 檔案
- 新增 `experiments/human_likeness.py`：human 和 agents 的指標計算、noise ceiling、距離。重用 `human_roles.py` 的 `human_events()` 和 `harness.py` 的 trace。
- `harness.py`：加 trace 需要的低階統計（stay 比例、互動間隔），以及 bias-switching partner wrapper。只做增量修改。
- 新增 `docs/plan/S2_PARTNER_VALIDATION.md`：事先寫下的指標、門檻、校準和驗證的分組。
- 不動 HW3 原檔，也不動 ZSC-Eval 原碼。

## 5. Verification
- Noise ceiling 合理：human 兩半的距離要明顯小於 human 和 R 的距離，否則指標本身沒有鑑別力。
- 指標程式用同一套程式跑 human 和 agents；human 事件仍以送餐對得分 96% 作為正確性檢查。
- Bias-switching partner：確認切換真的發生（trace 中的角色變化）、每段仍能正常完成湯。
- 全程不跑 6 方法的 ranking 實驗，直到 Phase C 有 partner 通過事先寫下的門檻。
