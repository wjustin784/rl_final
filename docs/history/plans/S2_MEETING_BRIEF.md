> **更新：** 夜間實驗的完整結果和新的 Q&A 在 `S2_OVERNIGHT_SUMMARY.md`，請先讀那份。這份 brief 的 §1–§3 仍適用；§4–§5 的假設已經有結果了。

# S2 討論準備：和助教 meeting 用

> 用法：先讀 §1–§5，約 25 分鐘，這是你要講的內容。再看 §6–§7，約 15 分鐘，這是助教可能問的問題和你想問的問題。
> 完整設計見 `S2_PLAN.md`。這份是精簡版，只放需要開口講的東西。

---

## 1. 開場一句話（30 秒）
「上次教授提醒我們 human 才是 gold standard。所以我們把 S2 重新定義成**一個 human 有、但現有 partner pool 沒有涵蓋的 aspect**。這次想請助教幫我們確認兩件事：**這個 aspect 的定義**，以及**我們打算怎麼證明 S2 真的在測這個能力**。」

## 2. 我們對上次會議的理解（2 分鐘）
1. AHT 的終極目標是和 human 合作。ZSC-Eval 這類 partner pool 是 human evaluation 的 **proxy**。
2. 我們的貢獻（助教上次的重述）：找出現有 proxy 漏掉的 human aspect，並補上這個 gap。
3. 所以「在某個 pool 上和 R 排名不同」本身不是證據，因為隨便拿 random policy 也會不同。每個 pool 都要說明三件事：
   - (a) human 有這個特性；
   - (b) 現有 pool 沒有這個特性；
   - (c) 在這個 pool 表現好 ⇔ ego 有對應的能力（教授說這是 project 核心）。

**想確認：** 這樣理解對嗎？

## 3. S2 的 aspect 定義（3 分鐘）
**Role commitment（分工承諾）**
- **Human 有**：人和隊友合作時，常常會自己固定負責一部分工作，例如「我負責洋蔥、你負責盤子和送餐」，而且不太會改。
- **需要的 ego 能力**：從隊友的行為推斷他負責什麼，然後**補上互補的工作（complementing）**。
- **現有 pool 有沒有**：這是我們發現的問題，見下一節。

## 4. 我們發現的問題：R 可能已經部分涵蓋 S2（3 分鐘，主動講）
- R（ZSC-Eval 的 20 個 HSP bias agents）在訓練時，對「拿洋蔥、放鍋、拿盤子、送餐」都加了隨機權重的 reward shaping。
  - 出處：`ZSC-Eval/.../train_bias_agents.sh`
- 也就是說，**「偏好某種工作的隊友」本來就是 HSP 設計 R 的目的**。
- 我們 pilot 的 S2 是 0 個顯著翻轉，可能正是因為這樣。
- 所以 S2 要成立，必須證明 human 和 R 在分工上**仍有差距**。候選的差距有兩個，都還沒驗證：
  - **堅持程度**：HSP agent 最終仍在追求出餐分數，遇到情況會放棄偏好；human 可能更固執。
  - **分工程度的分布**：human 可能比 R 更兩極，例如很多人完全只做一種工作。
- 如果 human 數據顯示 R 已經涵蓋這些，S2 的結論就是一個 **negative finding**：「convention 已被 HSP 型 pool 涵蓋」。這也算 constructive 的發現。

## 5. Hypothesis 與實驗設計（8 分鐘，**這是最想拿到 feedback 的部分**）

| H | 假設 | 預期看到 | 怎麼測 |
|---|---|---|---|
| H2a | Human 有明顯而且持久的分工 | human 的分工程度 > SP 類 agent | Carroll 2019 human-human 資料（已下載） |
| H2b | R 的分工程度或堅持度和 human 不同 | 兩者的分布有顯著差異 | 用同一套事件計數比較 human 與 R |
| H2c | S2 指標**只**反映 complementing 能力 | 見下方 2×2 | Probe egos |
| H2d | S2 指標提供 R 以外、和 human 有關的資訊 | 控制 R 分數後，仍能解釋 human（或 BC proxy）的排名 | 需要 human 或 BC 資料 |

**H2c 的設計：回答教授的 iff 問題**
- 我們自己寫 scripted ego，所以**它有沒有 complementing 能力是已知的**：

|  | 會補位 | 不會補位 |
|---|---|---|
| **操作好** | P_adapt | P_fixed（固定只做一種工作） |
| **操作差（加 20% 隨機動作）** | P_adapt + ε | P_fixed + ε |

- **通過條件**：
  - S2 分數高 ⇔ 左欄（會補位）；
  - 上下兩列（操作好壞）不影響分數。
- **指標**：
  - 直接用 reward 會混到操作能力，因為操作差的分數一定低。
  - 所以改用 **reward(對 role bot) ÷ reward(對同一個 bot 但不帶角色)**：用同樣操作水準的隊友當分母，消掉操作能力的影響。
- 如果 raw reward 不通過、比值通過，就可以直接說明「我們怎麼排除其他原因」。

## 6. 助教可能問的問題（先準備好）

| 可能的問題 | 建議回答 |
|---|---|
| Human 真的會固定分工嗎？證據呢？ | 這是 H2a，我們不先假設它成立。Carroll 2019 的 human-human 資料已下載，會先量化；如果結果不成立，S2 就調整定義 |
| HSP 已經有了，S2 有什麼新的？ | 這正是 H2b。新意只可能在堅持度或分布形狀；量出來沒有差距，就報 negative finding |
| Scripted probe 和 RL agent 差很多，結論能推廣嗎？ | Probe 的用途是**驗證指標本身**，因為只有 probe 的能力是已知的。推廣到 RL 的部分，選做：訓練一個在 pool 裡加了 role bot 的 FCP，預期 S2 分數上升、R 分數不變 |
| Human 數據從哪裡來？只有 6 個方法，檢定力夠嗎？ | 三個選項：BC-human 當 proxy、用 ZSC-Eval 的網站做小型 human study、或用論文的 human 排名。只有 6 個點確實太少，所以想請教助教建議（見 §7） |
| 為什麼一個 pool 只動一個 aspect？Human 是全部混在一起的 | 混在一起的版本是 S5（BC）在做。拆開是為了回答「proxy 和 human 的差距，來自哪個 aspect」，這就是 constructive 的部分 |
| Ratio 指標會不會不穩？ | 分母接近 0 時會爆掉。備案是改成差值，或用回歸控制，以 probe 的驗證結果選出最好的一個 |

## 7. 想問助教的問題（最後 5 分鐘，**一定要問**）
1. 「aspect = human 有 + 現有 pool 沒有 + iff validity」這個三段式的標準，是否就是教授要的？
2. 用 scripted probe 驗證 iff，教授會接受嗎？還是一定要 RL ego？
3. Human criterion 的部分（H2d），在課程時程內，BC proxy 夠嗎？還是建議做小型 human study？
4. 如果 H2b 不成立（R 已涵蓋），以 negative finding 寫進報告可以嗎？

---

## 附：名詞速查
- **R pool**：ZSC-Eval 官方評估用的 20 個 HSP bias agents，是我們的「官方排名」基準。
- **Probe ego**：我們自己寫的規則型 ego，能力是設計好的，用來測指標準不準。
- **iff validity**：「pool 分數高 ⇔ 有該能力」，雙向都要成立，而且要排除其他因素。
- **Pilot 數據（備用）**：
  - S2 role bots 讓所有方法都大幅掉分，但 0 個顯著排名翻轉。
  - R 的排名在 3 張圖都一致：MEP > FCP > HSP > COLE/E3T > SP。

---

## 更新：Step 1 結果（已完成，取代 §4–§5 中 H2a/H2b 的「待驗證」）
- 程式：`experiments/human_roles.py`、`experiments/s2_roles_fig.py`
- 圖：`experiments/results/analysis/s2_roles/s2_specialisation.png`
- 數字：`experiments/results/analysis/s2_roles/summary.csv`
- 資料：Carroll et al. 2019 human–human 軌跡，以白名單 unpickler 讀取後轉成 CSV。事件偵測檢查：96% 的局，偵測到的送餐次數和得分次數吻合。

| 指標（3 張圖的範圍） | Human | R | RL self-play | S2 bots |
|---|---|---|---|---|
| 平均 SI | 0.42–0.49 | 0.62–0.89 | 0.40–0.64 | 0.62–0.82 |
| 完全專一 (SI ≥ 0.8) | 12–21% | 47–82% | 6–38% | 41–61% |
| 換邊率（50 步窗格） | 38–49% | 未測 | 未測 | 未測 |

- **H2a 不成立**：human 沒有明顯而持久的分工，比較像通才，而且常換邊。
- **H2b 成立但方向相反**：R（以及我們的 S2 bots）比 human 更專一。
- **新方向（要問助教）**：
  - S2 改成 role fluidity，可能和 S4 合併；
  - 依 human 的 SI 分布重新加權 R（human-calibrated R）。
- **限制**：
  - human 是和 human 一起玩，R 是和 RL ego 一起玩；
  - human 是 2019 年的新手受試者，每張圖 16–19 局；
  - R 的換邊率還沒測。
