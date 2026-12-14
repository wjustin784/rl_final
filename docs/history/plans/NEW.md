## 4. Research Questions & Hypotheses（研究問題與假設）

**核心問題**：當 ZSC benchmark 說「方法 A 比方法 B 好」時，這個結論反映的是合作能力，還是只反映了選了哪些測試隊友？

ZSC-Eval 已經發現，換成不同的評估隊友（SP agents、BC human proxy、behavior-preferring partners），方法排名會跟著改變。但這幾種隊友之間同時差了很多東西：能力、合作習慣、會走到的狀態都不一樣。所以目前還不知道是「什麼」讓排名改變，也不知道「為什麼」會改變。我們把這個問題拆成兩個假設：H1 回答「是什麼」，H2 回答「為什麼」。

| 假設 | 問題 | 怎麼衡量 |
| --- | --- | --- |
| H1 Shift-Specific Ranking Instability | 哪些類型的隊友 shift 會讓排名改變，而且改變幅度超出抽樣雜訊？ | 各 partner pool 與參考 pool 排名的 Kendall's τ，並和同一 pool 內的 split-half τ 比較 |
| H2 State Coverage vs. Partner Adaptation | 排名改變的主因，是 ego 進入沒見過的狀態，還是 ego 無法適應新隊友？ | 「只改狀態、不改隊友」對照組和「改隊友」組，各自造成多少 τ 與 Team Reward 下降 |

H1 和補充分析共用同一組評估結果。H2 只需要多跑一組「隨機初始狀態」對照組。兩者都不需要重新訓練任何 ego agent。

### H1：哪些 shift 會讓排名改變？

**參考排名**：以 ZSC-Eval 的 behavior-preferring partners 作為參考 pool，計算 7 個方法的基準排名。之後每個新 pool 得到的排名，都和這個基準排名比較。

**三個 shift 軸**：用同一個參數化的 scripted bot，每次只調整一個參數，其他參數固定。這樣排名的改變就能歸因到單一因素。

| 軸 | 調整的參數 | 強度設定 |
| --- | --- | --- |
| Convention（合作習慣） | 角色偏好 p：0 = 只負責洋蔥和煮湯，1 = 只負責拿盤子和送餐 | p ∈ {0, 0.25, 0.5, 0.75, 1} |
| Capability（能力） | 隨機動作率 ε | ε ∈ {0, 0.1, 0.2, 0.3, 0.4} |
| Non-stationarity（非定常） | 每局中途切換角色的次數 k | k ∈ {0, 1, 2, 4} |

另外保留兩個參照 pool：S0（同演算法、不同 seed 的 checkpoints）和 S5（BC-human，用 Carroll et al. 的 human test split 訓練）。

**橫軸用實測的行為距離**：三個軸的參數單位不同，無法直接比較。所以我們記錄每個隊友的事件計數向量（拿洋蔥、放鍋、拿盤子、送餐等次數），計算它和參考 pool 平均行為的距離，用這個距離當作 shift 強度。這樣三個軸可以畫在同一張「行為距離 → Kendall's τ」的圖上，直接比較哪個軸的曲線下降得最快。

**怎麼判斷「超出雜訊」**：把同一個 pool 隨機分成兩半，計算兩半之間排名的 τ，重複 1000 次，得到 split-half τ 的分布。如果某個 pool 和參考 pool 的 τ 低於這個分布的第 5 百分位，就判定為真正的排名改變，而不是換一批隊友造成的抽樣差異。

**預測**：Capability 和 Non-stationarity 的曲線會比 Convention 下降得更快。理由是 FCP、MEP、HSP 這類方法本來就用多種合作習慣的隊友訓練，convention shift 大致在它們見過的範圍內。隨機動作則會把 ego 推進沒看過的狀態；中途換策略需要 ego 即時適應，而大多數方法沒有這種機制。

**例子**：FCP 在參考 pool 排第一，在整個 convention 掃描中也都維持第一。但當 ε ≥ 0.2 時，MEP 超過 FCP，而且這個交換超出 split-half 的雜訊範圍。

**如果 H1 不成立**：如果所有軸的 τ 都落在雜訊範圍內，代表 ZSC-Eval 看到的排名差異有一部分可能來自抽樣雜訊，現有排名其實比想像中穩健。如果 Convention 反而影響最大，則代表現有 population 方法的訓練多樣性不足。兩種結果都是有意義的結論。

### H2：排名改變是因為陌生狀態，還是陌生隊友？

**動機**：OvercookedV2 指出，Overcooked 中很多合作失敗來自 self-play 的 state coverage 不足，而不是真的不會協調。如果這個說法成立，H1 觀察到的排名改變，可能根本不是在測「和陌生隊友合作的能力」。

**對照設計**：

| 組別 | 隊友 | 開局狀態 | 測的是什麼 |
| --- | --- | --- | --- |
| (a) 狀態對照組 | 參考 pool 中的正常隊友 | 隨機中途狀態（例如鍋中已有洋蔥、手上拿著盤子、檯面散落物件） | 只有狀態陌生，隊友不陌生 |
| (b) 隊友 shift 組 | H1 中造成最大排名改變的 shift 設定 | 正常開局 | 隊友陌生（也會連帶走到陌生狀態） |

**衡量**：比較 (a) 和 (b) 相對於參考排名的 τ 下降量，計算 Δτ(a) / Δτ(b)，也就是陌生狀態本身能解釋多少比例的排名改變。Team Reward 的下降量也用同樣方式比較。

**預測**：在 Capability shift 下，(a) 可以重現 (b) 大部分的排名改變，比例超過一半；在 Non-stationarity shift 下，這個比例會比較低，因為中途換策略需要的是適應隊友，而不只是處理陌生狀態。

**如果 H2 不成立**：如果 (a) 幾乎不影響排名，代表排名改變確實來自隊友適應能力。這表示在我們的設定下，Overcooked 仍然能有效測出 ZSC 能力，等於對 OvercookedV2 的結論提出了反證。

### 補充分析（從同一批資料計算，用於討論與給 benchmark 的建議）

1. **評估成本**：要用多少個隊友，排名才夠穩定（split-half τ ≥ 0.8）？畫出「隊友數量 → split-half τ」曲線，並和一般論文常用的 4–8 個隊友比較。
2. **聚合方式**：改用平均 Team Reward、BR 正規化（BR-Prox）或 worst-case 隊友分數來聚合，排名會不會不同？
3. **與真人排名的對照**：以 ZSC-Eval 發表的真人實驗排名（Coordination Ring、Counter Circuit）作為 ground truth，比較哪一個軸、哪一種強度的 pool 最接近真人排名；BC-human pool 也一起比較。Forced Coordination 沒有真人資料，這點會寫進 limitation。
4. **隊友依賴程度**：加入 null partner（站著不動）和 random partner，測量每個 ego 在多大程度上依賴隊友，用來排除「ego 根本沒在合作，所以排名很穩定」的情況。

### 統計方法

- 每個方法使用多個 training seed，排名比較的是方法，而不是單一 checkpoint。
- 信賴區間用 hierarchical bootstrap：先對隊友重抽樣，再對 episode 重抽樣。
- 排名一致性使用 Kendall's τ-b（可處理同分），每個 layout 分開計算，不跨 layout 合併。
- 除了 τ，也報告每對方法排名互換的機率 P(rank flip)，比單一 τ 值更容易解讀。