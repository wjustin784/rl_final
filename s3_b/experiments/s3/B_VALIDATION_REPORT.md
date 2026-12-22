# S3 動作可靠度與評估效度驗證

## 8.1 Executive Summary

在 Lab PC wmnlab-PN63-S1 重用 Carroll 2019 真人資料與官方 R 的 320 局 random1 軌跡，驗證疑似錯誤指標，另做動作遮罩消融、第二地圖檢查和同狀態補位回放。

**B 的判定為 Revise。** 真人確實會送出不改變物件的輸入，且其後有可觀察的任務延滯。官方 R 的動作遮罩排除了多種真人可按出的無效操作，構成特定錯誤型態的涵蓋缺口。但收緊到「隊友有路徑可在自行修正前接手」後，樣本很少，尚不足以確認一般性的補位機會缺口。現有 B 的兩次無效按鍵與等時 STAY 對逐步狀態及團隊結果完全等價，無法把動作可靠度與等待時間區分。這個版本暫不入正式 S3 Pool。

## 8.2 Metric Validation

查核既有 [metrics.py](metrics.py)、[observations.py](research/observations.py)、[summarize.py](research/summarize.py)、[gap_coverage.py](research/gap_coverage.py) 與舊版 simulator 動作可用性。使用已對齊的 Carroll 原始步號，保留有完整 400 玩家步的區段。以分層固定種子抽出每種結果類別最多三筆真人與 R 轉移，檢查按鍵、前後持物與目標狀態。探索規則見 [B_VALIDATION_DESIGN.md](B_VALIDATION_DESIGN.md)。

| Metric | 原始定義 | 發現的問題 | 修正與判定 |
| --- | --- | --- | --- |
| Invalid Interaction Rate | 無效果 INTERACT ÷ INTERACT | 等湯、合理的重複嘗試、同時競爭及按錯鍵均可能進分子 | 保留為互動結果統計，分列候餐與競爭，作描述性指標。 |
| Suspected Error Rate per Step | 疑似錯誤 ÷ 所有遊戲步 | STAY、輸入頻率與角色暴露不同 | 保留與舊結果對照，主要並報每非 STAY 步與每 INTERACT。 |
| Suspected Error Rate per Interaction | 疑似錯誤 ÷ INTERACT | 不同政策可允許的 INTERACT 不同 | 比較實際輸入構成，另列遮罩共同可用情境。 |
| Context-conditioned Error Rate | 過往只描述各標籤的計數 | 異質情境與限制使整體率難解釋 | 疑似錯誤 ÷ 同目標地形、持物與可用狀態下的非 STAY 機會；另列同情境 INTERACT 分母。共同支持取每群至少 100 次非 STAY 的 strata，以真人非 STAY 分布加權。 |
| Recovery Latency | 下一次任意有效互動 | 可轉去做盤子或別口鍋，錯置成原任務修正 | 只計被選中的未滿三料鍋、已可盛的鍋或送餐點之相同目標事件。主比較使用有固定 30 步後續的組，分別由本人、隊友或同時完成。未恢復記 30，較晚截尾事件單獨列。 |

**舊分類及實際核對案例**

| 類別 | 條件 | 抽樣轉移 |
| --- | --- | --- |
| effective | INTERACT 改變持物，或在無共享歸因問題時改變目標內容 | 真人 trial 17、座位 0、步 530 在 (4,1) 放入洋蔥，持物由洋蔥轉空。 |
| contested | 兩人同時對同格 INTERACT，當事玩家無效果 | R bias3_mid、FCP、seed 61500、R 座位 1、步 177，兩人競爭 (2,2) 檯面。排除疑似錯誤。 |
| cooking_wait | 持盤對烹煮中的鍋互動，未盛湯 | R bias4_final、FCP、seed 61500、座位 1、步 162 持盤對 (4,1) 按鍵。鍋尚不可盛，保留為等待或提早嘗試。 |
| facing_floor | 朝空走道或界外互動，無狀態效果 | 真人 trial 24、座位 1、步 477，向 (1,1) 互動，手空且維持手空。 |
| hands_full_at_dispenser | 持物時向洋蔥、番茄或盤供應台互動，無效果 | 真人 trial 67、座位 1、步 445，持湯面向 (1,4) 洋蔥台，互動後仍持湯。 |
| serving_without_soup | 對出餐口互動但手上沒有湯 | 真人 trial 96、座位 1、步 668，手空在 (3,1) 按出餐，無出餐事件。 |
| incompatible_pot_item | 空手或持湯對鍋互動，無效果 | 真人 trial 66、座位 1、步 689，持湯操作 (4,3) 鍋，持物不變。 |
| counter_no_transfer | 檯面互動未交換物件，且非同時互動競爭 | 真人 trial 9、座位 0、步 312，手空操作空檯面。可能是等待交接時提早按鍵。 |
| pot_not_available | 其餘無效果 INTERACT 的舊類別，實際常是鍋滿或持盤對空鍋 | R bias1_final、script、seed 61503、座位 0、步 128，持洋蔥朝 (4,1) 滿鍋按鍵。可能是對狀態過早嘗試。 |

分類保留為輸入與前後狀態的描述。抽樣可以檢查是否誤讀事件、等待或同格作用，沒有玩家意圖的標註資料，不能用這些轉移估計真正操作錯誤的精確率。四類相容性不符另作較嚴格代理，檯面與鍋的可用性另報。完整抽樣含前後 State、Joint Action 與事件索引。

[39 筆核對表](results/b_validation/summary_final/case_review.csv) · [原始前後 State／Action](results/b_validation/audit_full/audit_cases.jsonl.gz) · [全數分類計數](results/b_validation/summary_final/taxonomy_counts.csv)

## 8.3 Experiment Results

### Experiment 0 — 指標驗證

- **Objective／Hypothesis**　狀態效果可由紀錄可靠判定，但疑似錯誤須依情境和政策可用性解讀。
- **Experimental Setup／Metrics**　固定抽樣種子 31647，39 筆真人及 R 的分類核對。完整離線分析涵蓋 1,160 個玩家視窗，包括 488 個真人、320 個既有 R、32 個新 B、160 個 R 遮罩消融及 160 個 R 第二地圖視窗。
- **Results／Interpretation**　有效互動、合理候餐與同格競爭可從前後 State 區分。R 的 random1 疑似錯誤 614 次都落在鍋不可用類別。四個相容性不符類型在 15,292 次 R 互動中為零。舊版環境會從 policy 可選動作移除這四類及若干檯面操作，仍允許部分鍋容量或煮湯階段的嘗試。[ZSC-Eval 遮罩實作](https://github.com/sjtu-marl/ZSC-Eval/blob/f940869afc42b688332a385892d8dbb57a190f95/zsceval/envs/overcooked/Overcooked_Env.py)
- **Limitations／Decision**　無效果可測，玩家意圖不可辨識。保留事件類型、暴露分母與可觀察的任務恢復。先前以任意成功互動當成修正的指標不作結論依據。

### Experiment 1 — 真人、官方 R 與 B 的比較

**Objective／Hypothesis。** 檢查人類是否有更多可操作的可靠度差異，以及現有 R 與 B 覆蓋了哪些種類。先對齊幾何和遊戲步數，再分別處理分母、動作遮罩、位置及搭檔。

**Experimental Setup／Metrics。** 主比較用 coordination_ring 的 18 組真人固定 dyad，共 102 個 400 玩家步視窗，官方 R 的 20 個欄位、10 個 bias family、320 局與 B.04 的 32 局。B 含 ring 與 unrestricted path 兩個版本，搭檔保持相同。FCP seed 1 是凍結且在之前實驗可重現的 learned anchor。S2 balanced script 提供可解讀、同時能做備料與出餐的 scripted anchor。兩者用來看搭檔依賴性，單一 FCP 初始化及手寫規則不代表整體 RL 人口。區間由真人固定配對、R family 或 B seed 重抽樣，各群 4,000 次。B 只有四個 seed，區間呈現這批資料的變異。

| Metric | Human［95% CI］ | 官方 R［95% CI］ | B.04［95% CI］ | Human − R［95% CI］ |
| --- | --- | --- | --- | --- |
| 無效／INTERACT | 212／2,477，8.56% [5.74, 12.97] | 1,354／15,292，8.85% [4.22, 15.94] | 52／1,402，3.71% [2.67, 5.28] | −0.30 pp [−8.00, 6.56] |
| 疑似錯誤／步 | 207／40,800，0.507% [0.351, 0.699] | 614／128,000，0.480% [0.287, 0.681] | 52／12,800，0.406% [0.281, 0.547] | +0.028 pp [−0.229, +0.307] |
| 疑似錯誤／非 STAY | 207／19,035，1.09% [0.73, 1.62] | 614／112,706，0.54% [0.33, 0.76] | 52／9,077，0.57% [0.40, 0.83] | +0.54 pp [+0.12, +1.11] |
| 疑似錯誤／INTERACT | 207／2,477，8.36% [5.57, 12.96] | 614／15,292，4.02% [2.58, 5.75] | 52／1,402，3.71% [2.67, 5.28] | +4.34 pp [+1.01, +9.25] |
| 遮罩允許情境，疑似錯誤／INTERACT | 15／2,285，0.66% [0.28, 1.12] | 614／15,292，4.02% [2.53, 5.66] | 0／1,350，0% | 共同情境的非 STAY 加權差見下段 |
| 同一任務恢復，30 步限制平均 | 864 步／48 組，18.00 [14.72, 22.10] | 282／33，8.55 [4.67, 15.81] | 43／12，3.58 [2.00, 5.67] | +9.45 步 [+1.30, +15.26] |
| 保守搶先機會／400 玩家步 | 2／40,800，0.0196 [0, 0.0481] | 0／128,000 | 0／12,800 | +0.0196 [0, 0.0481] |

四種相容性不符類型共占真人 169／2,477 次互動；R 為 0／15,292，B 為 52／1,402，B 的 52 筆均是持物時互動供應台。只對照真人與 R 可用的 6 個共同情境，固定真人非 STAY 暴露權重後，疑似錯誤率為 **0.172% [0.078, 0.285] 對 1.331% [0.944, 2.396]**，差 −1.158 個百分點 [−2.230, −0.755]。因此分母和允許的情境會改變排序。用相同玩家視窗匹配近似起始距離、同貨物、同前態情境與同目標的方向動作，真人原錯誤組的 30 步內耗時長 +5.88 步 [2.19, 8.90]（25 組、11 dyad），R 只找到 7 組可配對。這是情境控制的關聯診斷，仍有策略與未觀察優先序混淆。

**補位窗口。** 先找持物相容且仍欠一個洋蔥的目標鍋、可盛湯鍋或送餐口。一筆疑似錯誤還需對應可達的同目標任務。腳本以方向、站位、取物及 INTERACT 成本估算隊友路徑，保守版在起點把對方位置視為障礙。若有較急的可盛湯工作或持不相容物件，列在原工作成本，不納入可搶先分子。有本人修正觀察時，要求隊友估計完成步數嚴格小於本人實際修正時間。隊友先完成及右設限另外報。真人、R、B 分別有 55、41、13 個同目標組，48、33、12 組具有完整固定觀察期，觀察到隊友先完成 4、8、11 次。廣義篩檢值為 0.059、0.025、0.344 次／400 玩家步，真人與 R 差 0.034 [−0.011, +0.085]。這個篩檢並非可行路徑的數學上界。真人要前往哪個鍋及對方是否會讓路仍未觀察到。此處只估潛在介入，不能從同目標事件推論誰本來必須完成它。

**Sensitivity／Decision。** FCP 和 script 下 R 每步疑似錯誤為 0.494% 與 0.466%，但同任務恢復的限制平均為 6.2 與 10.5 步。再用官方 random3 的 20 個欄位跑 160 局，真人與 R 的每步率為 195／40,800（0.478%）與 66／64,000（0.103%）；R 仍無相容性不符互動，且兩個 anchor 為 8／32,000 與 58／32,000。random3 的 R 同任務固定追蹤只有 3 組。另做 160 局配對遮罩消融，同一權重、搭檔、座位和 seed，僅停用 R 的動作遮罩。疑似錯誤從 339／64,000 增至 28,187／64,000（配對差 +43.51 個百分點 [30.93, 56.36]），平均隊伍分數由 138.88 降至 108.75。此為分布外機制檢查。H3b 支持特定輸入型態與恢復速度的差距，較嚴格的可補位缺口仍未確認。

[主比較與分布](results/b_validation/summary_final/comparison.csv) · [效果區間](results/b_validation/summary_final/differences.csv) · [共同情境](results/b_validation/summary_final/human_r_common_support.csv) · [逐組恢復與設限](results/b_validation/audit_full/task_recovery.csv) · [配對遮罩消融](results/b_validation/summary_final/paired_mask_ablation.csv) · [比較圖](results/b_validation/summary_final/comparison.png)

### Experiment 2 — 同狀態補位價值

- **Objective／Hypothesis**　同一個可觀察的任務需求下，支援應增加淨 Team Reward，且最好在 B 下比等時延遲更有價值。
- **Experimental Setup**　既存 300 局 B.04 中共有 406 次啟動，依每局首個剩餘至少 60 步的錯誤起點選取 221 個前態，來自 48 個有樣本的 seed。未按有無支援成功篩選。每個前態執行正常、兩次無效按鍵加停頓及九步 STAY，在每種條件各跑支援與不支援。共 1,326 段，79,560 轉移。共享導航、動作執行器和確定性後續策略。保留 64 個有原工作衝突、支援規則沒有啟動的狀態。
- **Metrics／Results**　全樣本的 B 支援淨效益為 +3.60 分 [1.98, 5.40]，36 個配對分叉得分增加、185 個相同、0 個減少。支援每個起點多花 12.12 個備料步 [10.95, 13.28]，完成支援備料 +0.66 [0.58, 0.73]，Ego 原有出餐 +0.04 碗 [−0.04, 0.14]。指定首筆同目標放鍋的 60 步限制時間沒有提早。與正常條件比較，B 的支援額外效應為 −1.88 分 [−4.76, +0.94]。
- **Interpretation／Limitations**　只差一顆料且 Ego 可支援的 47 個前態有 +5.83 分收益 [2.50, 10.00]，Ego 自己少送 −0.32 碗 [−0.50, −0.15]，顯示團隊得益伴隨原工作轉移。回放只衡量 60 步與這套共享策略，立即放鍋時間不代表後續路線和分工沒有作用。
- **Decision**　**442 組 B／等時控制逐步 State、工作事件與分數完全相同。** 這種支援在部分隊友延遲的情境有價值。此動作模型無法提供獨立於等時延遲的可靠度刺激。

[回放每格原始結果](results/b_validation/compensation/branches.csv) · [配對效應與區間](results/b_validation/compensation/effects.csv) · [回放摘要](results/b_validation/compensation/manifest.json)

### Experiment 3 — 自主補位鑑別

- **Objective／Hypothesis**　具相同基本準備與出餐能力的兩個 Ego 應能在健康條件下等效，並在 B 條件下呈現適當的支援差與實際分數優勢。
- **Experimental Setup／Metrics**　重用獨立 50 個 seed、兩座位、每格 100 局的 contingent/yoked × normal/B.04 2×2。Contingent 看當前隊友進度。Yoked 共用任務及導航，以另一局的固定時序觸發支援。B 臂原屬探索分析。另重新以 simulator 驗證 300 局 B 完整策略軌跡中所有 812 次 B 按鍵，以排除事前指定一次支援的短回放限制。
- **Results**　正常隊友平均分數 200.0 vs 213.2，B 隊友 194.6 vs 208.2。交互作用 **−0.40 [−3.00, +2.40]**。B 下 contingent 適時支援計數平均 1.10、yoked 為 4.00，差 −2.90 [−3.37, −2.42]；原工作出餐差 −0.91 [−1.15, −0.68] 碗。B 下兩者碰撞率差約 −0.49 個百分點。每一筆 B 按鍵改成 STAY 都產生相同後續狀態及當步分數，配對軌跡有 120,000 步。
- **Interpretation／Limitations**　健康條件已有 −13.2 分差 [−16.0, −10.4]，超出先前 ±10 分等效門檻。對只看狀態歷史與自身動作的 Ego，B 與等時延遲也無法互相分辨。能觀察他人實際按鍵的策略需另行檢驗。
- **Decision**　H3c 未通過，這個版本不進一步展開正式獨立種子測驗。沿用這組不可區分的操弄增加樣本，無法解決刺激辨識問題。

[2×2 原始每格資料](results/b_validation/policy_check/old_factorial_cells.csv) · [2×2 效應](results/b_validation/policy_check/old_factorial_effects.csv) · [完整策略軌跡回放稽核](results/b_validation/policy_check/manifest.json) · [效益與分數圖](results/b_validation/compensation_and_policy.png)

## 8.4 Additional Experiments

| 額外實驗 | 為何需要 | 設計與結果 | 判斷 |
| --- | --- | --- | --- |
| 動作遮罩配對消融（已執行） | 分辨 R 的錯誤型態是模型能力或接口約束 | 160 對同權重同 seed。取消 R 遮罩後每步疑似錯誤增加 43.51 個百分點，隊伍表現下降。 | 官方環境限制屬可測原因；消融策略不能當真人近似。 |
| random3 官方 R（已執行） | 檢查比較方向與搭檔依賴 | 160 局，嚴格相容性錯誤仍為零，但總疑似率與兩位 anchor 的差異大。 | 型態缺口比總率更穩定。 |
| 同場景方向動作對照（已執行） | 檢查慢恢復是否只是原本長路徑 | coordination_ring 同方同目標近距離配對 25 組真人，錯誤後長 5.88 步。 | 長修正的關聯在線索配對後仍存在，缺乏意圖標記。 |
| 可見物件錯置版 B（尚未執行） | 增加相同時間的 STAY 無法產生的可見任務差異 | 候選設計使用原本持洋蔥的策略，在放鍋途中將洋蔥誤置在可達空檯面，再以原策略取回。要求同一狀態的等時等待和有意交接雙重對照。不更改地圖或重訓 Ego。 | 目前同地圖只觀察到 4 筆 8 步內同人取回的洋蔥檯面鏈，random3 有 1 筆。這些可為暫放，不足以當錯置頻率。需先核對可見事件的自然支持，再選正常等效的正負控制。 |

## 8.5 Iteration History

| Iteration | 問題 | 修改 | 結果與決策 |
| --- | --- | --- | --- |
| 1 | 每步錯誤率掩蓋操作暴露量 | 新增每互動、每活躍動作、共享遮罩情境 | 排序依分母和可用情境而變。保留三種分母及明確的有效情境。 |
| 2 | 錯誤後的任意成功互動會高估任務恢復 | 相同目標事件、固定觀察長度、可達路徑與原工作 | 真人修正時間較長，但嚴格的接手機會太少。收回一般性的介入頻率缺口判斷。 |
| 3 | R 沒有四類相容性錯誤 | 查遮罩、配對消融及第二地圖 | 兩地圖官方 R 都沒有該輸入類型，移除遮罩後大量出現。 |
| 4 | B 延遲較長仍無法確認可靠度專一性 | 正常、B、等時延遲的同狀態支援回放 | 支援在部分情境有效，但 B 與等時延遲狀態完全相同。 |
| 5 | 舊的對照在 baseline 不等效 | 逐筆全策略 replay 檢查刺激能否被看見 | 812 次 B 按鍵與 STAY 等價。停止擴大此版本的 H3c 測試。 |

## 8.6 Hypothesis Status

| Hypothesis | Supporting Evidence | Missing Evidence | Status |
| --- | --- | --- | --- |
| H3a 真人能力特徵 | 真人有可核對的相容性不符輸入，部分同任務的修正較慢。 | 何者是失誤、意圖、跨局的個體可靠度及操作原因。 | 部分支持可觀察行為。 |
| H3b R 涵蓋缺口 | 官方遮罩造成特定輸入類型的結構缺口。同任務修正的限制平均在主圖較短。 | 存在可經 Ego 搶先完成的實質缺口尚未有足夠事件。B 在相同目標上的恢復分布也未對齊真人。 | 支持型態缺口。介入缺口 Inconclusive。 |
| H3c B 評估效度 | 部分慢速缺口可由支援改善 Team Reward。 | 等效的正常對照、可靠度特有可觀測刺激、適切的自主反應與完整分工維持。 | 現版未通過。 |

## 8.7 Final Decision

**Revise。** B 的研究價值在於測量不同類型錯誤之後的恢復與可介入時間。現版可當成短暫延遲的研究對照，無法作為弱可靠度的正式評估 Partner。下一版應先建立一個有真人上下文證據且可在狀態中辨認的工作缺口，並比較有意交接與相同延遲，再對正負對照先做健康隊友等效檢查。本輪未重訓或擴大正式 RL 評估。

## 8.8 Reproducibility

- 基底 Git commit **8769dea9ea71f0223bc1d16629982190428909f9**，ZSC-Eval snapshot **f940869afc42b688332a385892d8dbb57a190f95**。專項程式在 S3 工作目錄，[原始碼 SHA-256](results/b_validation/provenance.json) 已保存。Carroll pickle SHA-256 與實際命令見 [離線輸入資訊](results/b_validation/audit_full/manifest.json)。
- 官方 policy pool 固定版本 **a39b45a326c6fb9c4aee79550903a7de702c6974**，新增兩臂診斷用 seed 61500、61501；舊 R 另含 61502、61503。全策略對照種子 63400–63449 及舊 yoked timing 來自 [獨立驗證設定](results/research/confirm/config.json)。保留 [遮罩消融 runtime 說明](results/b_validation/unmask/control_provenance.json) 與 [random3 官方權重雜湊](results/b_validation/random3/provenance.json)。
- 先前 S3 結果位置與本輪新增結果在 [重現指令](REPRODUCE_B_VALIDATION.md) 列出。逐步、逐事件、逐局、彙總 CSV 與圖表均可由命令重建。
