# S3 自主迭代研究結果

2026-12-13 在 Lab PC wmnlab-PN63-S1 執行。本輪完成真人微觀量測、官方 R 涵蓋比較、舊 B 接手機會診斷、A1/A2/B 操弄的探索，以及 50 個獨立種子、兩座位的主要驗證。A1、A2、B 目前皆判為 **Inconclusive**。舊 B 的單步失誤方案與初始 A1 導航判為 **Rejected**。此輪沒有候選進入正式池。

## 真人能力差異

86 局、40 位玩家、20 組固定配對，共 8,542 個持有階段。分析按備料、盛湯、出餐分開，以位置和朝向計算到實際完成地點所需的靜態步數下界。備料保留洋蔥箱及檯面取物的來源。分析記錄未完成和檯面落物，也在檯面轉移可識別時重接工作鏈。random0 的下游備料有 642 個完整階段，較舊版只計從洋蔥箱直接取物的指標增加可測範圍。

- **A1。** coordination_ring 完成的 795 個備料階段及 249 個出餐階段，超出靜態路徑的中位數分別為 9、8 步。扣除可識別的候餐 STAY 與碰撞，再依地圖、座位、來源及路徑長度分層後，備料的同配對差異方向跨圖一致性是 62.7% [49.0%, 77.5%]，出餐是 39.7% [20.5%, 60.3%]。這支持局部效率差異可量測，穩定個體特徵的證據仍不充分。
- **A2。** 在持有物且目的地可用、可到達的時段，跨備料與出餐的 STAY 比率相關為 0.88 [0.76, 0.95]（35 人、19 組配對）。這支持共通節奏差異，仍可能受到策略性等待或人機輸入介面影響。
- **B。** 疑似錯誤率同配對方向的跨圖一致性是 71.2% [58.9%, 83.9%]。coordination_ring 的 178 組疑似錯誤中有 30 組重複按鍵，在 20 步內有可辨識有效互動的組，其下一次有效互動相距中位數 11 步。錯誤後同任務由隊友先完成只是可能的接手機會，玩家意圖和因果關係缺乏直接觀察。

[逐玩家微觀資料](results/research/human/profiles.csv) · [工作階段與設限](results/research/human/stages.csv) · [跨配對不確定性](results/research/human_summary/dyad_stability.csv) · [B 錯誤序列](results/research/human/errors.csv) · [檯面交接](results/research/human/handoffs.csv)

## 官方 R 涵蓋範圍

對照 upstream generator 的選擇清單及官方發布 YAML、驗證每個 checkpoint SHA-256。random1 共有 20 個 R 欄位、10 個 bias family，對應 19 份不同權重。每個欄位在 FCP seed 1 與 S2 balanced script、兩座位、四個 rollout seed 下測試，共 320 局。真人與模型比較使用相同場景幾何及 400 玩家步的觀察視窗。比較區間依真人固定 dyad 和 R bias family 重抽樣。[ZSC-Eval 官方產生程式](https://github.com/sjtu-marl/ZSC-Eval/blob/master/zsceval/scripts/prep/gen_bias_agent_benchmark_yml.py) · [官方 checkpoint pool](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool) · [本輪來源與雜湊](results/research/coverage/provenance.json)

| 機會或特徵 | 真人 | R | 判讀 |
| --- | ---: | ---: | --- |
| 慢備料且隊友仍有路徑可補的關鍵放鍋開口／400 步 | 2.000 | 1.675 | 16 個 R 欄位在兩種 anchor 都產生過；尚無 A1 開口缺乏的證據。 |
| 疑似錯誤後有同類可達任務、隊友有路徑，修正至少 4 步／400 步 | 0.412 | 0.097 | 兩個 anchor 都較少，差 0.315 [0.204, 0.426]。這是協作機會的缺口。 |
| 疑似錯誤率，玩家或欄位中位數 | 0.33% | 0.30% | 事件頻率相近，修正時間和可接手性仍有差異。 |
| 可行動備料時 STAY 比率中位數 | 46.9% | 11.4% | A2 涵蓋的線索。真人 20／36 位有兩類足量完成紀錄，R 只有 4／20 欄，跨任務同時比對受限。 |

B.04 重播持洋蔥時操作供應台的錯誤並延後修正。在和 R 相同的兩個 anchor 下，疑似錯誤率 0.47%，可介入延遲修正窗口每 400 步 0.625 次。真人為 0.51%（全局合併）及 0.412 次。這個新 B 增加了缺少的窗口，但密度對搭檔敏感，且在獨立對照中升至 0.950 次。頻率、長度、任務上下文與修正方式尚未同時對齊。舊 B 的 731 次中只有 5 次有低估路徑上可搶先的機會，因此其零接手缺乏鑑別性。[同尺度覆蓋](results/research/coverage_summary/coverage_by_policy.csv) · [比較圖](results/research/coverage_summary/coverage.png) · [協作窗口及敏感度](results/research/gap_refined/gap_coverage.csv) · [覆蓋差不確定性](results/research/gap_refined/human_vs_r_block_bootstrap.csv)

## Ego 鑑別效度

初始最短路徑腳本在窄走道僵持。研究測試改用共享單向通行控制，凍結方法後以 50 個未用於調參的驗證 seed、兩座位執行 1,200 局。Contingent 根據隊友的可見進度觸發支援，yoked 使用另一局的觸發時序，兩者都能執行兩類工作。主要的 A1 2×2 以 A1.40 相對 baseline 的變化比較兩者。

| 事前判準 | 結果 | 判定 |
| --- | --- | --- |
| Team Reward 交互作用至少 +10 分且 95% 區間下界大於零 | +16.20 [11.60, 20.80] | 通過 |
| 完成備料支援的交互作用至少 +1 且下界大於零 | +4.75 [4.21, 5.28] | 通過 |
| 健康隊友時分數差的 95% 區間在 ±10 分內 | −13.20 [−16.00, −10.40] | 未通過 |
| A1 下原有送餐差下界大於 −0.5 碗 | −0.20 [−0.49, +0.09] | 通過 |
| A1 下碰撞率差區間在 ±2 百分點內 | −0.10 [−0.27, +0.09] 百分點 | 通過 |

A1.40 下 contingent 每局比 yoked 多做 0.84 [0.29, 1.39] 次備料，分數差僅 +3.0 [−1.4, +7.2]。Yoked 基準 213.2 分、contingent 基準 200 分，基準差解釋了大部分分數交互作用。A2 的分數交互作用同樣為正（+14.2 [9.8, 18.6]），故現有測試也缺乏 A1 的專一性。B.04 的分數交互作用 −0.4 [−3.0, +2.4]。

事後診斷先在腳本 baseline 的 350 個分叉點各跑 4 個條件，共 1,400 段 60 步回放。該樣本只有 3 種不同的起始狀態結構，分數交互作用約 +0.06 分。為擴大狀態範圍，再從 R 原始軌跡取 709 個分叉點、570 種狀態，跑 2,836 段回放。固定同一初始狀態和動作執行器後，強制一次備料支援在慢速下的額外效益為 +2.68 分 [1.45, 4.08]，首鍋填滿額外提早 1.20 步 [0.82, 1.51]。這支持在特定缺口中，執行支援可以帶來效益。事後分叉直接指定支援動作，Ego 是否能自行辨認何時支援仍須由完整策略對照檢驗，H3c 的事前判準未通過。[R 來源狀態分叉](results/research/branch_r/effects.csv) · [分叉狀態樣本](results/research/branch_r/sample_summary.json)

[固定驗證設計](CONFIRMATORY_DESIGN.md) · [每格結果](results/research/confirm/summary.csv) · [效應與區間](results/research/confirm/effects.csv) · [圖表](results/research/confirm/outcomes.png) · [同狀態分叉結果](results/research/branch/effects.csv)

## 正式池決策

優先保留 B 的修正窗口作未來設計線索。若資料允許，可用不同對手與地圖覆核窗口，設計能區分「提前接手有團隊價值」與一般雙任務能力的正對照。A1 優先釐清是否有超出官方 R 的具體局部模式。A2 應先以可行動時間、設備節奏或策略性等待做獨立控制。

RL 多方法正式評估、R 與 R+S3 的排名比較均以候選通過為前提。此次 FCP 僅作涵蓋分析 anchor。Human Alignment 尚未驗證，資料中也沒有與此新設定直接可比的真人 Ego 排名。完整判定及重跑步驟見 [決策紀錄](DECISION_LOG.md)、[假設狀態](HYPOTHESIS_STATUS.md) 與 [重現指令](REPRODUCE_RESEARCH.md)。
