# 重現與資料驗證

[執行入口](../README.md) · [查核清冊](../manifests/experiment_inventory.csv) · [模型來源及摘要](../manifests/checkpoint_inventory.csv) · [歷史與預留種子](../manifests/seed_inventory.csv) · [設定摘要](../manifests/design.sha256)

## 環境與檔案

* 工作專案 commit 8769dea9ea71f0223bc1d16629982190428909f9。既有 S3 與 Phase 2 包含未追蹤輸出，單靠此 commit 無法重建。實驗沿用 [ZSC-Eval f940869](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95)、[原權重快照](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/a39b45a326c6fb9c4aee79550903a7de702c6974/random1) 和 Phase 2 的 env.sh。所用 Python 為 rl_assignment_3 的 3.10，Torch CPU、原生隨機策略。upstream_source 保存此次重用的本機程式快照，外部 ZSC-Eval 本體及大型權重不重複封裝。
* E6 從 Phase 2 的 R.jsonl.gz 逐局補回兩口鍋和隊友持物，與既有 R_tasks.csv 對照。data/raw/e6 下按原相對路徑保存 480 份原始 trace 檔及六份 R 來源表。包含重複設定以便核查，主分析只留 19 份。data/processed/attempts.csv 用 episode_id 加取物步為唯一鍵。context_matched_events.csv 的 attempt_weight 用於起始情境，completed_weight 用於額外匹配終點的完成事件。事件可以出現在多組配對，338,884 列不是獨立樣本。
* data/raw/smoke 與 data/raw/evaluation 各有上游 runner 的 config、provenance、episodes.csv 和分塊 trace.jsonl.gz。使用 experiments.s3.research.run 與原始 network_action。未跳過任何局。獨立[煙霧驗證](../manifests/smoke_checks.json)及[正式驗證](../manifests/evaluation_checks.json)記錄實際用過的種子。seed_inventory 的 reserved only 是 Stage 0 的規劃狀態。兩批各 16,000、80,000 聯合步。逐局檢查初始狀態、狀態連續、兩席遮罩、意圖與執行動作、回報及動作替換數。
* E7 沿用 Phase 2 的 extract.process 與 context，僅在本輪 Python 行程替換資料讀取來源與輸出位置。data/common_trajectories/R.jsonl.gz 是 **E7 正式局** 的 160,000 個雙席紀錄。兩席重複團隊回報，每個聯合步只加一次。data/processed/R_*.csv 為兩席事件。formal_attempts.csv 只含被測 Partner。全局有效放料、裝湯、出餐含櫃台再取後進展，A 僅限直接搬運。
* 模型未參與 E6 選樣的條件係指 SP1 和 FCP2 的具體權重。FCP1 與 FCP2 同方法，不代表演算法層級獨立。舊權重與大檔不用 Git 版本號替代內容摘要。固定來源缺失或檢查失敗時停止。

## 統計與品質

篩選率、路徑、進展窗口及預測目標見 [PLAN](../PLAN.md) 和 [outcomes](../configs/outcomes.yaml)。每組只有既定的 25 種子，兩席為同一區塊。均值和差值以 3,000 次百分位重抽估 95% 區間。E6、E7 的 selected_intervals 以共同區塊次數重抽，匹配權重固定。E6 全配對與選定組使用不同但等價的索引重抽與多項式重抽，故端點可有微小差異。E7 低減高的 B 欄是可定義的逐局比率配對差，正文則採整體 V/I 的高減低，取自 selected_intervals。E8 以固定樣本外損失按種子重抽，沒有將相鄰視窗視為獨立樣本。缺角色、零機會、無未來或未成功的延遲均保留缺值。E8 少於 5 個種子的分組不報區間。

[獨立檢查](../manifests/output_checks.json) 驗證每格兩側權重、測試集唯一性、所有 21,800 個時點的歷史分子分母和未來事件。由持物轉移獨立重建放鍋、取湯與交付，核對 116 個瓶頸起點及 74,969 筆樣本外預測的數量與分組。三種未通過狀態均在隔離的閘門測試中停止。run_all.sh 在已存軌跡上重建統計與圖表後逐檔核對一致。此後補上瓶頸窗口敏感度與分工圖的逐種子點，另於隔離副本測試 replay_tables.sh。歷史訓練日誌與先前 pilot 具體檔案的逐位一致性仍無從驗證。

本次只評估固定 2 × 2 設計。圖表和報告標示該樣本的策略 ID 與結果。沒有預先註冊於外部服務，也未以配對檢定聲稱策略身分以外的因果效果。
