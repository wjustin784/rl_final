# S3 實驗與報告索引

最新的 [Phase 4C 結論](s3_phase4c_task_compensation/reports/summary.md) 顯示，持續限制確實降低搭檔的任務完成量，但 SP1 和 FCP2 都沒有增加淨接手率。兩鍋共用操作位置，受限搭檔反覆重試時常佔住該位置，因此目前不適合用這組搭檔進行正式補償能力排名。

| 階段 | 主要報告 |
|---|---|
| 初期研究 | [總結](experiments/s3/FINAL_REPORT.md) · [B 驗證](experiments/s3/B_VALIDATION_REPORT.md) |
| B 再分析 | [結果](s3_b_reanalysis/research_report.md) |
| Phase 2 | [既有搭檔](s3_phase2_existing_partners/reports/phase2_summary.md) |
| Phase 2B | [動作有效性](s3_phase2b_action_effectiveness/reports/phase2b_summary.md) |
| Phase 3 | [Ego 診斷](s3_phase3_ego_diagnostic/reports/phase3_summary.md) |
| Phase 4 | [研究方向探索](s3_phase4_gap_exploration/reports/phase4_summary.md) |
| Phase 4B | [單步執行限制](s3_phase4b_controlled_capability/reports/phase4b_summary.md) |
| Phase 4C | [搭檔驗證](s3_phase4c_task_compensation/reports/partner_validation.md) · [補償試驗](s3_phase4c_task_compensation/reports/ego_compensation.md) · [證據矩陣](s3_phase4c_task_compensation/reports/evidence_matrix.md) |

各階段保留原始目錄結構，方便腳本跨階段讀取設定。GitHub 版只收錄腳本、設定、驗證清單、文字報告與部分彙總數據。完整重算需另備原始實驗包、對應版本的執行環境及外部模型。各階段原始報告引用的逐局資料、圖表、執行紀錄及完整包校驗清單可能只存在於本地。共用的 harness.py 和 pools.py 保留此倉庫原有版本，與原始實驗使用的版本有差異。


## 執行位置

從倉庫根目錄先執行 `cd s3_b`，再依各階段 README 操作。[初期 S3 腳本](experiments/s3/) 保留 Python 模組名稱 `experiments.s3`。各階段的相對路徑均以本目錄為起點，另有說明的離線重算指令則在各階段子目錄執行。

`experiments/` 下的共用程式、人類資料與既有 CSV 透過相對符號連結沿用倉庫上層的資源。外部依賴需先安裝在倉庫根目錄的 `experiments/external/`。請在支援符號連結的環境執行。
