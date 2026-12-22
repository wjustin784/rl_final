# S3 Phase 3 · Downstream Evaluation Utility

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


**結果**　共同支持通過，兩個 Ego 對同一組搭檔的回報差方向相反。B 的額外預測價值仍不確定，暫不擴大。

[七題總結](reports/phase3_summary.md) · [證據矩陣](reports/research_gap_evidence_matrix.md) · [事前規則](PLAN.md) · [資料查核](reports/preflight_audit.md) · [重現稽核](reports/reproducibility_audit.md)

| 階段 | 文件 | 主要資料 |
|---|---|---|
| E6 | [匹配與失敗案例](reports/e6_matched_partner_validation.md) | [171 對](results/e6/all_candidate_pairs.csv) · [任務門檻](results/e6/candidate_pair_summary.csv) · [選樣](manifests/selected_partners.json) |
| E7 | [下游協作](reports/e7_ego_coordination_diagnostic.md) | [逐局](results/e7/episode_metrics.csv) · [差中差](results/e7/ego_sensitivity.csv) · [重新匹配](results/e7/partner_characterization.csv) |
| E8 | [增量效用](reports/e8_incremental_utility.md) | [特徵](results/e8/feature_dataset.csv) · [預測](results/e8/heldout_predictions.csv) · [樣本外比較](results/e8/model_comparison.csv) |

## 從壓縮檔分析

解壓後使用 Python 3.10，numpy 1.26.4、pandas 2.2.3、scipy 1.15.3、matplotlib 3.10.9、PyYAML、orjson 3.13.0。從包含 s3_phase3_ego_diagnostic 的父目錄執行。建議另取副本以保留原封裝雜湊。

```bash
sha256sum -c s3_phase3_ego_diagnostic/manifests/files.sha256 --quiet
cd s3_phase3_ego_diagnostic
bash replay_tables.sh
```

此入口不使用外部權重。它以封裝的直接搬運事件重做 E6，重算選定組的 E6、E7 配對區間，從保存的 E8 特徵表重新擬合模型，核查轉移、結果、分折、門檻與圖。E7 原始對局、逐局表和 E8 特徵不由此入口重建。文字報告為此次研究快照。可用 S3_PYTHON 指定直譯器。

## 在原專案完整執行

需保留既有 experiments、s3_b_reanalysis、s3_phase2_existing_partners 及原生環境依賴。原專案已具備這些檔案。[重現稽核](reports/reproducibility_audit.md)列出版本與模型來源。以原專案根目錄為起點。

```bash
cd s3_phase3_ego_diagnostic
bash run_all.sh
```

也可依序執行以下各步。run_e6.sh 內含 audit.py，獨立執行稽核的方式為 `(source env.sh && "$py" "$p/scripts/audit.py")`。

```bash
bash run_e6.sh
bash run_e7.sh
bash run_e8.sh
```

run_all.sh 只有在 Gate 1 為 Pass、選定組非空且與 E6 明細一致才會繼續。獨立的 E7、E8 入口亦檢查閘門。既有完整對局會先驗證後重用。從零重跑請將本輪資料夾解壓至乾淨的專案副本，只在該副本把 data/raw/smoke 和 data/raw/evaluation 移至備份位置。權重只依既有快照恢復，沒有重新訓練。煙霧測試通過才啟動正式對局。

所有 CSV 比率為 0–1，V100、invalid_per100 是每百步次數。缺值不補成零。座標原點左上，動作依序北、南、東、西、STAY、INTERACT。E6 的 player_index 是被測 Partner 席，E7 的 seat 是 Ego 席。selected_episodes.csv 單獨統一為 Partner 席。E7 的回報差為 P2 減 P1，B 差為 P1 減 P2。E8 的損失差為基準減擴充，正值才表示改善。
