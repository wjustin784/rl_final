# S3 Phase 4B · Controlled Capability Heterogeneity

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。

[中文摘要](reports/phase4b_summary.md) · [設計](PLAN.md) · [文獻與可行性](reports/intervention_feasibility.md) · [模型與種子](reports/preflight_audit.md)

[干預測試](reports/intervention_validation.md) · [校準](reports/calibration_results.md) · [驗證](reports/partner_validation_results.md) · [Pilot](reports/pilot_ego_evaluation.md) · [補償](reports/compensation_analysis.md) · [確認狀態](reports/confirmatory_results.md) · [證據矩陣](reports/research_gap_evidence_matrix.md) · [重現細節](reports/reproducibility_audit.md)

620 局在 data，按階段的 CSV 在 results。figures/01–10 依序為機制、成本、剖面、搭檔進展、回報、損失、Ego 分工、共同機會、交棒、交互作用。Gate 2 未通過，confirmatory 目錄留空。
 
## 離線分析
在解壓後的本目錄使用 Python 3.10，建議先驗原包再於副本重算。無需模型。
 
```bash
sha256sum --quiet -c manifests/files.sha256
python -m pip install numpy==1.26.4 pandas==2.2.3 matplotlib==3.10.9 orjson==3.13.0
bash recompute.sh
```

## 原生完整流程
由 rl_final 根目錄執行，保留 Phase 2、3、4 及 experiments 的原目錄與權重。runner 只補缺少的局。若需從零推論，在獨立副本解壓時排除 data 下的 gz，保留子目錄。env.sh 使用原實驗依賴，S3_PYTHON 可指定相容直譯器。
 
```bash
bash s3_phase4b_controlled_capability/run_all.sh
sha256sum -c s3_phase4b_controlled_capability/manifests/outcomes.sha256
```

scripts/roll.py 共用於校準、驗證和 Ego，載入鎖定值並檢查前一關。configs/pilot.yaml 是 evaluation.yaml 的同名設定副本，實際參數見 results/calibration/selected_parameters.json。請勿對已存在的對局更換設定。 
