# S3 Phase 2B

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


[七項回答](reports/phase2b_summary.md) · [證據矩陣](reports/research_gap_evidence_matrix.md) · [方法與重現](reports/reproducibility_audit.md) · [圖表目錄](figures/index.csv) · [新增來源](manifests/additional_partner_inventory.csv)

從包含 experiments、s3_b_reanalysis、s3_phase2_existing_partners 與 s3_phase3_ego_diagnostic 的專案根目錄執行。舊資料和模型不隨包重複提供。

```bash
p=s3_phase2b_action_effectiveness
sha256sum --quiet -c "$p/manifests/files.sha256"
bash "$p/run_existing_analysis.sh"
ANALYSIS_ONLY=1 bash "$p/run_additional_partners.sh"
source "$p/env.sh"
"$py" "$p/scripts/check_outputs.py"
```

完整重現可改用以下入口。Gate 1 未通過時保留 B1、B2 和執行報告，不啟動 B3。使用已存軌跡時可用 ANALYSIS_ONLY=1 免載入新增模型。預設檢查現有檔案，缺少的 B3 對局才啟動原生執行。要由零產生全部新對局，請在另份工作區中使用不含 data/raw/b3_raw_trajectories 的副本，避免改動封存資料。

```bash
bash s3_phase2b_action_effectiveness/run_all.sh
```

以相同路徑解壓後，指定 S3_PYTHON 可覆蓋預設 Python。若只需重做最近鄰和重抽統計，可從已附的 processed 與 results 表執行下列指令。

```bash
source s3_phase2b_action_effectiveness/env.sh
for step in analyze_joint_coverage support analyze_incremental_coverage sampling generate_figures check_outputs; do
  "$py" "$p/scripts/$step.py"
done
"$py" "$p/scripts/support.py" all
"$py" "$p/scripts/check_outputs.py" --zip
```

reports 中研究文字是本次驗證快照，execution_check.md 為重新執行的動態核對。更動資料或門檻後須重審文字與圖說。表格以 UTF-8 CSV 儲存，空白為缺值。results/b3 的 b2_* 表只含新增策略，請用 policy_id 區別參照與評估對象。
