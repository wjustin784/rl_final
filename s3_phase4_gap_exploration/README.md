# S3 Phase 4 · Coordination Ring

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。

[一頁摘要](reports/phase4_summary.md) · [事前計畫](PLAN.md) · [結果](reports/pilot_experiment_results.md) · [Gate A](reports/research_direction_decision.md)

[文獻](reports/literature_review.md) · [21 篇矩陣](results/literature_evidence_matrix.csv) · [資源](reports/repository_audit.md) · [候選判斷](reports/candidate_gap_assessment.md) · [證據界線](reports/research_gap_evidence_matrix.md) · [未啟動設計](reports/final_experiment_design.md) · [正式狀態](reports/final_experiment_results.md) · [重現稽核](reports/reproducibility_audit.md)

解壓後在本目錄執行，先驗封裝再復算。無需模型或網路推論。

```bash
sha256sum --quiet -c manifests/files.sha256
python3.11 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements.txt
PYTHON=.venv/bin/python bash scripts/run.sh
```

在原工作區也可用以下指令重建輸入與查核模型。

```bash
py=../s3_phase2_existing_partners/external/venv/bin/python
"$py" scripts/source.py
PYTHON="$py" bash scripts/run.sh
"$py" scripts/check.py --upstream
```
