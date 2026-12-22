# S3 Phase 2 · Coordination Ring

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


先讀[結論與七項決策](reports/phase2_summary.md)和[證據矩陣](reports/research_gap_evidence_matrix.md)。三組行為按原生環境分開估計。沒有修改既有 S3 或前期 B 的檔案。

## 資料入口

* [策略清冊](manifests/partner_inventory.csv) · [環境清冊](manifests/environment_inventory.json) · [來源與統計](reports/reproducibility_audit.md) · [相容性測試](reports/compatibility_test_results.md)
* [E1 真人](reports/human_characterization.md) · [E2 R](reports/r_characterization.md) · [E3 checkpoint](reports/checkpoint_validation.md) · [E4 JaxAHT](reports/jaxaht_characterization.md) · [E5 覆蓋](reports/coverage_analysis.md)
* [設定級結果](results/partner_metrics.csv) · [任務級結果](results/subtask_metrics.csv) · [無效事件](results/invalid_interaction_events.csv) · [配對差](results/checkpoint_comparisons.csv) · [七張圖](figures/)
* [公共軌跡](data/common_trajectories/) · [原始及事件檔](data/raw/) · [匯出核對](manifests/export_checks.json) · [上游重跑](manifests/upstream_checks.json)

### 讀取方式

H、R、J 各一份 UTF-8 JSON Lines gzip。每局先列 seat 0 再列 seat 1，鍵為 source、episode_id、player_index、timestep。policy_id 是當前席，partner_id 是另一席，focus 是被分析席。H 兩席都分析。analyzed 表示納入的完整時間範圍。重建主表另需依 partner_metrics 的 primary 排除 bias10_mid 和 J02。sparse_reward 是團隊值，兩席重複，按聯合步只加一次。

action 和 joint_action 用 0 至 5 對應北、南、東、西、STAY、INTERACT。位置是 (x,y)，方向為二維向量。state_before 和 state_after 是正規化物理狀態，dish 代表空盤，soup 代表湯，鍋物件含材料數、已煮步數。J 沒有原生 order_list，留 null。mask_origin 指定來源。H 未記錄向量和隨機種子，腳本參照沒有網路遮罩，均留 null。R 神經策略的向量依前態重建。J 全部原始向量已驗證為六個 1。zsc_interact_allowed 是假設套用相同規則後能否按互動，沒有改寫原動作。task_event 和 invalid_interaction_type 沒有適用事件時留 null。

data/raw 內 H、R、J 的 sources.csv 對應每局的檔案或 trial、起始狀態、總步與納入步數。J 的 seed 為 34957，episode_index 對應 NPZ keys。NPZ 含 401 個狀態切片、400 個雙席動作、遮罩、稀疏和塑形回報、done 與 episode key。原生固定地形取自環境清冊。H 與既有 R 原檔仍在本機舊位置，未複製進壓縮檔。新增 R 原始 JSONL 在 r_pilot 和 r_expansion 的 chunks。所有來源的原生行為與轉移均已另存公共格式。沒有逐步 logits 或人類意圖資訊。

## 從本次輸出重建

所有指令從包含本資料夾的父目錄執行。僅重建統計與圖不需要外部模型。建議 Python 3.10，numpy 1.26.4、pandas 2.2.3、scipy 1.15.3、matplotlib 3.10.9。S3_PYTHON 可指定直譯器。rebuild 會重寫本輪統計、七圖及 E1、E2、E4 表格，其餘研究解讀是本次固定快照。

```bash
p=s3_phase2_existing_partners
S3_PYTHON="$(command -v python3)" bash "$p/rebuild.sh"
```

在本機用 `bash s3_phase2_existing_partners/rebuild.sh` 會選既有的 rl_assignment_3。可用 `sha256sum -c s3_phase2_existing_partners/manifests/files.sha256` 核對原封裝內容。圖片位元可能隨 matplotlib、字型及系統改變。

## 原生資料重建

需要本機既有 experiments/s3、s3_b_reanalysis 及 experiments/external。[前期重現說明](../experiments/s3/REPRODUCE_RESEARCH.md) 提供 R pool 與原始腳本，[S3 環境](manifests/s3_environment.txt) 留存版本。H 檔與外部輸入摘要見[來源稽核](reports/reproducibility_audit.md)。只在全新目錄缺少 J 外部依賴時執行下列安裝。已取得的 121 個檔案可以單獨重跑 download.py 做完整性核對。

```bash
p=s3_phase2_existing_partners
mkdir -p "$p/external" "$p/data/raw" "$p/data/common_trajectories"
j="$p/external/jax-aht"
git init "$j"
git -C "$j" remote add origin https://github.com/LARG/jax-aht.git
git -C "$j" fetch --depth=1 origin 87a9e44b9b4c24167905b462f7bf0e3fc554346b
git -C "$j" checkout --detach FETCH_HEAD
python3.11 -m venv "$p/external/venv"
jp="$p/external/venv/bin/python"
"$jp" -m pip install -r "$p/manifests/jax_requirements.txt"
"$jp" "$p/scripts/download.py"
ln -s ../eval_teammates "$j/eval_teammates"
"$HOME/miniconda3/envs/rl_assignment_3/bin/python" -m pip install --target "$p/external/fast" orjson==3.13.0
```

兩個 runner 可續跑，已有完整輸出會跳過。要從零重跑時請在獨立副本使用空的 data/raw/j、r_pilot、r_expansion。J 的 upstream 核對會執行每一場。R 的 pilot 檢查必須通過後才會啟動擴充。J 需使用獨立的 3.11 環境，避免載入 R 的依賴。

```bash
set -e
p=s3_phase2_existing_partners
bash "$p/run_r.sh"
bash "$p/run_j.sh"
S3_VERIFY_UPSTREAM=1 bash "$p/run_j.sh"
env JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD/$p/external/jax-aht" "$p/external/venv/bin/python" "$p/scripts/compat.py" J
(
  source "$p/env.sh"
  "$py" "$p/scripts/compat.py" R
  "$py" "$p/scripts/extract.py" H R J
  bash "$p/rebuild.sh"
  "$py" "$p/scripts/inventory.py"
  "$py" "$p/scripts/check.py"
)
```

封裝省略 external、快取與安裝日誌。上游 checkpoint 目錄完整雜湊表、設定快照及可重現公共資料均保留。所有摘要只描述本次指定的參照與樣本。
