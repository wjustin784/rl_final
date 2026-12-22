# 重現與資料出處

1. 預檢查核兩期 manifests/files.sha256，舊分析檔位置與 SHA-256 見 manifests/inputs.csv。Phase 2 的 partner_inventory.csv 和 jax_files.csv 提供舊權重版本。Phase 3 的 sp.json 是 SP 原始 Git blob 清單。額外檔案出處、權重摘要、缺失模型和來源連結見 [候選查核](model_availability_report.md)。未重跑原始評估矩陣。
2. 一般流程使用 Phase 2 env.sh 的 CPU Python 3.10、專案實驗依賴與 fast 目錄，版本見 manifests/runtime.txt。若重建 J 執行環境，依 Phase 2 reports/reproducibility_audit.md 的 pinned checkout、manifests/jax_requirements.txt 和 scripts/download.py 還原 external/jax-aht、external/venv 及 eval_teammates 連結。BC 模式由原 heldout 設定提供，僅改 run_id 與 CPU 檔案分片讀取，沿用 native_j.py。SP 以官方檔案 Git blob 核對後載入原生 experiments.s3.research.run，設定、程式與權重摘要保存於 SP 各階段 provenance.json。執行前確認路徑與原 SHA 一致。
3. B3 使用原有計算器，將兩個讀取器的來源替換為新增正式檔與檔數。data/common_trajectories/R 對應新增 SP，J 對應新增 BC，壓縮 JSONL 的 source 是環境代碼。分析表 source 則區分來源。SP 的 seat 是參照席，player_index 才是被測席。BC 的 seed 是根鍵，episode_index 與 npz keys 對應。每步兩人均有紀錄，只分析 focus 玩家，從未把原有 J、R 或 Phase 3 的軌跡重算為新增觀察。
4. 各組估計採政策、真人、事件或情境格分母，見各報告。重抽種子 21645，3,000 次。b4_pool_coverage 是所有距離及閾值，b4_per_human_improvement 固定 P1 參照，b4_incremental_coverage 由 base 欄標記基準。規則策略以不同規則作區塊，非獨立訓練。抽樣無法克服家族少、示範重疊、參照依賴、短人類軌跡與機會分布差異。
5. logs/tests 和 results/b2/spot_checks.csv 記錄驗證。figures/index.csv 提供圖表單位、分母與 CSV。圖為描述性統計，F6 的區間按群聚估計。封裝時排除 external、快取與大型權重。執行 check_outputs.py --zip 重新計算清單並做 ZIP CRC 驗證。
