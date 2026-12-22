# 重現稽核
主倉庫 8769dea9ea71f0223bc1d16629982190428909f9，早期未追蹤的研究目錄與外部模型仍需保留。見 preflight_audit、manifests/environment.txt、checkpoint_inventory、seed_inventory 與 README。使用 rl_assignment_3 Python 3.10 CPU，六個 rollout worker，每個單執行緒，無 GPU、無訓練。原輸入不覆寫。前期 env.sh 只借用依賴路徑。設計及校準選擇是本機雜湊紀錄，非外部預註冊。

## 記錄格式
data 各階段每局一份 gzip JSON，依序是 job、400 步、末態。job 包含階段、對手、臂、兩機率、種子、Ego 席。步列依序為前態、雙遮罩、Partner 提案、實際雙動作、合格類別、u、兩方事件、原稀疏分。下一列前態即本步後態。Ego 提案永遠等於實際動作。Partner 提案與實際不等時，合格類別即原因。0–3 為方向、4 停留、5 互動。原生環境 seed=s。以 10s+3×Ego席位 為起點，+0 與 +1 分別設 Torch CPU Ego、Partner 狀態，每次推論分開還原保存。+2 設 NumPy default_rng 一次取 400 數，u[t] 供當步。不同條件及模型共用相同序列，政策輸入和後續提案可變。清冊 confirmatory 是預留。

## 分析
episode_metrics 為每局。EA/EB/ED 與 PA/PB/PD 分別為 Ego、Partner 放料／取湯／送達；opp 可操作步，proposal 合格提案，supp 抑制，lost 未受抑制但未推進（全資料 0），cost 新增停留，max_run 最長連續抑制。attempt 每次取物，direct 直接完成，time 耗時總和。intervention_grid、by_agent 均值欄位中 seed、seat 不作推論。stats 率用合計分子除合計分母，rate 含兩類所有提案，supp_rate 按任務。圖 2、3 括號為相應分母。圖 8 使用共同權重。chains 的 actor 是提供者。時間窗與情境細節見補償報告。

均值以雙席種子為區塊，位置與條件一起重抽 10,000 次，階段起始 seed+999。95% 百分位 CI。中位數與 IQR 取雙席平均後的種子分布，比例的分位取種子內比例。dz 為差值均值除以其種子樣本標準差。未定義比例留空，SP1 裝湯 P1−P2 有 3/10000 次重抽分母為零，另列 boot_n。保留所有零分。次要分析、首次機會恢復及探針均屬描述或探索，未作多重比較校正。短樣本區間不可解讀成等效。確認性樣本為零。

## 驗證
全量原生轉移重播見 logs/replay。run_all.sh 用已封裝對局重算並核對四張主要表之 SHA256，沒有重抽新的對局。可在副本的空 data 子目錄從頭生成。原始模型、環境與論文全文不隨包散發。離線重算沿用已抽好的 handoffs、decisions、attempts 與 probes，原生路徑才重建這些資料。
