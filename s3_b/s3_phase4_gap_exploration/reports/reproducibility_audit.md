# 重現與限制
工作區基底 8769dea9ea71f0223bc1d16629982190428909f9。早期 S3 成果未追蹤，僅 checkout 不足。封裝內事件足以離線復算。configs/lock.sha256 與 logs/freeze 是事前本機紀錄，未外部註冊。先前研究已知，無盲測。

* manifests/checkpoint_inventory.csv 列 actor、設定、SHA-256、家族、來源與修訂。logs/verify 核對本機檔案與腳本。ZSC-Eval f940869afc42b688332a385892d8dbb57a190f95，pool a39b45a326c6fb9c4aee79550903a7de702c6974。bias10_mid 與 final 相同只留後者。權重訓練 seed 與精確步數未知。歷史環境見 s3_environment.txt。原生 random1 固定開局、隨機策略推論、原可用動作遮罩、原獎勵及觀察、無更新。
* episodes.csv 逐局記錄搭檔、被測策略席位、回報和種子。E6 依 coverage、r_pilot、r_expansion 三份 JSON 分別對應 61500–03、61504、61505–24。E7 依 native_evaluation.json 使用 73200–24，排除煙測。seed_inventory 是繼承的歷史清冊。scripts/source.py 可在原工作區重新抽取，分別用 Phase 2 results/episode_metrics.csv、Phase 3 data/processed/R_episodes.csv 與同目錄 attempts.csv、formal_attempts.csv。事件由 Phase 3 extract_behavior.py 和 diagnostic.py 自取物後狀態取得。無新對局，沒有附上原模型。
* 本輪 CPU Python 3.11.16，套件版本見 configs/requirements.txt。pilot.py 固定 420，pairs 的 U/C 是比例，coverage 取較低側。split=all 是主估計，0/1 是奇偶。profiles 的 support、balance、crossover 須同時成立。反向隨機化只作量測對照。事後 detail.py 固定 421，在各階段獨立重抽 25 個種子 2,000 次，同階段共用抽樣，保留兩席，逐次重算權重與 2.5/97.5 百分位。未校正選樣及多重比較，僅描述固定個案。common.py 使用全部八組共同最小權重。報告為靜態快照。
* check.py 以兩種實作核對圖中點估計和共同權重，檢查來源鍵、樣本數與結果。--upstream 需原倉庫。README 提供獨立入口。不同字型可能改變 PNG 位元。
