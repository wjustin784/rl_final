# Stage 0　既有證據與資源

## 資料完整性

Phase 2 的 files.sha256、local_inputs.sha256 均通過。稽核涵蓋九份報告、結果、設定、程式、共同軌跡和原始 R 檔案。前期 H 只有真人對真人，J 的重設、觀測、遮罩和塑形與 R 不同。兩者只作背景，本階段完全使用 ZSC-Eval 舊版 random1（Coordination Ring）。[實驗清冊](../manifests/experiment_inventory.csv)保留上游位置與摘要。

* [官方環境原始碼](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95) 的遮罩方法為 zsceval/envs/overcooked/Overcooked_Env.py 的 _get_available_actions。沿用 experiments/s3/evaluate.py 的 network_action，傳入 available_actions，deterministic=False。原遮罩仍允許持洋蔥按滿鍋及持盤按未滿鍋。
* [原模型快照](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/a39b45a326c6fb9c4aee79550903a7de702c6974/random1) 的 benchmarks-s20.yml 有 20 個 bias 設定及一個 agent_name 欄。重新核對完整路徑、SHA-256 及設定。HSP134 的 bias10_mid 和 bias10_final 位元相同，沿用 Final，留下 19 個策略、10 個 HSP 家族。所有標籤僅供識別，沒有可查證的時間步與熟練度。
* 參照為 experiments/harness.py 註冊的 bot_p0.5（Noisy_Agent 的洋蔥與出餐選擇機率各半，noise_ratio=0，沿用 SafeAgent）和 FCP S2 的 fcp-S2-s36/1.pt。每個策略對兩參照各 25 seed × 2 席位。2,000 局原始資料均可定位，去重後 1,900 局、760,000 個目標步進入 E6。
* 專案 experiments/pools.py 和 experiments/results/pilot_v1.csv 保留 SP、E3T、FCP、MEP、HSP、COLE 紀錄。當前 random1 本機最初只有 20 個 HSP actor 和 FCP1，無獨立 TrajeDi 權重。按專案路徑從同一固定快照恢復 SP1 與 FCP2 到本輪 external，核對 Git blob ID、大小及 SHA-256，兩者均通過 EvalPolicy 載入。未改動舊 pool。舊 pilot 對 R 各 400 局平均 57.4、154.0，能完成基本合作，不代表能力等級。舊 pilot 本身未存權重摘要，歷史執行檔的逐位等同性 Unverified。選取這兩個既有型號時未使用 E7 結果。[權重清冊](../manifests/checkpoint_inventory.csv)
* [種子清冊](../manifests/seed_inventory.csv)區分已存局種子、按 experiments/run.py 從工作鍵推回的 RNG 種子、統計種子和衍生表識別值。可識別 206 個不同 S3 局種子與 9,360 個先前專案工作種子。真人 trial ID 不當亂數種子。J 以 34957 為根，64 鍵另存於 Phase 2 NPZ。E6 重用 61500–61524。新煙霧測試 73100–73104、正式 73200–73224 與已知值不相交。無歷史紀錄的內部 RNG 或權重訓練 seed 保持 Unknown。

## 指標沿用範圍

A 計直接取洋蔥至放鍋、取盤至裝湯、裝湯至交付的時間戳差。路徑效率為到實際終點相鄰格的靜態最短距離除以實走距離。零位移無值。完成率分母為完成加轉放，右設限另列。櫃台放物可能是交接，沒有標記意圖。

B 沿用 s3_b_reanalysis/scripts/extract.py 的 context 和 Phase 2 的前後持物判別。V 排除有效互動、同格競爭與烹煮等待。I 為所有互動。STAY 不進 V 或 I。任務內按取物後至結束動作統計。整局和任務內比例都保留分母，零分母留空。

早期人工 B 與等時 STAY 的 442 組、60 步配對回放在指定鍋時間與團隊回報上相同。固定後續腳本和特定起始事件限制外推。僅檢查舊資料，未重跑、注入動作、取消遮罩或建立人工搭檔。
