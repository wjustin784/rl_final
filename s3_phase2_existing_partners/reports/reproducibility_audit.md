# 來源、重現與統計稽核

範圍限 Coordination Ring。舊資料只讀，新輸出在本目錄。[逐項清冊](../manifests/partner_inventory.csv) 包括 36 位匿名玩家、20 個 R 設定、2 個 R 參照與 18 個 J 設定。J 的兩個參照同時是被測策略。primary 指納入去重主分析。缺證據分成 Unknown（無紀錄）、Unverified（有線索但未證實）與 N/A（不適用）。數值空格代表未估或欄位不適用。

## 資料與程式來源

* H 使用 [Carroll 2019 原始 pickle](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/src/human_aware_rl/static/human_data/cleaned/2019_hh_trials_all.pickle) 的本機副本 `experiments/external/human_data/2019_hh_trials_all.pickle`。以內容摘要固定，下載時的 commit 為 Unknown。前期[清查](../../s3_b_reanalysis/data_inventory.md)已比對 CSV 鏡像，僅計一次。保留座位與配對，以 H00a 至 H17b 標示，無姓名與原玩家 ID。原始 trial 編號只作資料定位。末列缺後態的動作無法判讀。
* R 使用 [ZSC-Eval 原始碼](https://github.com/sjtu-marl/ZSC-Eval/tree/f940869afc42b688332a385892d8dbb57a190f95) 與 [policy pool 快照](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/a39b45a326c6fb9c4aee79550903a7de702c6974/random1/hsp/s1/hsp)。[官方 YAML](../manifests/benchmarks-s20.yml) 為 random1 HSP S1 w0。原始軌跡在 `experiments/s3/results/research/coverage` 的 R 列，另見 [pilot](../manifests/r_pilot_checks.json) 與 [擴充驗證](../manifests/r_expansion_checks.json)。[checkpoint 資料](../manifests/r_checkpoint_metadata.csv) 的舊參考分與 mean_team_return 僅供稽核。原取樣程式是 `experiments/s3/evaluate.py::network_action`，遮罩見 `zsceval/envs/overcooked/Overcooked_Env.py::_get_available_actions`。
* 前期人工 B 在 `experiments/s3/results/research/{coverage_refined,confirm}`，等時 STAY 分支在 `experiments/s3/results/b_validation/compensation`。既有 [442 組配對回放](../../s3_b_reanalysis/results/b_matched_wait_reassessment.csv) 的 60 步指定鍋時間同為 17.39，團隊回報同為 24.62，見[前期報告](../../s3_b_reanalysis/research_report.md)。這批回放使用固定後續腳本，結果只適用於該對照。人工 B、舊 unmask 與 STAY 均未併入或重跑。
* J 使用 [JaxAHT held-out 設定](https://github.com/LARG/jax-aht/blob/87a9e44b9b4c24167905b462f7bf0e3fc554346b/evaluation/configs/global_heldout_settings.yaml) 與 [Coordination Ring 任務](https://github.com/LARG/jax-aht/blob/87a9e44b9b4c24167905b462f7bf0e3fc554346b/evaluation/configs/task/overcooked-v1/coord_ring.yaml)。[Hugging Face 模型快照](https://huggingface.co/datasets/jaxaht/eval-teammates/tree/b7e2517bb7201ac948f27febbf25c7f1c07f401a/overcooked-v1/coord_ring) 按指定子目錄下載，以 LFS SHA-256 或 Git blob ID 和檔案大小核對。[逐檔雜湊](../manifests/jax_files.csv) 含所有片段、BC 多 run 及訓練設定。Orbax 的 sha256 為目錄內依相對資料集路徑排序的「檔案摘要、兩個空格、路徑、換行」串接後雜湊。params_sha256 另含實載樹各葉路徑、形狀、dtype 和位元組。腳本列提供來源檔摘要。
* [ROTATE 快照](https://github.com/carolinewang01/rotate/blob/e3635a10b1257e2ba76bd65d6c612d7c81e853ca/evaluation/configs/global_heldout_settings.yaml) 與 J 共用 3 個 IPPO、3 個 BRDiv 設定的路徑及索引，另有 3 個同名同參數腳本。[本機設定](../manifests/rotate.yaml) 可供比對，二進位等同性 Unverified，沒有追加任何 ROTATE 樣本。
* IPPO、BRDiv、LBRDiv、CoMeDi 的設定種子分別為 12345、20374、39852、39852。這些是訓練設定的根種子，各切片實際亂數鍵與保存步數為 Unknown。兩次 BRDiv 的路徑與時程不同，同一母檔切片保留在同一統計區塊。R 的 family 只記錄匯出種子線索。無法從名稱判定能力。

## 指標與事件

重用 `experiments/s3/research/observations.py::human_frames`、`experiments/s3/research/routes.py::route` 和 `s3_b_reanalysis/scripts/extract.py::context`。本輪的[轉移與事件擷取](../scripts/extract.py)使用互動前態與同一席後態。以持物種類變化確認有效互動，雙方同時對同一格按而未改變者列競爭，持盤對三料烹煮中鍋列候餐。其餘在不相容情境、持盤對未滿鍋或持料對滿鍋的無效按鍵計 V，已檢查無未解釋的相容互動。這是操作定義，未判斷意圖。嚴格版再排除空或佔用櫃台、持盤對未滿鍋、滿鍋。寬版加入競爭與候餐。STAY、方向動作均不算 V。

A 從直接取洋蔥、取盤、裝湯完成那一步算到同一人入鍋、裝湯、交付，取兩時間戳差，含最後一次互動。離手放櫃台即結束，可能是交棒。主完成率 = 完成 /（完成 + 轉放），放棄代理率為其補數。初始持物左設限，局末未完成右設限。另報完成 / 全嘗試及含櫃台再取的敏感度。只在完成事件計實際位移格數、至實際終點相鄰格的靜態 BFS 最短距離及其與實走的比值。零位移時比值缺值。另算包含朝向與末次互動的步數下界和超出步數。下界忽略搭檔與鍋況，不能把超出部分全算為浪費。

B 的分母 I 是實際 INTERACT 次數，另報 100V / 玩家步、連續 V 長度及相鄰 V 時戳差。方向無位移含靠牆轉身，前方可走卻無位移另計玩家阻擋。主分析不跨局，把真人同局完整前段連起來。另以固定 400 步切開比較間隔。遮罩依面向格、持物及櫃台物件重建，先看所有按鍵，再看允許的按鍵，另以非 STAY 暴露作分母。這是按前態重分層，無法推知若實施遮罩會改按什麼。

## 統計單位

先按玩家或設定計比例和任務中位數，再在各組取中位數及第 25、75 百分位。合併事件比例另標明，長串會有較大權重。H 按 18 固定雙人組、R 按 10 HSP 家族、J learned 按 5 母檔做整塊重抽。每策略區間以 R 的 25 seed 或 J 的 64 episode key 為區塊，共用參照與座位留在同一區塊。人類每人一局，未估個人區間。配對差先在匹配單元內作差，再給家族等權重。全程未把單步當獨立樣本。

百分位 bootstrap 3,000 次，種子 21645。組中位數、合併率與家族平均差至少 4 區塊，相關及單策略比值至少 5 區塊。有效重抽不足 80% 留空。小樣本、重複決策、共同參照、固定策略集合及缺失任務都限制外推，尤其 J 的 5 個區塊。區間是描述性不確定性，未做多重檢定推論。任務完成者的速度存在選擇偏差。詳見[彙總](../scripts/analyze.py)及[敏感度](../scripts/supplement.py)。
