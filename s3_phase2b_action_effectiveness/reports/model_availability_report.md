# B3 公開性與來源稽核

|來源與用途|本次判定|驗證及限制|
|---|---|---|
|[FCP §4.1](https://arxiv.org/abs/2110.08176) 評估|Unverified|留出自我對弈群體跨 seed、架構、時間，另有 BC 與隨機初始化。未驗證可對應原文留出 seed 的 Coordination Ring 權重，不建立 P2。|
|[PASD 實驗與表格](https://arxiv.org/abs/2605.24352) 評估|Unavailable at audit|評估另訓互斥群體並比較多個階段。[論文提供的匿名倉庫](https://anonymous.4open.science/r/pasd-22495/) API 回應 410 repository_expired，無法核實原檔，不建立 P3。|
|[UPD §5.2、附錄 E](https://arxiv.org/abs/2508.06336) 評估|Unverified|沿用 Wang 等的 BRDiv 與任務受限規則生成方法。[作者倉庫](https://git.cai.simtech.uni-stuttgart.de/public-projects/UPD) 在此環境連線超時，未證實有不同權重或規則。共用方法不能證明參數相同。|
|[ROTATE](https://github.com/carolinewang01/rotate/tree/e3635a10b1257e2ba76bd65d6c612d7c81e853ca) 評估|設定重疊|Phase 2 manifests/rotate.yaml 的 Coordination Ring 三個母檔六個索引及 independent、onion、plate 三規則已列入 J 原設定。越界索引未視為新策略。未宣稱其他版本相同。|
|[ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval) [模型庫](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/a39b45a326c6fb9c4aee79550903a7de702c6974/random1/fcp/s1/sp)|輔助 SP 6 個|[論文](https://arxiv.org/abs/2310.05208) 的 FCP 兩階段設計。取第一階段訓練來源 sp2、sp3 各 init、mid、final，跳過先前 Ego sp1。檢查 Git blob、SHA-256 和載入參數，排除 HSP。|
|[JaxAHT 設定](https://github.com/LARG/jax-aht/blob/87a9e44b9b4c24167905b462f7bf0e3fc554346b/evaluation/configs/global_heldout_settings.yaml) [模型](https://huggingface.co/datasets/jaxaht/eval-teammates/tree/b7e2517bb7201ac948f27febbf25c7f1c07f401a/overcooked-v1/coord_ring/human_proxy/models)|輔助 BC 4 個|官方單一 proxy 是 J17 run 0。原生 loader 支援其餘 run 1–4。以 CPU 讀取原參數，逐片 SHA 和 tree 摘要比對。未排除示範與 H 重疊，與 J17 保守合為同一區塊。|

選擇順序依 Gate 1 的間隔和重試差距。BC 檢查未遮罩的模仿策略能否填補，SP 檢查相同 ZSC 遮罩下非 HSP 來源的差異。兩類均無額外角色限制。沒有可核實的實際訓練步，僅按檔名分列，沒有推論熟練度。無檔可驗的候選其步數、版本、遮罩與空間均未知。詳見 manifests/additional_partner_inventory.csv、duplicate_checkpoint_audit.csv、partner_selection_rationale.csv。BC 的檔案雜湊欄是各 BCn_files.csv 清單本身的 SHA，參數摘要另列。

未驗證僅說明本次取得狀況。沒有重訓，沒有重複執行 HSP、J17 或原有評估矩陣。BC 維持 J 的 650 維原生輸入與內部特徵處理，SP 使用 ZSC 原生 PPO 觀測。兩環境的動作都對映四方向、STAY、INTERACT。
