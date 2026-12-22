# 先期稽核與重疊範圍

Phase 2、3 的 files.sha256 全通過，輸入檔和版本見 manifests/inputs.csv。sanity.csv 九項一致。Carroll 2019 Coordination Ring 共 18 對 36 人，取各人完整 400 步倍數前綴共 40,800 步，2,477 次互動、207 次無效，其中 192 次按 ZSC 規則禁止。34 人有互動，30 人有無效事件，26 人可估間隔。保留原有等待、爭用的排除規則與有效物件交易定義，STAY 不計入 V。

沿用 Phase 2 人、R、J 特徵、情境、連續段與 400 步分析及共同軌跡。R 原 20 組去除與 final 相同的 HSP134 bias10_mid，19 策略、10 家族。FCP1 和 bot_p0.5，61500–61524，雙座。J 原 18 組排除越界後與 J01 同參數的 J02，17 策略含 13 learned、3 scripted、1 BC。J00 和 J06 作參照，34957 衍生 64 keys，固定 agent_1。舊 2,000 和 2,304 局無重跑。兩環境起始狀態、遮罩、座位和觀測不同。補算 B 聯合最近鄰、精細物件狀態和事件後同一人的動作。

Phase 3 的 E6 已篩 171 配對 × 3 任務，E7 對 bias2_final 和 bias1_final 完成 40 試跑和 200 正式局，E8 已有按 seed 留出的預測。其事件標籤、視窗、Ego 的進展定義可核對，但沒有逐一估計本次本人後續反應。未重跑或合併這些局。原報告分別見 s3_phase3_ego_diagnostic/reports/ 下 e6_matched_partner_validation、e7_ego_coordination_diagnostic 和 e8_incremental_utility。
