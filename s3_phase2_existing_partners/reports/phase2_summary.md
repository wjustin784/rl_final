# S3 Phase 2　現有搭檔能涵蓋真人執行差異嗎？

**部分涵蓋。建議保留現有搭檔池，只提出小型 Ego 診斷。** 在 Coordination Ring 上，R 涵蓋所有可估真人的洋蔥任務耗時中位數，卻未涵蓋部分送湯耗時和互動節奏。加入 JaxAHT 擴大觀察範圍，但尚無證據顯示這會改善評估。

| 資料 | 實際觀察 | 主分析 |
|---|---|---|
| [H 真人](human_characterization.md) | 18 對，36 人，40,800 分析玩家步 | 34 人可估 V/I，熟練度 Unknown |
| [R ZSC-Eval](r_characterization.md) | 20 設定 × 2 參照 × 50 局 | 19 份權重，10 家族 |
| [J JaxAHT](jaxaht_characterization.md) | 18 設定 × 2 參照 × 64 局 | 13 RL、3 腳本、1 真人代理 |

* **A 和 B 都有差異。** R 的送湯耗時範圍包含 21/30 真人，每方至少完成 5 次時為 11/25。無效互動比例 V/I 包含 26/34，相鄰無效互動的間隔只有 1/26 落入範圍。STAY 與方向無位移獨立計算。見[覆蓋分析](coverage_analysis.md)。
* **遮罩會改變比較。** 真人合併 V/I 為 8.36%，R 為 5.31%。真人有 192/207 次 V 會被 R 的規則禁止。限於允許按鍵後，真人為 0.66%，R 仍為 5.31%。這些是前態分類，未更改策略。個人中位數與合併率有不同權重。
* **J 帶來新的行為，增量有限。** 三個任務合計只有兩位真人在至少一項找到更接近的 A/B 策略點。J02 的 IPPO 索引越界，實載結果與 J01 完全相同。兩者均已保存。環境的開局、遮罩與塑形不同，逐組報告。見[轉移測試](compatibility_test_results.md)。
* **時序與技能仍不明。** R 有 9 個家族可做不同權重的 Mid／Final 比較，沒有可驗證的早期步數或選模回報。不能據此指定能力等級。見[配對分析](checkpoint_validation.md)。

## 決策

1. 現有策略執行差異為 **Supported**。
2. 可驗證早期與最終 checkpoint 差異為 **Inconclusive**。
3. R 已完整涵蓋觀測真人變異為 **Contradicted**。
4. J 帶來有意義的額外覆蓋為 **Inconclusive**。
5. 遮罩、角色或慣例能否解釋整體差異為 **Inconclusive**。
6. B 能補充等耗時行為描述為 **Supported**。對下游效用的增量尚未測試。
7. 提出針對性 Ego 診斷為 **Supported**。未啟動診斷、七 Ego、人工搭檔或訓練。

[判定依據、診斷與停止條件](research_gap_evidence_matrix.md) · [資料與方法](reproducibility_audit.md) · [重現入口](../README.md)


