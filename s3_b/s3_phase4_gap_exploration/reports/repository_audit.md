# 範圍與沿革
[Team15 Proposal §3–4](https://docs.google.com/document/d/1CSJmnTVYrqnDOWTIo1__3QaR0pN1MgV04QhBCJYECpw/edit) 把 S3 定為能力或錯誤率，例含半末期回報，並問 H1 排名、H2 行為距離、H3 真人對齊。[原簡報](https://docs.google.com/presentation/d/1dbDBUO4sGDOfhvPtRMbm80LnbMKNjRzY0PslJpVtvew/edit) 列 V2 與文獻。[11/21 討論](https://app.notion.com/p/41e925951fe180a9800cdb3f84701b65) 涉及多基準，[S3 筆記](https://app.notion.com/p/435925951fe181e680cec3f14f7b7cd9) 收斂到可比任務的速度與有效性。本輪問池的標籤是否足以支持換搭檔敏感度解讀，未直接檢驗訓練距離。

README、docs/plan、experiments/pools.py 與 REPORT 系列沿用 R，S0 換 seed、S1 換演算法、S2 慣例與角色、S3 能力、S4 局內變化、S5 人或代理。後期 S2/S4 合作研究角色變動。既有 pilot 記錄 SP、E3T、FCP、MEP、HSP、COLE，歷史模型未必都在本機。只採用清冊中的 SP1、FCP2 與 FCP1、bot_p0.5 參照。J 有索引重複與環境差異，無合併。倉庫未發現獨立 survey PDF 集或 Notion 匯出，按提案與簡報補查。

|前期檔案群|限制與決定|
|---|---|
|experiments/s3 的設計、日誌、FINAL_REPORT、B_VALIDATION_REPORT|A1 局部速度、A2 整體速度、B 仍未定論。接手本身未識別補償。|
|s3_b_reanalysis 的 inventory、metrics、research_report、next_steps|注入類僅占真人無效互動 13%，固定連按與延遲難分離，不重跑。|
|Phase 2 九份報告|18 對真人無技能標籤，遮罩可排除 192/207。送湯耗時涵蓋 21/30。19 份 R 權重有差異，9 家族可比 Mid/Final 但無訓練歷程。|
|Phase 3 七份報告|E6 選兩對共用一策略。E7 的 B 差由 14.46 降到 2.43、0.61 pp。E8 20 步 log loss 改善 −0.000647，區間跨零。改看取物後直接進展且保留轉放。|

本地文件索引見 manifests/local_notes.sha256，摘要摘錄見 logs/review.txt。原始資料沿用已抽取事件，未全面重播。
