# 文獻與介面
延伸 Phase 4 證據表，本輪核對四篇原文。

* [Partner Modelling §4.3.1、Appendix B.1.1 / B.4.1](https://arxiv.org/pdf/2505.17323) 以二維動作間隔控制兩子任務，分離訓測組合。實驗 1、2 的 Ego 有設定搭檔任務的動作，搭檔分別使用專門網路。此處沒有任務指派，僅有一個被測策略。裝湯後送餐不受限。
* [Partner Capability Estimation §3.2–3.3](https://arxiv.org/pdf/2607.27177) 能力向量決定動作能否導致進展，缺失時可自迴圈。這裡隨機替換個人動作，其他玩家和烹煮仍演進，不是全局自迴圈。可從機會到提案，再到實際成功分開量測。
* [Who Is Helping Whom? Definitions 1–5](https://arxiv.org/pdf/2502.06976) constructive interdependence 須通往目標且排除循環。本輪只承認同物交接後下一個有效工作站轉移，沒有追至整鍋最後交付，也未驗證全軌跡無迴圈，不等同原論文完整指標。
* [ZSC-Eval §4、Fig 1、6](https://arxiv.org/pdf/2310.05208) 生成帶偏好者，以 BR-Div 選相異最佳回應，加入早期 checkpoint，並按自博弈分數中位數分層比較 BR-Prox。此處改問固定測試權重的局部限制能否與分散限制公平比較。沒有相符最佳回應，不報 BR-Prox。

## 工程結論
experiments/harness.py 建立原環境與 EvalPolicy。experiments/s3/evaluate.py 的 network_action 使用 available_actions，deterministic=False。沿用 research/run.py 的 reset、register_control_agent、env.step 順序語義，分離抽樣流。新包裝只在已取得雙方提案至送入原 env.step 之間修改搭檔索引，無需修改環境轉移或權重。可追蹤的是執行受阻，偏好和機會分布可隨後續狀態改變。
