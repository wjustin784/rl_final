# 能力在哪一層得到驗證？
逐篇來源與章節見[證據表](../results/literature_evidence_matrix.csv)。以下區分實驗已知的能力、訓練材料與評估時推論的能力。

* [FCP §2、Table 1、Fig 7](https://arxiv.org/pdf/2110.08176) 用歷史自博弈策略訓練，含接近最終回報一半的快照。消融和真人結果支持研究訓練分布。[ZSC-Eval §4、Fig 1、6](https://arxiv.org/pdf/2310.05208) 已比較不同技能層的 BR-Prox，也用偏好及最佳回應建池。因此換技能層測分數已有先例。兩者都不能替本機 Mid 補上技能標籤。
* [Partner Modelling p5、Fig 2–3](https://arxiv.org/pdf/2505.17323) 已讓兩項任務有不同冷卻，訓測組合分離，分析 RNN 表徵。G1 若照搬冷卻，原創性有限，還會引入時間成本。[CE-CM §3.2–3.3、Fig 1](https://arxiv.org/pdf/2607.27177) 以缺少能力對應的自迴圈描述轉移，透過軌跡估計再規劃。我們只能觀察政策選擇，轉放櫃台不代表做不到。
* [Who Is Helping Whom? 摘要、Fig 1](https://arxiv.org/pdf/2502.06976) 用 STRIPS 動作依賴分析代理及真人合作。G2 應辨識誰提供了之後被利用的前置條件。單方放鍋總數無法辨認這件事。[Carroll §4](https://arxiv.org/pdf/1910.05789) 用真人資料建立代理，與有獨立能力標籤的驗證不同。
* [ICRL4AHT Fig 1–2、Table 1](https://arxiv.org/pdf/2605.24423) 涵蓋 V2 的 RL 與啟發式搭檔及多局適應。[JaxAHT §4–5、Tables 2–4](https://arxiv.org/pdf/2609.13716) 提供演算法、環境與運行成本比較。這些材料支持區分環境及適應時間尺度，沒有提供舊版和 V2 的量尺換算。
* 提案延伸閱讀中，MEP、TrajeDi、HSP、COLE、E3T、UPD、GAMMA 與 PopGen 涉及多樣性、相容性或訓練搭檔來源，CooT、TAGET 改變利用歷史的方式，Other-Play 涉及慣例，V2 與 AHT survey 提供問題範圍。只按證據表所列摘要或節錄定位，不由摘要缺漏宣稱研究空白。

**可檢驗缺口**　在既有偏好策略中，從兩個參照得到的局部行為差，是否在更換比較對象後仍有足夠可比情境、方向和幅度？這個問題比宣稱首次研究技能異質性更具體。文獻範圍不足以判定全球首創。
