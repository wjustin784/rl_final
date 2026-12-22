# 前置稽核
前期 S3 的 ReliabilityPartner、Delay 與 B reanalysis 顯示固定等待及無效互動難分辨。Phase 2 的 192/207 次真人無效互動會被原遮罩排除，Mid/Final 無技能真值。Phase 3 既有 SP1、FCP2 對換搭檔敏感度不同，B 差亦縮小。Phase 4 自然配對 0/162 通過平衡專長篩選，四參照共同權重只剩 59。故採單一權重、可審計的隨機執行限制，逐物追蹤交棒。

[權重清冊](../manifests/checkpoint_inventory.csv) 沿用原角色欄。20 HSP 設定有 19 份唯一權重，bias10_mid 與 final 相同。FCP1 原參照與 HSP74 的 bias4_final 作本輪參照。SP1、FCP2 同 Phase 3 保留為 Ego，兩者先前表現已知。所有 actor 與設定逐一核 SHA256。舊版 ZSC-Eval f940869afc42b688332a385892d8dbb57a190f95，pool a39b45a326c6fb9c4aee79550903a7de702c6974。未混用 JaxAHT。訓練亂數、實際訓練步數未知。

## 選樣
[40 個設定與參照組合](../results/base.csv) 重讀 Phase 2 的 2,000 局 R.jsonl.gz，每列 50 局。機會為持正確物、正對可用鍋的步，嘗試是當下提議 INTERACT，完成由實際轉移判定。prep_fraction 是放料占放料及裝湯比例。依兩參照兩任務完成數最小值最大選 HSP134 bias10_final，同權重留 final。後補的比例與最低次數程式檢查只核對非極端性，未用 Ego 成績篩選。

|舊參照|放料機會／嘗試／完成|裝湯機會／嘗試／完成|交付|準備比例|平均分|
|---|---|---|---:|---:|---:|
|FCP1|754/652/652|1038/263/263|259|71.3%|163.6|
|bot_p0.5|472/442/442|2820/250/250|245|63.9%|131.6|

新 seed 見 [清冊](../manifests/seed_inventory.csv)。80007 用於一致性檢查。81000–04 校準，82000–09 驗證，83000–09 pilot。84000–24 僅預留，未使用。manifests/episodes.csv 是前期 E6/E7 索引。新逐局鍵見各 results 子目錄。
