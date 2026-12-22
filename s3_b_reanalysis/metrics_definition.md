# 操作定義與統計方法

## 步、互動與資料品質

每個觀察單位是單一座位的 400 個連續轉移。真人從各局第一個可驗證步起切不重疊完整窗，主分析合回同圖同人。原始動作對齊當步前態和下一列後態。重複步須符合 is_virtual 的插入煮湯指紋才移除，含玩家不變、面鍋、湯 tick −1 至 1、相符 INTERACT 席。無後態不計，未知動作、未解重複、斷窗與規則比對失敗會中止核查。機器採實際 executed_joint_action，B 刻意送入環境的動作算真實執行，與資料清理補入的 synthetic 列分開。

使用舊版 MDP 的 resolve_interacts 依席序處理同一步兩人，再比對兩人持物名稱、物件種類和座標及湯料數。真人湯序列化換為 onion、料數、非負 tick，按舊版自動起煮規則，另外讀 is_ready。比較互動效果時不把被動時鐘變化算作動作效果。此檢查不宣稱重現瀏覽器的完整物理或時鐘。對 B 的 812 次替換另用完整 get_state_transition。以下分類可追至 [事件表](results/interactions.csv) 的 layout、trial 或 run、actor、anchor、seat、seed、window、step。

| 分類 | 前態條件，並須確認該席沒有有效轉移 | 主分子 | R 的 INTERACT |
|---|---|---|---|
| onion_at_onion | 持洋蔥對洋蔥台 | 是 | 禁止 |
| other_full_dispenser | 其餘持物對供應台 | 是 | 禁止 |
| empty_floor / occupied_floor | 朝空走道／隊友所在走道按鍵 | 是，分列 | 禁止 |
| no_completed_soup | 向出餐口但沒有三料熟湯 | 是 | 非湯禁止，若持未熟湯則遮罩僅看名稱，本批無此持物 |
| pot_incompatible | 空手或持湯對鍋 | 是 | 禁止 |
| empty_counter / occupied_counter | 空手對空檯／持物對有物檯 | 是，時機敏感 | 禁止 |
| dish_incomplete_pot / full_pot | 持盤對空鍋或未滿鍋／持料對滿鍋 | 是，時機敏感 | 允許 |
| cooking_wait | 持盤對已集滿三料、尚在煮的鍋 | 否 | 允許 |
| contested | 雙方同時按同格，當事人沒有取得效果 | 否 | 依前態判定 |
| effective / unresolved | 持物有效改變／無法以規則歸因 | 否 | 依前態判定 |

先確認有效轉移，再排除同格競爭及候餐。其餘須有具體不相容條件，unresolved 全批為零。strict 再去掉檯面兩類和鍋時機兩類。all_no_effect_rate 為寬口徑敏感度。純等待、移動、碰撞、角色和任務選擇都不計為無效互動。即使客觀無法轉移，也無法從紀錄判定玩家的意圖。

## 欄位與分母

* I = interactions，該席所有真實 INTERACT，含有效、候餐、競爭等。V = invalid。T = steps，含 STAY。active 為非 STAY。所有 CSV 比率採 0–1，零分母留空，正分母且零事件才記 0。沒有 Early 觀測的整列計數亦留空。
* rate = V/I。invalid_per400 = 400V/T，interactions_per400 = 400I/T。time_ratio = V/T，代表佔用的離散步份額，無法換算實際操作秒數或反事實延遲。consecutive 對每段連續 k 次無效操作累計 k−1 次，不跨窗。類型分布同時列出各類數量、占全部 I 和占 V 的比率。human_invalid_interaction_types 為稀疏事件表，無事件者保留在 human_player_metrics。
* human_r_b_comparison 的 rate 是合併事件率，mean 是非缺失單位等權平均，min、p10、q25、median、q75、p90、max 為單位分布。N 表示玩家、不同權重或不同 B 設定數。distribution_units 分別為玩家、官方欄位或 B 局。R Unique 去重至 SHA-256 × seed × anchor × seat，R All 保留所有 320 局的部署結果。跨類型比較另參考等長的 calibration_400，每窗分布只作描述。
* 人類可送出 INTERACT。R 依部署環境重建規則，對觀測到的情境簽名以實際遮罩方法交叉檢查。action_mask_coverage 用前態情境、地形、持物分層。R_unavailable 是禁止步，R_available_not_selected 是允許步減實按數。actual 含所有情境，allowed 套用 R 規則，common 要求人與 R 都有步數，min100 再要求雙方各至少 100 非 STAY 步。標準化用真人各層 active 份額加權 V/active。active 是暴露代理，並非真正決策機會的唯一尺度，表內也有 V/steps 和 V/I。沒有匹配完整局面或策略歷史。

## 個人表現代理與推論

1. 每人每圖計 400 步內放鍋、盛湯、出餐合計的等效次數。各圖同座位內取平均名次除以人數，再跨其他地圖等權平均，至少兩圖。目標圖完全排除。random0 座位 1 在本批這三類皆為零，排除其作為代理來源，仍當補充結果圖。主圖使用 cramped_room、asymmetric_advantages、random3 的可用部分。
2. role_skill 改用實際任務量除以預期量。各圖各座位先算各階段完成數／持相應物品步數，再乘個人持洋蔥、盤、湯步數後相加。以同樣方式排名。這只是粗略校正，持物時間同受擁堵、角色和熟練度影響。固定搭檔以及缺圖會污染兩種代理。沒有外部能力標籤。
3. 主分組用該圖所有有代理者中位數，等於門檻歸 Low，高於歸 High。主圖門檻 0.56847。分組後才排除零互動者的 rate。另比較最低與最高三分之一（含邊界），rho 仍用全體可用人員。Low_cut、High_cut 為有效樣本內分組兩側觀測極值。效果量為個人等權平均差 Low − High 及使用平均秩的 Spearman ρ。opening_400 只取首窗，both_interact 只留兩席都有互動的配對，three_maps 要求兩人均有三張來源圖。子樣本重新分組。within_dyad 直接在每對內以代理排序，leave_pair_out 則固定原全體門檻。
4. 新分析統一使用 seed 21645，5,000 次 percentile bootstrap，取 2.5% 和 97.5%。人類整對重抽，固定已估計的代理及分組，區間不含代理建構誤差。R 用 HSP family 成對抽，B 回放與整局按來源 seed 整群抽，保留同 seed 的所有搭檔、座位和分支，按配對觀測數計均值。小群數、事後敏感度分析、多重比較未校正，區間僅供探索。抽樣未把視窗或步當成獨立玩家。

## B 的時間與效率

* eligible 要求持洋蔥、面向洋蔥台、原定方向動作、該次持物尚未觸發。重用 Delay.step 和原亂數流（seed XOR 0x8F3A7）逐步核對。observed_trigger = initial_tap / eligible。機制為首次按、重按、七步 STAY，局末可能截斷。真人相同序列只在同窗有完整後續時檢查。
* mean_cycle 是從洋蔥台取料到本人持同一份料放鍋的步差，逐局平均後配對，未完成不進該均值，另報完成量。短回放從第一個有足夠後續的啟動前態起，task_time 是任一人首次對指定鍋放料所需步數，未完成記 60，completed 另列。獎勵是 team sparse reward。短回放兩支比較皆共享起始前態，長局配對共享 seed、座位和 Ego。兩者估計的時間範圍不同。
* 回放 CSV 用 ego_seat，整局用 partner seat。短回放的 events 順序為 Ego、partner，actions 與 players 依實際座位。state 包含 players、objects（含鍋）、order_list、timestep。沒有直接的 Ego 觀測張量、隱狀態或逐人 shaped reward 對照。相同狀態史與自身動作史只對依賴這些輸入的決策者意味相同資訊。
