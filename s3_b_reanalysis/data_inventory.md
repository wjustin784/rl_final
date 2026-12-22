# 資料與舊指標審查

以下路徑從 repository 根目錄起算。以 `S = experiments/s3`、`D = experiments/s3/results`、`Z = experiments/external/ZSC-Eval/zsceval` 縮寫。初始檢查沒有找到 AGENTS.md。S3 是本機未追蹤的工作，external 受 .gitignore 排除，單靠 git checkout 無法還原。本次只寫入獨立分析目錄與封裝檔。逐檔 SHA-256 見 [input_sha256.csv](results/input_sha256.csv)。

## 真人來源

* 主檔為 `experiments/external/human_data/2019_hh_trials_all.pickle`，SHA-256 為 `ea5a05654173406c63436d8ffc0df4e2421c2bd5b82d2429d0173920710e7e01`。與 `experiments/data/hh2019.csv.gz` 以 trial_id × cur_gameloop 核對 103,141 鍵，地圖、狀態、動作、分數、獎勵、時間、兩席 ID 與真人標記的 12 欄相符。僅計一次。全為真人，86 局、40 人、20 個固定配對。
* 21 欄包含索引 Unnamed: 0、cur_gameloop、joint_action、layout、layout_name、reward、score、state、time_elapsed、time_left、trial_id、兩席的 player_i_is_human 與 player_i_id、cur_gameloop_total、score_total、button_press、button_press_total、timesteps_since_interact、button_presses_per_timstep。button_press 是聯合步旗標，兩人同時按也只記 1。沒有個人經驗、能力標籤、逐鍵時間戳或按鍵動機。以 joint_action 還原座位，不能由旗標推算個人按鍵量。
* 五圖局數依序為 cramped_room 19、asymmetric_advantages 19、coordination_ring 18、random3 18、random0 12。103,055 個相鄰聯合轉移，零缺欄、零重複步、零斷點，末行缺後態共 14 個 INTERACT。另去除不足 400 步的尾段共 5,455 個轉移，剩 244 個雙人視窗、488 個玩家視窗。16,470 個含至少一次互動的聯合步，其前後持物名稱、地面物件位置與種類、湯料數都通過舊版遊戲互動規則比對。[逐局檢查](results/human_data_checks.csv)
* `S/human.py` 的 read_trials、action_pair、is_virtual、audit_mirror，`S/research/observations.py` 的 human_frames、frame，`experiments/human_roles.py` 的 human_events，以及 `S/metrics.py` 的 transition、target、held、terrain、object_map 均直接重用。舊的人類事件索引位於後態，human_frames 已移回動作列。採 cur_gameloop 排序。

## R 與 B 檔案

* `experiments/external/policy_pool/random1/hsp/s1/hsp/benchmarks-s20.yml` 與同層 20 個 w0 actor 檔，另有 `random1/policy_config/mlp_policy_config.pkl`。使用 `S/research/run.py::reference` 對照官方 LAYOUTS_EXPS、生成器及 `D/research/coverage/provenance.json`。比對該 manifest 的所有 artifact digest。共 10 個 HSP S1 MAPPO family。bias10_mid 和 bias10_final 均為 family 134，兩個檔案位元相同，實有 19 份不同權重。[逐檔與分數](results/r_checkpoint_metadata.csv)
* `Z/scripts/extract_models/extract_bias_agents_models.py` 使用 run.config.seed 作為 family 編號。mid 取插值回報最接近最後五筆均值一半的時點，final 以最大步數為目標，再對齊已存版本。這是匯出程式的慣例，該版入口的 exp_names 未列 random1。沒有此批 run 的歷史、逐檔 step、可交叉驗證的訓練 seed 或 Early／Moderate／Expert 標籤。報告只比較 YAML 的 Mid、Final，seed_by_export_convention 保留慣例值，未驗證欄留空。
* `Z/scripts/overcooked/eval/results/random1/bias/eval-br_{序號}.json` 取明確 biasN_mid 與 br_agent 的雙座位 sparse return。Final 取 `eval-hsp{family}.json` 中同編號 w0 與 w1 的雙座位回報。後者是搭檔組合參考分，無獨立 BR 保證。舊 extract_results.py 的 final 查找會使用 bias 排序編號，本分析逐一比對 actor 對應的 HSP family 鍵。兩種參考分不能當成同一訓練曲線。mean_team_return 另由本地 16 局算出。
* 主地圖幾何已逐局核對 coordination_ring = random1，20 步煮熟、三料。舊版環境入口 `experiments/harness.py`，規則 `Z/envs/overcooked/overcooked_ai_py/mdp/overcooked_mdp.py`，遮罩 `Z/envs/overcooked/Overcooked_Env.py::_get_available_actions`，網路呼叫 `S/evaluate.py::network_action` 傳入 available_actions 並隨機取樣。存檔沒有逐步 logits 或 mask 向量，以環境及程式重建可用性。
* 下表每個 run 都有 config.json、provenance.json、episodes.csv 和 episodes.trace 所指的 `chunks/*/trace.jsonl.gz`。episodes 的 seat 是 Ego 席，輸出 window_metrics 的 seat 是被測 partner 席。逐步欄含 seed、step、ego_seat、state、next_state、events、intended_joint_action、executed_joint_action、ego_cue、partner_manipulation、sparse_reward。使用 `S/research/effects.py::traces` 核對步號、連接、獎勵、動作與舊計數。

| 來源 | 本次使用的局數 | 內容 |
|---|---:|---|
| D/research/coverage | 352 | R 320，motor_control 與 B.08 各 16 |
| D/research/coverage_refined | 48 | ring_base、ring_b、path_b 各 16，後兩者 .04 |
| D/research/confirm | 600 | base 與 b_recovery .04 各 300，三種 Ego、兩座位、63400–63449 |
| D/research/explore_ring | 96 | base、B.08、B.35 各 32，62900–62907 |
| D/b_validation/unmask | 160 | 既有取消遮罩診斷，61500–61501 |
| D/b_validation/random3 | 160 | 第二圖 R，61500–61501 |

前兩個 run 都用 script（bot_p0.5）、fcp1（FCP S2 seed 1）、兩座位、61500–61503。主 B 對 R 用 refined 的 32 局。path_b 的不繞圈基準是 coverage 的 motor_control。完整效率比較用 confirm，其 Ego 是 contingent、yoked、service_only。設定原稿見 `S/research/configs/{coverage,coverage_refined,confirm_design,explore_ring}.json` 與 `S/reliability/{masked_random3,unmasked_random1}.json`。依 `S/research/agents.py::Delay.step` 和實際 seed 重建機率機制。排除 smoke、非 B 處理和早期不同機制的 uniform／interaction_slip pilot。

## 已有回放及報告

* `D/b_validation/compensation/{branches.csv,traces.jsonl.gz,manifest.json,effects.csv}`。221 個起點、48 個實際有起點的來源 seed、兩個 help 設定、三個分支，共 1,326 段 × 60 步。鍵為 seed、Ego seat、ego、help、scenario、t。含 onset、dest、雙狀態、actions、partner_intended、events 與 reward。依 `S/reliability/compensation.py` 核對。
* `D/b_validation/policy_check/{replayed_episodes.csv,manifest.json}` 保存 300 局替換數和核對結論。原檔未存每次替換後態。依 `S/reliability/policy_check.py` 在 confirm 原前態上以舊 MDP 重做 812 個單步替換，產生事件級紀錄。
* 原報告 `S/{REPORT,FINAL_REPORT,B_VALIDATION_REPORT}.md`，設計與重現 `S/{B_VALIDATION_DESIGN,REPRODUCE_RESEARCH,REPRODUCE_B_VALIDATION}.md`。舊表包括 `D/human_2019_audited/{trial_audit,player_map_metrics}.csv`、`D/research/coverage_summary/{comparable_windows,coverage_by_policy,coverage_quantiles}.csv`、`D/b_validation/audit_full/{player_windows,context_exposure}.csv`、`D/b_validation/summary_final/{comparison,taxonomy_counts}.csv`。原計算見 `S/research/summarize.py`、`S/reliability/{audit,summary}.py`。

## 0.33% 和 0.30% 的來源

舊 suspected 只接受 INTERACT。排除 effective、contested、cooking_wait 和非互動。動作分子不含 STAY、方向鍵或碰撞。分母包含所有玩家步。程式檢查重複步插入的 synthetic INTERACT，此版實際移除零筆。中位數先合併同一人或設定的計數，再計率並取中位數，沒有單一合併分母可直接得到該中位數。

| 舊口徑 | 中央兩筆 | 中位數 | 合併計數 |
|---|---|---:|---:|
| REPORT 真人主圖完整相鄰轉移，36 人 | 各 4/1,203 | 0.3325% | 221/43,142 |
| FINAL_REPORT 真人主圖，102 個完整 400 步窗合回 36 人 | 各 4/1,200 | 0.3333% | 207/40,800 |
| FINAL_REPORT R random1，320 局合回 20 設定 | bias2_mid 17/6,400 與 bias3_final 21/6,400 | 0.296875% | 614/128,000 |

[完整局舊表](results/prior_full_trial.csv) · [400 步逐人及逐設定核對](results/prior_metric_audit.csv)。舊全無效果 INTERACT 另有真人 212/2,477、R 1,354/15,292。新版規則和舊 suspected 在此批資料恰有相同分子，分母、事件解釋與驗證方式見 [指標](metrics_definition.md)。

本次不需補跑即可回答行為與延遲問題。獨立熟練度、可驗 Early、原始訓練紀錄、真人與不同 Ego 的對照資料仍缺，見 [最小後續工作](next_steps.md)。
