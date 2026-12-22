# S3 Overcooked 評估

> [S3 實驗索引](../../README.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


S3 的 CLI 從 `s3_b/`執行。真人分析涵蓋 A1、A2、B。模擬實驗只操弄 B，沿用舊版 Overcooked 與 S2 policy。完整結果和解讀見 [S3 報告](REPORT.md)，獨立種子驗證的設定見 [驗證設計](FOLLOWUP_DESIGN.md)。

## S2 程式盤點

| 功能 | S2 的位置 | S3 的使用方式 |
| --- | --- | --- |
| 環境 | [harness.py](../harness.py) 的 `make_args`、`make_env` | 沿用 ZSC-Eval old Overcooked、400 步、環境種子、觀測與動作格式 |
| Ego 載入 | [harness.py](../harness.py) 的 `load_policy`、[pools.py](../pools.py) 的 checkpoint 路徑 | 沿用 CPU 上的 `EvalPolicy`，每局重設 recurrent state，三項主要設定用既有腳本或 FCP seed 1 |
| Partner | [harness.py](../harness.py) 的 `SCRIPTED`、`noisy(0.5)`、`SafeAgent` | 保留基準 bot 的任務選擇條件，在其輸出後以獨立 RNG 擾動動作，記錄腳本 fallback |
| 評估與紀錄 | [harness.py](../harness.py) 的 `run_pair`、[run.py](../run.py) | 沿用環境與每局 sparse reward。S3 自己實作 rollout，在呼叫 `env.step` 前取得 intended action，再記錄實際 joint action、狀態轉移及反事實事件 |
| 真人讀取與事件 | [human_roles.py](../human_roles.py)、[human_likeness.py](../human_likeness.py) | 沿用 CSV 鏡像、地圖對應、持有物、備料與出餐事件及 JSON 解析方式。S3 加入 pickle 稽核、相鄰轉移對齊、B 事件判定與每人每圖聚合 |
| 聚合 | [analyze.py](../analyze.py) 的 S2 排名報告 | S3 聚合每局與每種噪聲，做同 seed、同座位的 baseline 差分，以 seed 為 bootstrap 單位 |

## 重跑

Lab PC 使用現有的 `rl_assignment_3` Conda 環境和專案內的補充依賴。套件版本、上游程式 commit 和 S2 基線 commit 可見 [environment.txt](results/environment.txt)。原始資料是官方 [2019_hh_trials_all.pickle](https://github.com/HumanCompatibleAI/overcooked_ai/blob/master/src/human_aware_rl/static/human_data/cleaned/2019_hh_trials_all.pickle)。FCP 演員權重及網路設定來自 [ZSC-Eval policy pool](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool)。兩個權重相關檔案的路徑及 SHA-256 均記在每輪 manifest。

下列是重跑命令。每輪請用新的輸出目錄。無 checkpoint 時可用 `--egos adapt fixed` 跑兩支腳本。

```bash
s3_python=$HOME/miniconda3/envs/rl_assignment_3/bin/python
export PYTHONPATH="$PWD/experiments/external/s3_deps:$PWD/experiments/external/ZSC-Eval"
export MPLCONFIGDIR=/tmp/rl-final-s3-mpl

"$s3_python" -m experiments.s3.human \
  --compare experiments/data/hh2019.csv.gz --max-trials 2 --out experiments/s3/results/replay_human_smoke
"$s3_python" -m experiments.s3.human \
  --compare experiments/data/hh2019.csv.gz --out experiments/s3/results/replay_human

"$s3_python" -m experiments.s3.evaluate --seeds 1 --out experiments/s3/results/replay_pilot_smoke
"$s3_python" -m experiments.s3.evaluate --workers 5 --out experiments/s3/results/replay_uniform
"$s3_python" -m experiments.s3.evaluate --config experiments/s3/pilot_interaction_slip.json \
  --seeds 1 --workers 3 --out experiments/s3/results/replay_slip_smoke
"$s3_python" -m experiments.s3.evaluate --config experiments/s3/pilot_interaction_slip.json \
  --workers 5 --out experiments/s3/results/replay_slip
"$s3_python" -m experiments.s3.evaluate --config experiments/s3/followup.json \
  --workers 6 --out experiments/s3/results/replay_followup

for s3_run in replay_uniform replay_slip replay_followup; do
  "$s3_python" -m experiments.s3.analyze "experiments/s3/results/$s3_run"
  "$s3_python" -m experiments.s3.verify "experiments/s3/results/$s3_run"
done
"$s3_python" -m experiments.s3.verify experiments/s3/results/replay_slip \
  --against experiments/s3/results/replay_uniform
```

`human` 的 `--input` 也接受保留 trial 與原始步號的 S2 CSV。使用 pickle 時請限定已知來源。若資料只有去除 trial 資訊的 state/action pairs，無法重建玩家層級分析。Python 需要能匯入 pandas、NumPy 和 Matplotlib。模擬另外需要 [ZSC-Eval](https://github.com/sjtu-marl/ZSC-Eval) 的原始碼與相容依賴。現有 Lab PC 的環境已可直接執行上面的命令。

## 輸出

- 真人資料在 [human_2019_audited](results/human_2019_audited)。`availability.json` 保存欄位、資料 hash、對齊結果與執行指令。可用分布、分母和中位數見 `distribution_summary.csv`，逐人逐圖數據見 `player_map_metrics.csv`。配對層級差值見 `within_dyad_gaps.csv`，互動上下文見 `interaction_context.csv`。
- 模擬資料在 [pilot_uniform](results/pilot_uniform)、[pilot_interaction_slip](results/pilot_interaction_slip)、[followup](results/followup)。每輪保存 `config.json`、`manifest.json`、`episodes.csv` 和逐步的 `traces/*.jsonl.gz`。主要彙總是 `partner_characteristics.csv`、`ego_by_noise.csv`、`allocation_changes.csv`、`takeovers.csv` 和 `interaction_2x2.csv`。追蹤驗證摘要在 `verification.json`。

自主迭代研究的最新結果見 [FINAL_REPORT.md](FINAL_REPORT.md)，重跑程序見 [REPRODUCE_RESEARCH.md](REPRODUCE_RESEARCH.md)。

B 動作可靠度專項的最新結果與舊判讀修正見 [B_VALIDATION_REPORT.md](B_VALIDATION_REPORT.md)，重現程序見 [REPRODUCE_B_VALIDATION.md](REPRODUCE_B_VALIDATION.md)。
