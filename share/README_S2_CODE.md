# S2 程式碼說明（Group 15）

## 環境（照 experiments/REPORT_DETAILED.md 第 77–91 行）
1. `git clone https://github.com/sjtu-marl/ZSC-Eval` 到 `experiments/external/ZSC-Eval`，然後 `pip install -e . --no-deps`
2. Policy pool：從 HuggingFace `Leoxxxxh/ZSC-Eval-policy_pool` 下載到 `experiments/external/policy_pool`
3. Human 資料：Carroll et al. 2019 的 `hh2019.csv` 放到 `experiments/external/human_data/`（只用 CSV，不要載入 pickle）
4. `conda activate zsceval`（Python 3.9），所有指令在 `experiments/` 底下跑

## 共用基礎
- `harness.py`：ego × partner 配對評估；含 `FluidRoleAgent(q)`、`trace=True`（每 50 步事件數）
- `pools.py`：ego 和 partner pool（R = ZSC-Eval 的 20 個 bias agents）
- `run.py`：平行、可續跑的 runner，每局一行 CSV

## S2 相關腳本（依時間順序）
| 檔案 | 做什麼 |
|---|---|
| `human_roles.py` | 從 human 資料推出事件，算分工程度 SI |
| `switch_rate.py` | agents 和 human 的換邊率 SR |
| `calibrated_r.py`, `calibrated_r_blend.py` | 依 human SI 重新加權 R |
| `validate_bots.py` | scripted partner 的 manipulation check |
| `switch_cost.py` | switching cost（q0.1 vs q0.45） |
| `probe_run.py`, `probe_analyze.py` | iff validity probe |
| **`human_likeness.py`** | **最新（12/09 後）**：human-likeness 指標套件 + noise ceiling |

結果在 `results/analysis/s2_roles/`、`results/analysis/s2_likeness/`。
文件：`docs/plan/S2_NEXT_PLAN.md`（目前計畫）、`docs/plan/S2_PARTNER_VALIDATION.md`（驗證標準草案）。
