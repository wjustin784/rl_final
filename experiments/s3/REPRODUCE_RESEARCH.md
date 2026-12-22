# S3 自主迭代研究重現

本輪 [結果](FINAL_REPORT.md) 使用 Lab PC 既有 Conda 與 S3 依賴。跑前確定 cwd 為 repo 根目錄。舊 B 診斷使用前一輪已保存的 followup 軌跡。S2 原始程式由 [環境與版本](results/environment.txt) 所列的 commit 提供。

## 正式 R 的來源

使用發布版本 `a39b45a326c6fb9c4aee79550903a7de702c6974` 的 [ZSC-Eval policy pool](https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/tree/a39b45a326c6fb9c4aee79550903a7de702c6974)。只需 benchmark YAML、YAML 內的 20 個 R actors、MLP policy config、一個 FCP actor 和 RNN policy config。完整清單與 SHA-256 在 [R provenance](results/research/coverage/provenance.json)。

```bash
s3_pool=experiments/external/policy_pool
s3_hf=https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/resolve/a39b45a326c6fb9c4aee79550903a7de702c6974
s3_yaml=random1/hsp/s1/hsp/benchmarks-s20.yml
mkdir -p "$s3_pool/random1/hsp/s1/hsp" "$s3_pool/random1/policy_config" "$s3_pool/random1/fcp/s2/fcp-S2-s36"
curl --fail --location "$s3_hf/$s3_yaml" -o "$s3_pool/$s3_yaml"
{
  awk '/^[[:space:]]+actor: .*_w0_actor.pt$/ {print $2}' "$s3_pool/$s3_yaml"
  printf '%s\n' random1/policy_config/mlp_policy_config.pkl random1/policy_config/rnn_policy_config.pkl random1/fcp/s2/fcp-S2-s36/1.pt
} | while IFS= read -r s3_file; do
  test -s "$s3_pool/$s3_file" || curl --fail --location --retry 2 "$s3_hf/$s3_file" -o "$s3_pool/$s3_file" || exit
done
```

## 執行順序

以下使用新輸出目錄。長任務每個分塊先寫 .partial 目錄，成功後原子更名。重新執行同一指令加 `--resume`，會核對設定、模型與程式 hash，再保留完整的既有分塊並完成其餘工作。續跑已在 smoke 的暫存複本驗證，合併 CSV 與原始輸出逐位元相同。主要工作以低優先序與最多三個 workers 執行。

```bash
set -e
s3_py=$HOME/miniconda3/envs/rl_assignment_3/bin/python
export PYTHONPATH="$PWD/experiments/external/s3_deps:$PWD/experiments/external/ZSC-Eval"
export MPLCONFIGDIR=/tmp/rl-final-s3-mpl
s3_top=experiments/s3
s3_output="$s3_top/results/research_replay"
s3_config="$s3_top/research/configs"
s3_grid=experiments/external/ZSC-Eval/zsceval/envs/overcooked/overcooked_ai_py/data/layouts/random1.layout
mkdir -p "$s3_output"

nice -n 8 "$s3_py" -m experiments.s3.research.observations --max-trials 2 --out "$s3_output/human_smoke"
nice -n 8 "$s3_py" -m experiments.s3.research.observations --out "$s3_output/human"
nice -n 8 "$s3_py" -m experiments.s3.research.diagnose "$s3_top/results/followup" --grid "$s3_grid" --out "$s3_output/b_diagnosis"

nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_config/coverage.json" \
  --limit-seeds 1 --limit-partners 1 --out "$s3_output/r_smoke"
nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_config/coverage.json" \
  --workers 3 --out "$s3_output/coverage"
for s3_design in explore explore_ring coverage_refined; do
  nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_config/$s3_design.json" \
    --limit-seeds 1 --out "$s3_output/${s3_design}_smoke"
done
for s3_design in explore_ring coverage_refined donors; do
  nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_config/$s3_design.json" \
    --workers 3 --out "$s3_output/$s3_design"
done

"$s3_py" -m experiments.s3.research.effects schedule "$s3_output/donors" \
  "$s3_config/confirm_design.json" "$s3_output/confirm_config.json"
nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_output/confirm_config.json" \
  --limit-seeds 1 --workers 2 --out "$s3_output/confirm_smoke"
nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_output/confirm_config.json" \
  --workers 3 --out "$s3_output/confirm"

for s3_run in coverage explore_ring coverage_refined donors confirm; do
  nice -n 8 "$s3_py" -m experiments.s3.research.effects verify "$s3_output/$s3_run"
done
for s3_run in explore_ring confirm; do
  "$s3_py" -m experiments.s3.research.effects study "$s3_output/$s3_run"
done
"$s3_py" -m experiments.s3.research.summarize "$s3_output/human" \
  --coverage "$s3_output/coverage" --out "$s3_output/coverage_summary"
nice -n 8 "$s3_py" -m experiments.s3.research.gap_coverage "$s3_output/coverage" \
  "$s3_output/coverage_refined" "$s3_output/confirm" --grid "$s3_grid" --out "$s3_output/gap_refined"
"$s3_py" -m experiments.s3.research.coverage_ci "$s3_output/gap_refined" \
  "$s3_output/human/profiles.csv" "$s3_output/coverage/episodes.csv"
nice -n 8 "$s3_py" -m experiments.s3.research.branch "$s3_output/confirm" --out "$s3_output/branch"
nice -n 8 "$s3_py" -m experiments.s3.research.branch "$s3_output/coverage" --official-r --out "$s3_output/branch_r"
```

[已執行的驗證設定](results/research/confirm_config.json) 含逐座位、逐 seed 的 yoked 時間表。[確認版 provenance](results/research/confirm/provenance.json) 保留實際指令、seed、程式雜湊和版本。[確認版 trace 稽核](results/research/confirm/verification.json) 核對了 480,000 筆 simulator transition 的時間、狀態銜接、Ego 動作、得分及備料與出餐計數。
