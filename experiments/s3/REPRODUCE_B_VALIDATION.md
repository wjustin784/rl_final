# B 動作可靠度專項重跑

在 Lab PC 的 repo 根目錄執行。輸入為 [原 S3 工作](REPRODUCE_RESEARCH.md) 已產生的 coverage、coverage_refined 和 confirm。公開模型的指紋以各次 provenance.json 為準。random3 使用同一個官方 policy pool 版本的 benchmark YAML、MLP、RNN 和 FCP seed 1，使用 REPRODUCE_RESEARCH 的下載步驟，把該段的 random1 改成 random3 即可。

```bash
set -e
s3_py=$HOME/miniconda3/envs/rl_assignment_3/bin/python
export PYTHONPATH="$PWD/experiments/external/s3_deps:$PWD/experiments/external/ZSC-Eval"
export MPLCONFIGDIR=/tmp/rl-final-s3-mpl
prior=experiments/s3/results/research
out=experiments/s3/results/b_validation_replay
s3_b=experiments/s3/reliability
mkdir -p "$out"

"$s3_py" -m experiments.s3.reliability.audit --reference "$prior/coverage" --b "$prior/coverage_refined" \
 --out "$out/audit_smoke" --smoke
nice -n 8 "$s3_py" -m experiments.s3.reliability.unmasked --config "$s3_b/unmasked_random1.json" \
 --limit-seeds 1 --limit-partners 1 --out "$out/unmask_smoke"
nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_b/masked_random3.json" \
 --limit-seeds 1 --limit-partners 1 --out "$out/random3_smoke"
nice -n 8 "$s3_py" -m experiments.s3.reliability.unmasked --config "$s3_b/unmasked_random1.json" \
 --workers 2 --out "$out/unmask"
nice -n 8 "$s3_py" -m experiments.s3.research.run --config "$s3_b/masked_random3.json" \
 --workers 2 --out "$out/random3"

nice -n 8 "$s3_py" -m experiments.s3.reliability.audit --reference "$prior/coverage" --b "$prior/coverage_refined" \
 --extra-r "$out/random3" --unmasked "$out/unmask" --out "$out/audit_full"
"$s3_py" -m experiments.s3.reliability.summary "$out/audit_full" --out "$out/summary_final"
nice -n 8 "$s3_py" -m experiments.s3.reliability.compensation "$prior/confirm" --max-seeds 2 --out "$out/comp_smoke"
nice -n 8 "$s3_py" -m experiments.s3.reliability.compensation "$prior/confirm" --out "$out/compensation"
nice -n 8 "$s3_py" -m experiments.s3.reliability.policy_check "$prior/confirm" --out "$out/policy_check"
"$s3_py" -m experiments.s3.reliability.plot_branches "$out"
"$s3_py" -m experiments.s3.research.effects verify "$out/random3"
"$s3_py" -m experiments.s3.research.effects verify "$out/unmask"
```

資料索引見 [B 專項報告](B_VALIDATION_REPORT.md)。摘要重抽樣使用種子 21645，回放使用 79931。逐步輸出保存用過的 State 與 Joint Action。正在跑的 checkpoint rollout 可用原設定及同版本程式加上 --resume 續跑。
