# Filtered evaluation · 2026-12-15

Read the [experiment report](REPORT.md) for the filtering rule, evaluation design and limitations. The 23 files in [SHA256SUMS](SHA256SUMS) match the published Notion archive. Run `sha256sum -c SHA256SUMS` in this directory to verify them.

| Question | Results |
| --- | --- |
| Which segments were retained? | [Counts by split and layout](filter_counts.csv) |
| Did S2 pass the realism checks? | [Validation](validation/core.csv) · [Replication](replication/core.csv) · [Leave-one-pair-out](sensitivity/omissions.csv) |
| What did the human S3 audit measure? | [Descriptive statistics](s3/validation.csv) |
| How accurately did S5 predict held-out actions? | [Behavior cloning metrics](s5/metrics.csv) |
| How did the seven methods rank? | [Scores and retention](ranking/method_scores.csv) · [Alignment](ranking/alignment.csv) · [Aggregation sensitivity](ranking/aggregation_sensitivity.csv) |
| Does high reward identify adaptation? | [Probe errors](iff/error_rates.csv) · [Paired effects](iff/paired_effects.csv) |

## Reproduction

From `experiments/`, use the Linux CPU runtime configured by `setup_runtime.py`. The commands below regenerate the player-disjoint baseline, run the filtered evaluation and matched control, then verify the comparison. They use the archived December 14 inputs. The final command writes a new archive under `results/analysis/active_20261215/`. Local run directories contain intermediate data and model files.

```bash
python3.10 setup_runtime.py
bash run_player_split.sh
bash run_active.sh active_rank.py
bash run_active.sh active_checks.py
bash run_active.sh active_s3.py
bash run_active.sh active_control.py
bash run_active.sh active_report.py
```
