# S3 Part B | Action Reliability
2026-12-15 15:15 Asia/Taipei

The 1% S3B intervention increased the pooled Invalid Interaction Rate from 14.04% to 18.65%. Human players recorded 6.94%. The fixed intervention did not close the aggregate gap. Interaction context explains why the aggregate can be misleading.

## Sample and design

Human data came only from hh2019.csv.gz. The same five validation pairs supplied 34 complete joint windows of 400 steps after five exclusions for an all-STAY player. Both players were retained in eligible windows. No human data were used to select the 1% intervention. This is a previously examined reference sample. For the final action of a window, the next state supplies its outcome only.

We ran 18 pilots and 4,320 formal games. Each arm covers 20 frozen R partners (10 bias families, mid and final checkpoints), six fixed ego methods (SP, E3T, FCP, MEP, HSP, COLE), seeds 3–4, two seats and three layouts. Matched seeds are shared between arms. We measure the partner only. There was no ego training or ranking.

- R uses standard action masks.
- S3B independently draws a 1% chance per step to issue INTERACT after the partner samples its masked action. An existing INTERACT remains unchanged. The environment executes every replacement. This is a fixed stress test. Of 5,161 replacements, 4,417 were invalid and 744 succeeded.
- Unmask enables only the partner's INTERACT action in every state before sampling. It preserves the remaining action masks and the entire ego policy. It is an ablation.

## Measurements

The primary rate is the total number of invalid INTERACT actions divided by the total number of observed INTERACT actions. For these layouts, a successful pickup, exchange, placement or delivery changes the acting player's inventory. We checked the human transitions against terrain, inventory and pot state and excluded virtual inputs. Every inventory change followed an actual recorded INTERACT. Empty-denominator seats have undefined individual rates.

The 5,000 cluster bootstrap draws resample human pairs and AI bias families within layout, matching arms and checkpoints for each family. The ego panel is fixed. Only five human pairs limit generalization. The supplementary distribution test uses the project split-half p95 over 500 draws and 300 size-matched samples of defined seat-level rates. It is descriptive for S3B. R and S3B each fall within the reference noise ceiling on two of three layouts. Neither passes unident_s.

## Context and recovery

Of 10,384 invalid R interactions, 10,326 occurred at a pot. The replay matched the team score, interaction count, invalid count and invalid pot count in each of 1,440 games. In 3,694 cases the player held a dish at a cooking pot. In 4,737 cases it held an onion at a cooking or ready pot. The overlapping same-pot flag marks both players interacting there on the same step. The pre-action state cannot always explain the outcome because interactions are resolved sequentially.

Outside pots the pooled rates are 6.84% for humans, 0.12% for R and 7.35% for S3B. This post hoc sensitivity analysis leaves the primary endpoint unchanged. The standard mask rules out the three example contexts in the specification. Thus a missing behavior in R can reflect action availability.

An opportunity is a contiguous run of steps satisfying the same condition. An event counts once if any recorded press occurs during it. Recurrence uses later comparable opportunities after the first affected run in the same seat and window. The recovery proxy requires the very next INTERACT to succeed within ten steps with full follow-up. The next success can serve another task. Only two of the 49 human recoveries were at the same terrain type. Intent and knowledge of the rules cannot be inferred.

## Files and reproduction

summary.csv gives pooled and mean individual rates. rules.csv and terrain.csv provide denominators. contrasts.csv reports differences as proportions. checkpoints.csv contains cooperation and role diagnostics. validation.csv includes all 4,320 formal AI episodes. Human outputs are aggregated and contain no player IDs. The archive includes the experiment scripts and SHA-256 checksums.

Copy code files to the project experiments directory with the existing frozen runtime and active_20261215 manifest. Use a fresh output directory for a new run.

```bash
bash run_s3b.sh s3b.py
bash run_s3b.sh s3b_human.py
bash run_s3b.sh s3b_checks.py
bash run_s3b.sh s3b_results.py
bash run_s3b.sh s3b_replay.py
```
