# Group 15 experiment record — December 14, 2026

Seven frozen Overcooked ego methods were evaluated on Coordination Ring (random1), Counter Circuit (random3) and Asymmetric Advantages (unident_s). Each episode lasted 400 steps. All reported times use Asia/Taipei (UTC+8).

| Time | Experiment | Result |
|---|---|---|
| 13:49 | [Primary S2 validation](../s2_20261214/primary_report.md) | R passed 0/9 core cells, Stochastic 8/9 and Reactive 7/9. |
| 14:02 | [Independent replication](replication/tiers.csv) | Stochastic passed 8/9 and Reactive 9/9 across 2,304 episodes. |
| 14:02 | [Equal-mixture primary validation](combined_validation.csv) and [replication](combined_replication.csv) | Combined S2 passed 8/9 initially (random3 dwell ratio 1.011) and 9/9 in replication. |
| 14:02 | [S5 behavior cloning](s5/validation.json) | All three models outperformed the action-frequency baseline on held-out negative log likelihood. Four human dyads were held out per layout. |
| 14:03 | [Adaptation probes](iff/report.md) | Across 1,440 episodes, high scores produced both false positives and false negatives for adaptation. |
| 14:13 | [Ego rankings](ranking/report.md) | 16,800 episodes. The score-first S2 ranking was closer to S5 on two layouts, but its aggregate τ-b was 0.619 versus 0.810 for R. |
| 14:14 | [S5 action-mask sensitivity](s5_mask_sensitivity/alignment_comparison.csv) | Removing the action mask in 4,200 matched episodes gave the same aggregate S2-minus-R difference in τ-b. |
| 14:34 | [Aggregation sensitivity](ranking/aggregation_sensitivity.csv) | Averaging within-layout τ-b gave a difference of +0.159 for S2 minus R, compared with −0.190 when averaging scores first. Both paired 95% confidence intervals included zero. |

## Reading the episode logs

The [calibration and validation directory](../s2_20261214/) contains episode logs, frozen settings and the human noise ceiling. To reconstruct the primary sample, replace the 96 random1 Stochastic rows in validate.csv with validate_recovery.csv. The primary sample contains 2,016 episodes. The equal-mixture analysis uses the 576 S2 episodes in that sample.

[Ranking episodes](ranking/episodes.csv) contains all four pools, including the 4,200 S5 episodes also stored in ranking/s5_shard. The shard and the primary validation replacement each overlap their respective combined records. Separate files hold the [replication episodes](replication/episodes.csv), [probe episodes](iff/episodes.csv) and [action-mask sensitivity episodes](s5_mask_sensitivity/episodes.csv).
