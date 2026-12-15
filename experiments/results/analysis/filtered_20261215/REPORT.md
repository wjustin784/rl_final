# Group 15 | Inactive Player Filtering
2026-12-15 14:08 Asia/Taipei

This retrospective sensitivity analysis uses hh2019.csv.gz and the frozen player-disjoint split. The same participants have contributed to earlier analyses. No new independent human test was collected.

Both seats are excluded from any non-overlapping 400-step segment where either seat records STAY on every step. The filter leaves ordinary idling, slow actions and zero scores eligible. Of 156 complete segments, 142 remain. Incomplete tails are outside the analysis, including 1,059 training and 48 test steps for S5. The four retained counts are 36 calibration, 34 validation, 38 S5 training and 34 S5 test segments.

## Partner realism
SR-only calibration on seeds 1–2 returned the same settings. Validation used seeds 3–4. Each core ratio divides the median sampled Wasserstein distance by the 95th percentile of 500 human split halves. Combined S2 samples both components with equal probability. R passes 3/9, both components and Combined S2 pass 8/9. Combined S2 misses SI on unident_s at 1.050. Replication changes simulation seeds and reuses the human reference, passing 9/9. Omitting one validation pair at a time gives 7–9 passes. Diagnostic measures are descriptive.

## Capability shift
The S3 file summarizes the same 34 retained validation segments. Empty-handed interactions facing the serving tile and pickup-to-delivery steps on the most frequent matching route are descriptive only. The route key holds pickup pose, ordered non-STAY moves and delivery pose. No S3 agent rankings were evaluated here.

## Exploratory ranking
We fitted only the three S5 behavior clones for 15 epochs with seed 2019. Test actions measure prediction quality. S5 is a proxy for human collaboration. The ranking covers seven frozen methods, five seeds, three layouts, two seats, 20 repeats and four simulated pools. All 4,200 S5 episodes were regenerated. R and the two S2 components reuse 12,600 unchanged episodes. S2 averages its components. Score-first Kendall tau-b against S5 is 0.714 for both R and S2. Mean per-layout tau-b is 0.651 for R and 0.587 for S2. The paired difference is -0.063 with a 95% interval of [-0.222, 0.254]. The 5,000 paired bootstrap draws resample checkpoint seeds and repetitions with the proxy fixed. An alignment advantage is unproven.

## Adaptation probe
The filtered validation team-score 75th percentiles are 6, 5 and 10 soups on random1, random3 and unident_s. We rescored 1,440 unchanged probe episodes. Without added action noise, the random-role probe passes 65.0% and 70.8% of games with Stochastic and Reactive partners. A high score alone cannot establish adaptation.
