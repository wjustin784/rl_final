# Ego rankings and alignment with the S5 human proxy

Completed December 14, 2026 at 14:13 Taipei time. Seven frozen ego methods played five training seeds, three layouts and both positions. Each pool contributed 20 episodes per method, seed, layout and position, for 16,800 episodes. Combined S2 assigns equal weight to Stochastic and Reactive.

## Rank correlations

Entries show the estimate and paired bootstrap 95% CI. Each of 5,000 draws resamples checkpoints within each method and partner or episode replicates within each layout, preserving position and cross-pool pairing. In the equal-weight summary, each method's score is averaged across the three layouts before ranking. S5 is a behavior clone trained on human trajectories.

| Layout | Partner pool | Kendall τ-b vs S5 | Spearman ρ vs S5 | Kendall τ-b vs R | Δτ vs R in alignment with S5 |
|---|---|---:|---:|---:|---:|
| Equal-weight layouts | R | 0.810 [0.333, 0.905] | 0.929 [0.464, 0.964] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| Equal-weight layouts | Stochastic | 0.810 [0.524, 1.000] | 0.929 [0.679, 1.000] | 0.810 [0.429, 0.905] | 0.000 [-0.190, 0.381] |
| Equal-weight layouts | Reactive | 0.524 [0.429, 0.905] | 0.714 [0.643, 0.964] | 0.524 [0.238, 0.619] | -0.286 [-0.381, 0.381] |
| Equal-weight layouts | S2 | 0.619 [0.429, 1.000] | 0.786 [0.643, 1.000] | 0.619 [0.333, 0.810] | -0.190 [-0.286, 0.381] |
| random1 | R | 0.429 [0.048, 0.810] | 0.536 [0.071, 0.893] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| random1 | Stochastic | 0.810 [0.524, 0.905] | 0.893 [0.607, 0.964] | 0.619 [0.238, 0.905] | 0.381 [-0.095, 0.667] |
| random1 | Reactive | 0.810 [0.488, 1.000] | 0.893 [0.607, 1.000] | 0.429 [0.048, 0.714] | 0.381 [-0.190, 0.762] |
| random1 | S2 | 0.810 [0.524, 0.905] | 0.893 [0.643, 0.964] | 0.619 [0.143, 0.810] | 0.381 [-0.095, 0.667] |
| random3 | R | 0.810 [0.143, 0.905] | 0.893 [0.198, 0.964] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| random3 | Stochastic | 0.619 [0.143, 0.905] | 0.786 [0.214, 0.964] | 0.429 [0.048, 0.781] | -0.190 [-0.476, 0.476] |
| random3 | Reactive | 0.524 [0.143, 0.905] | 0.750 [0.179, 0.964] | 0.333 [0.048, 0.714] | -0.286 [-0.571, 0.476] |
| random3 | S2 | 0.619 [0.143, 0.905] | 0.786 [0.179, 0.964] | 0.429 [0.048, 0.714] | -0.190 [-0.524, 0.476] |
| unident_s | R | 0.714 [0.333, 0.905] | 0.857 [0.429, 0.964] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |
| unident_s | Stochastic | 0.976 [0.524, 1.000] | 0.991 [0.679, 1.000] | 0.781 [0.333, 0.905] | 0.262 [-0.190, 0.476] |
| unident_s | Reactive | 0.810 [0.429, 1.000] | 0.893 [0.643, 1.000] | 0.524 [0.143, 0.810] | 0.095 [-0.286, 0.571] |
| unident_s | S2 | 1.000 [0.524, 1.000] | 1.000 [0.679, 1.000] | 0.714 [0.333, 0.905] | 0.286 [-0.195, 0.571] |

## Method ranks and score retention

| Method | R rank | Stochastic rank | Reactive rank | Combined S2 rank | S5 rank | Stochastic / R | Reactive / R |
|---|---:|---:|---:|---:|---:|---:|---:|
| MEP | 1 | 1 | 2 | 1 | 2 | 93.3% | 89.0% |
| E3T | 5 | 3 | 1 | 2 | 4 | 102.5% | 103.5% |
| FCP | 2 | 2 | 3 | 3 | 1 | 93.4% | 90.7% |
| TrajeDi | 3 | 4 | 4 | 4 | 3 | 93.7% | 91.5% |
| COLE | 6 | 6 | 5 | 5 | 6 | 90.2% | 91.6% |
| HSP | 4 | 5 | 6 | 6 | 5 | 83.2% | 78.9% |
| SP | 7 | 7 | 7 | 7 | 7 | 90.0% | 95.3% |

[Method scores](method_scores.csv) includes per-layout scores, rank changes, drops relative to R, retention and confidence intervals.

## Sensitivity to aggregation order

Computed December 14, 2026 at 14:34 Taipei time from the same episodes and paired bootstrap draws. Per-layout mean τ-b averages three within-layout correlations with S5. Score-first τ-b ranks methods after averaging their scores across layouts.

| Partner pool | Per-layout mean τ-b [95% CI] | Score-first τ-b [95% CI] |
|---|---:|---:|
| R | 0.651 [0.333, 0.746] | 0.810 [0.333, 0.905] |
| Stochastic | 0.801 [0.492, 0.841] | 0.810 [0.524, 1.000] |
| Reactive | 0.714 [0.492, 0.841] | 0.524 [0.429, 0.905] |
| S2 | 0.810 [0.492, 0.841] | 0.619 [0.429, 1.000] |
| Combined S2 minus R | 0.159 [-0.097, 0.396] | -0.190 [-0.286, 0.381] |

The estimated S2 advantage changes sign with aggregation order. Both paired confidence intervals include zero. COLE and HSP differ by 0.2667 points in the combined S2 score-first ranking (140.5833 versus 140.3167).

## S5 action-mask sensitivity

At 14:14 Taipei time, a further 4,200 matched episodes allowed the same S5 models to sample all six actions. Score-first τ-b with S5 was 0.905 for R and 0.714 for combined S2. The difference was −0.190 [−0.286, 0.381]. See the [full comparison](../s5_mask_sensitivity/alignment_comparison.csv).
