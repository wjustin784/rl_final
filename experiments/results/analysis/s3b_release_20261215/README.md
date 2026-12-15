# S3 Part B · Action Reliability

The 1% interaction intervention raised the invalid interaction rate from 14.04% to 18.65%. The human reference was 6.94%. Pot interactions accounted for 99.44% of invalid interactions in the original R pool. [Read the full report](REPORT.md) for the controls, limitations and secondary analysis.

| Group | Invalid interactions | Total interactions | Invalid rate | Rate excluding pots |
|---|---:|---:|---:|---:|
| Human | 123 | 1,772 | 6.94% | 6.84% |
| R | 10,384 | 73,970 | 14.04% | 0.12% |
| S3B | 14,740 | 79,036 | 18.65% | 7.35% |
| Unmask | 263,165 | 301,684 | 87.23% | 88.49% |

The last column is a post hoc sensitivity analysis. The experiment measures partner behavior. It does not establish how well the benchmark distinguishes ego algorithms.

## Data and verification

- [Summary and confidence intervals](summary.csv), [paired contrasts](contrasts.csv) and [noise ceilings](noise_ceiling.csv)
- [All 4,320 AI episodes](validation.csv), [checkpoint comparisons](checkpoints.csv) and [R replay audit](replay.json)
- [Terrain breakdown](terrain.csv), [rule-related events](rules.csv), [human contexts](human_context.csv) and [recovery windows](recovery_sensitivity.csv)

The 21 payload files match the Notion archive. The six scripts are in the repository's [experiments directory](../../../). From that directory, run `sha256sum -c results/analysis/s3b_release_20261215/SHA256SUMS` to verify the snapshot. The [filtered evaluation pipeline](../filtered_20261215/README.md) generates the local participant split and segment manifest used for reproduction. New S3B runs write to a separate directory, `results/analysis/s3b_20261215/`.
