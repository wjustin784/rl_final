# S2 held-out partner validation | 2026-12-14T13:49:39+08:00 (Taipei)

## Tier 1 — Core realism gate

Each cell gives the Wasserstein distance to the human reference divided by its split-half noise ceiling, followed by the number of eligible partner episodes. A ratio of 1 or lower passes.

| Layout | Metric | Human mean | R | Stochastic | Reactive |
|---|---|---:|---:|---:|---:|
| random1 | SR | 0.478 | 1.746 (440) | 0.726 (96) | 1.026 (95) |
| random1 | SI | 0.429 | 1.470 (447) | 0.660 (96) | 0.570 (96) |
| random1 | dwell | 6.448 | 1.844 (447) | 0.839 (96) | 0.723 (96) |
| random3 | SR | 0.444 | 2.362 (349) | 0.587 (95) | 0.541 (95) |
| random3 | SI | 0.433 | 2.242 (372) | 0.710 (96) | 0.763 (96) |
| random3 | dwell | 5.537 | 2.453 (372) | 0.973 (96) | 1.054 (96) |
| unident_s | SR | 0.375 | 2.048 (425) | 0.755 (95) | 0.720 (96) |
| unident_s | SI | 0.484 | 2.366 (433) | 1.014 (96) | 0.876 (96) |
| unident_s | dwell | 12.635 | 2.195 (433) | 0.446 (96) | 0.563 (96) |

## Tier 2 — Behavioral diagnostics

Cells show the normalized Wasserstein distance and the number of eligible partner episodes.

| Layout | Metric | Human mean | R | Stochastic | Reactive |
|---|---|---:|---:|---:|---:|
| random1 | interact_active | 0.128 | 1.378 (480) | 1.353 (96) | 1.516 (96) |
| random1 | idle | 0.533 | 3.291 (480) | 3.231 (96) | 3.308 (96) |
| random1 | react | 0.015 | 0.490 (400) | 0.591 (94) | 0.568 (95) |
| random1 | sw_same | 0.189 | 1.268 (431) | 1.751 (94) | 1.561 (96) |
| random1 | sw_diff | 0.217 | 0.761 (396) | 1.463 (96) | 1.096 (94) |
| random3 | interact_active | 0.118 | 1.259 (480) | 1.003 (96) | 0.931 (96) |
| random3 | idle | 0.551 | 3.175 (480) | 3.367 (96) | 3.353 (96) |
| random3 | react | -0.027 | 0.483 (310) | 0.452 (95) | 0.525 (95) |
| random3 | sw_same | 0.179 | 1.020 (305) | 1.391 (91) | 1.626 (94) |
| random3 | sw_diff | 0.222 | 0.944 (310) | 1.465 (94) | 1.323 (91) |
| unident_s | interact_active | 0.256 | 1.046 (456) | 0.756 (96) | 0.814 (96) |
| unident_s | idle | 0.579 | 3.960 (480) | 3.945 (96) | 4.040 (96) |
| unident_s | react | -0.025 | 0.752 (406) | 1.702 (96) | 2.102 (93) |
| unident_s | sw_same | 0.184 | 2.694 (317) | 1.571 (86) | 3.758 (85) |
| unident_s | sw_diff | 0.193 | 1.700 (397) | 0.899 (95) | 0.713 (96) |

## Tier 3 — Team output

Cells show mean soups delivered per episode and the percentage of episodes with zero deliveries.

| Layout | Human | R | Stochastic | Reactive |
|---|---:|---:|---:|---:|
| random1 | 4.57 / 5.9% | 6.45 / 5.2% | 6.00 / 2.1% | 6.84 / 0.0% |
| random3 | 3.49 / 7.8% | 3.65 / 11.0% | 3.90 / 2.1% | 3.80 / 3.1% |
| unident_s | 7.85 / 1.9% | 13.54 / 5.4% | 12.14 / 0.0% | 10.90 / 0.0% |
