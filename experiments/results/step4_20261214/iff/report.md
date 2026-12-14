# Can a high cooperation score identify adaptation?

Completed December 14, 2026 at 14:03:02 Taipei time. The 1,440 episodes cross two S2 components, three layouts, three probes, two levels of action noise and both player positions. A high score reaches the 75th percentile of human deliveries in the same layout (6 soups on random1, 5 on random3 and 10 on unident_s). Each cell below contains 120 episodes and a paired stratified bootstrap 95% confidence interval.

| Partner | Action noise | Adaptive probe below threshold | Random-role probe above or at threshold | Fixed-onion probe above or at threshold |
|---|---:|---:|---:|---:|
| Stochastic | 0% | 33.3% [25.8%, 40.8%] | 65.0% [56.7%, 72.5%] | 1.7% [0.0%, 4.2%] |
| Stochastic | 20% | 80.8% [75.0%, 86.7%] | 15.0% [9.2%, 20.8%] | 1.7% [0.0%, 4.2%] |
| Reactive | 0% | 33.3% [25.0%, 41.7%] | 70.0% [63.3%, 76.7%] | 1.7% [0.0%, 4.2%] |
| Reactive | 20% | 80.0% [74.2%, 85.8%] | 21.7% [15.8%, 28.3%] | 0.8% [0.0%, 2.5%] |

Without added action noise, the random-role probe reached the threshold in 65–70% of episodes despite ignoring partner cues. The adaptive probe fell below the threshold in one third of episodes in both pools. These observations contradict both directions of the proposed equivalence for the tested probes and thresholds.

All 1,440 episodes included a partner member switch. Role events confirmed a change of task side in 1,411 episodes. Scripted pathfinding used fallback actions four times across two episodes. Holding other inputs fixed and swapping the partner's held object changed the adaptive probe's task choice in 100/100 comparisons. Neither negative control changed its choice in those comparisons. See [paired effects](paired_effects.csv) for score differences by layout and their uncertainty.
