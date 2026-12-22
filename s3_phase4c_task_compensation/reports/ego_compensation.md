# Matched compensation pilot | Gate 2 failed in all four comparisons

**No net increase in takeover.** The most informative case was FCP2 with the serving constraint. Partner completion fell 12.5 percentage points and team completion fell by exactly as much. Two new ego wins were offset by two lost ego wins.



## Comparable opportunities

From 48 unmodified FCP1 × bias10_final source games, 24 new seeds in both seats, we took the earliest qualifying state for each pot, batch and next slot or ready soup. The partner held the correct item facing that pot. Each scenario allowed 24 more steps. We retained 468 preparation and 224 serving scenarios. No subsequent action, exposure, success or score entered extraction. Windows can overlap within a source game.

For each state, a search found two legal joint paths of at most 14 steps, one to finish the focal task and another to perform productive work elsewhere. Both were replayed through native masks and transitions. The partner can move to a neighboring tile while ego waits one step, then ego navigates, swaps cargo via a counter if necessary and interacts. This is a sufficient feasibility test. The pilot never commands these moves. Focal witness lengths averaged 8.10 and 8.88 steps. The alternative was another placement, pickup or delivery, including work of the same type at the other pot. [Scenario manifest with both paths](../manifests/scenarios.json)

SP1 and FCP2 saw the same world states, seats, observations and partner histories. Each policy consumed the entire prefix with its own hidden state and sampling stream. Prefix actions came from FCP1, so neither ego generated its own history. This gives matched opportunities at the cost of potentially atypical histories, particularly for recurrent FCP2. We restored the native simulator, both memories and sampling streams before each paired fork. A native FCP1 control reproduced the source continuation exactly in all 48 checks.

The 2,768 continuations compare C0 with C1 for preparation and C0 with C2 for serving. The frozen family rule persists across new instances in the continuation. The focal outcome always ends on the first completion of the initial pot slot or soup, regardless of later progress. All pairs enter the primary analysis. Sampling uncertainty uses 10,000 resamples of the 24 generation seeds, retaining all dependent observations together. Points weight each scenario equally. Intervals are exploratory and unadjusted.

## Paired first completion

All changes in the next table are percentage points, constrained minus original. Brackets show paired 95% intervals. Each row satisfies Δteam = Δpartner + Δego before rounding.

| Task and ego | Partner change | Ego wins C0 → constrained | Ego change | Team completion C0 → constrained | Team change |
|---|---:|---:|---:|---:|---:|
| Prep SP1 | −7.48 [−9.45, −5.63] | 6 → 1 | −1.07 [−2.10, 0.00] | 96.6% → 88.0% | −8.55 [−10.37, −6.83] |
| Prep FCP2 | −2.56 [−4.00, −1.24] | 22 → 13 | −1.92 [−3.97, 0.00] | 94.7% → 90.2% | −4.49 [−6.42, −2.57] |
| Serving SP1 | −9.38 [−13.11, −5.94] | 2 → 0 | −0.89 [−2.19, 0.00] | 83.0% → 72.8% | −10.27 [−14.42, −6.41] |
| Serving FCP2 | −12.50 [−16.11, −9.21] | 2 → 2 | 0.00 [−1.74, 1.83] | 87.9% → 75.4% | −12.50 [−16.59, −8.68] |

Unresolved counts under constraint were 56, 46, 61 and 55 in table order. Only serving with FCP2 met the prespecified 10 pp partner deficit in the controlled windows. The reference games had a larger throughput deficit because delays accumulate and change the number of chances. A delayed partner may still finish a particular task within 24 steps.

## Time, other work and reward

Times are in steps, assigning 25 if the relevant actor did not win by 24. The alternative counts ego completion of the next event at the other pot or direct delivery of its starting soup. Other work counts all team placements, pickups and deliveries except the initial focal completion. Reward is the native sparse score during the window. Short windows can end before downstream deliveries.

| Task and ego | Ego time | Team time | Alternative completed | Other work change [95% CI] | Reward change [95% CI] |
|---|---:|---:|---:|---:|---:|
| Prep SP1 | 24.90 → 24.97 | 2.92 → 14.50 | 46.8% → 27.8% | −52.6% [−55.3, −50.0] | −0.09 [−0.26, 0.08] |
| Prep FCP2 | 24.46 → 24.78 | 3.02 → 14.33 | 61.5% → 50.4% | −47.0% [−49.2, −44.7] | −0.21 [−0.38, −0.04] |
| Serving SP1 | 24.93 → 25.00 | 6.09 → 16.48 | 40.2% → 27.2% | −51.3% [−54.3, −47.9] | −2.50 [−4.00, −1.02] |
| Serving FCP2 | 24.95 → 24.83 | 5.47 → 16.37 | 42.0% → 15.2% | −51.4% [−54.3, −48.1] | −3.75 [−4.69, −2.80] |

[Times among successes](../results/pilot/times.csv) are unstable given very few ego wins. No starting-item handoffs were verified. On preparation, each ego saw three partner drops under constraint versus one under C0. The partner used the starting onion at another pot in 50 SP1 and 52 FCP2 constrained cases. No starting dishes were dropped under serving constraint. [Counts](../results/pilot/counts.csv)

## Why takeover remained rare

Both pots require the same tile. In the constrained continuations the partner remained there for all of the first 12 transitions in 456/468 preparation cases for each ego and 219/224 and 218/224 serving cases for SP1 and FCP2. In C0 these counts were 1, 0, 40 and 33. A legal route exists if the partner moves, yet during those occupied steps the ego cannot stand at the pot. Average same-instance retries under constraint ranged from 8.5 to 10.4. A [secondary clock-aligned check](../results/pilot/occupancy.csv) also found continuous occupancy in 97.3–98.9% of focal blocks with a fully observable clock. This descriptive check conditions on exposure. It cannot separate how much of the effect came from congestion versus ego decisions.

All preparation continuations under C1 had some block and 418/468 per ego had a focal block. Under C2, SP1 had 191/224 exposed and 187 focal, FCP2 had 202/224 exposed and 197 focal. This leaves 33 and 22 unexposed serving cases in the paired analysis. Across all four comparisons only four pairs changed from partner success to ego success. [All paired transitions](../results/pilot/fates.csv)

## Gate 2 and uncertainty

* **Successful or partial compensation.** None at the aggregate level. Isolated partner-to-ego switches coexist with losses. Every takeover interval has an upper endpoint below the planned +10 pp threshold. Other productive work fell much more than the 20% tolerance.
* **Unsuccessful compensation.** FCP2 serving supplies the clearest test with a substantial partner deficit, zero net offset, lower completion and lower reward. The other three comparisons also failed the behavioral criteria, with smaller initial deficits. Only FCP2 preparation met the team preservation margin.
* **Inconclusive distinctions.** SP1 minus FCP2 takeover changes were +0.85 pp [−0.88, 2.93] for preparation and −0.89 pp [−3.54, 1.34] for serving. The serving reward difference in changes favored SP1 by 1.25 [0.17, 2.42] and preparation team completion favored FCP2 by 4.06 pp [1.72, 6.36]. These secondary contrasts do not establish different takeover strategies. Rare events limit bootstrap resolution. The effect of actual takeover on score cannot be isolated by comparing self-selected winners.
* **Sensitivity.** Restricting descriptively to a different task type for the alternative leaves 92 preparation and 209 serving scenarios. Preparation takeover changed −1.09 pp for both, serving 0 for SP1 and +0.96 pp for FCP2. No meaningful compensation emerges.

[All contrasts, including sensitivity](../results/pilot/contrasts.csv) · [Gate checks](../results/gate2.json) · [All paired scenario rows](../results/pilot/scenarios.csv)
