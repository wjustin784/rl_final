# Partner validation | Both families passed Gate 1

On Coordination Ring, fixed clocks reduced executed subtasks across the full game and delayed completion beyond clock expiry. The cost spilled over to other work, especially when onion placement was constrained. These partners are useful for studying delays and congestion. Formal comparisons of compensation would require better separation of execution and access.

## What changed since Phase 4B

The [audit](../results/phase4b_audit.csv) tracks the first suppressed proposal per continuous carry in the old validation set. Of 155 affected onion carries, 153 retried a placement and 150 placed before putting the item down, 139 within five steps including the first block. The corresponding dish counts were 81 retries and 75 completions among 82, with seven censored. Five affected onions went to a counter. Across **all** old P1 partner onion drops, only 3/157 resulted in verified partner-to-ego completion. The old chain count includes unaffected carries. The successful retries explain why scoring failures per action overstated impairment.

The new clock attaches to the next slot of a particular pot or to its current ready soup. It runs in world time, even if the partner changes direction. Both policies still act every step. No probability was raised. [Plan and mechanics](../PLAN.md) and [tests](../tests/test_rule.py) specify the handling of retries and new instances.

## Development and freeze

Four generation seeds, two references and both seats produced 16 games per arm, 144 total. The table gives relative loss of completed partner tasks per game versus the same unmodified policy, with the fraction of other partner work retained in parentheses. No ego pilot data entered the choice.

| Task | Step diagnostic | 4 steps | 8 steps | 12 steps |
|---|---:|---:|---:|---:|
| Preparation A | 3.9% (116%) | 10.3% (91%) | 21.9% (71%) | **28.4% (68%)** |
| Serving B | 7.9% (90%) | 14.3% (86%) | 22.2% (77%) | **27.0% (81%)** |

Both 12-step clocks gave the largest losses above the 50% retention floor. The nominal lengths coincide. Neither the number of interventions nor the resulting difficulty was matched. [Development results](../results/development/summary.csv) · [Frozen selection](../results/selection.json)

## Independent validation

16 fresh shared seeds × FCP1 and bias4_final × both ego seats × five arms = 320 full games. Each arm has 64 games, including zeros. Pooled loss is one minus the ratio of summed event counts. Intervals resample the 16 seeds with all arms, references and seats together 10,000 times. The same C0 games appear in both task comparisons.

| Task and arm | Partner target / game | Relative loss [95% CI] | Other / game | Blocks / game | Team score |
|---|---:|---:|---:|---:|---:|
| A original | 9.88 | — | 4.25 | 0 | 111.25 |
| A step 0.4 | 9.38 | 5.1% [−1.7, 11.5] | 3.77 | 6.55 | 104.69 |
| A persistent | 6.92 | **29.9% [23.6, 35.4]** | 2.59 | 73.70 | 82.50 |
| B original | 4.25 | — | 9.88 | 0 | 111.25 |
| B step 0.6 | 3.53 | 16.9% [8.8, 25.0] | 8.88 | 4.94 | 95.63 |
| B persistent | 3.36 | **21.0% [13.1, 28.8]** | 8.34 | 31.22 | 89.69 |

The serving step baseline itself has a measurable deficit. Its 14-step reduction was only 4.8 pp. The persistent comparisons are against C0. Exposure differs substantially, so these results do not isolate persistence at constant cost.

### Completion and time

The first eligible opportunity in each uninterrupted partner carry starts a window, whether or not the policy tries immediately. The window follows the same pot slot or soup until first completion. Only starts with 24 remaining steps enter this table. Time includes the opening action. The capped mean assigns 25 to noncompletions, including cases completed by the ego. Direct rate instead counts all partner acquisitions, including retakes and terminal carries, with placement or soup pickup at either pot before a drop. The two rates answer different questions.

| Arm | Direct | Windows | By step 14 | By step 24 | Capped steps | Steps if successful | Drop | Switch pot |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A original | 74.9% | 602 | 86.5% | 87.9% | 4.42 | 1.58 | 0.7% | 12.3% |
| A step | 76.7% | 575 | 83.7% | 85.7% | 5.62 | 2.40 | 1.0% | 13.0% |
| A persistent | 67.8% | 481 | 55.5% | 69.9% | 17.11 | 13.70 | 8.5% | 11.9% |
| B original | 44.5% | 262 | 81.7% | 89.3% | 5.68 | 3.36 | 0% | 1.9% |
| B step | 38.4% | 225 | 76.9% | 80.0% | 7.78 | 3.48 | 0% | 1.8% |
| B persistent | 42.2% | 220 | 66.8% | 73.6% | 16.54 | 13.51 | 0.9% | 0.5% |

The persistent 14-step changes were −31.0 pp [−36.5, −25.7] and −14.9 pp [−20.5, −9.1]. At 24 steps they were −18.0 pp [−22.2, −13.7] and −15.7 pp [−21.6, −10.0]. No verified starting-item handoffs occurred in these windows. A drop or a different pot is a behavioral proxy, not evidence of intention. Fewer opportunities arise under constraint. These comparisons mix changes in supply, task choice and execution. [Intervals](../results/validation/windows_ci.csv) · [All windows](../results/validation/opportunities.csv)

### Gate decision and sensitivity

Both pooled losses exceeded 15% with positive lower bounds. Both 14-step drops exceeded 10 pp and both references lost throughput. FCP1 and bias4_final lost 32.0% and 25.8% on A, 17.8% and 27.2% on B. For ego seats 0 and 1 the losses were 30.7% and 29.1% on A, 13.4% and 29.2% on B. The B seat 0 interval [−0.8%, 24.3%] includes zero.

Other-task throughput retained was 61.0% on A and 84.5% on B. The prespecified floor was pooled. With FCP1 alone, A retained just 49.4%. Non-target direct success per acquisition changed from 44.5% to 44.9% for dishes under A and from 74.9% to 75.0% for onions under B. Lower supply and time spent waiting matter. All validation games had actual partner displacement, with mean 110–131 changed-position steps across the four persistent reference combinations. Every combination scored on average. This supports a partner deficit with continued activity, with considerable collateral loss.

[Gate checks](../results/gate1.json) · [Reference and seat results](../results/validation/summary.csv) · [Actual movement](../results/validation/activity.csv) · [Acquisition totals](../results/validation/totals.csv)
