# Do "adaptive" teammates adapt? — code

Everything runs on a laptop CPU with the released ZSC-Eval checkpoints. No released ego agent is retrained or changed.

## Setup

1. Conda env `zsceval` and `experiments/external/` (ZSC-Eval + policy pool) as in the main [README](../../README.md), section 10.
2. `gcc`. The C simulator compiles itself on first use.
3. `python verify_sim.py` — compares our simulator with ZSC-Eval's environment step by step (about 1 minute).

## Files

| File | What it does |
|---|---|
| `fastcook.c`, `sim.py` | Batched Overcooked and the frozen actors, about 10× faster than the original harness; the GRU memory is an explicit variable, so experiments can move it between games |
| `verify_sim.py` | 6,000 steps on 3 maps: observations, legal actions, rewards, events and network outputs are identical |
| `transplant.py` | **Memory transplant test.** Conditions `own`, `same`, `other`, `wipe`, `ghost` |
| `specialist.py`, `specmatrix.py` | **What is knowing the partner worth?** One specialist per partner against one generalist for all partners |
| `adaptive.py` | **Positive control.** An agent built to adapt (recognise the partner, then switch policy), put through the same transplant test |
| `switching.py` | The same agents with the team's S2 partners, which switch roles during the game like people do |
| `humans.py` | Clones of individual people from the 2019 human games |
| `probe.py` | Does the memory contain the partner's identity? |
| `payoff.py`, `headroom.py` | The same question with released policies only |
| `analyze.py` | All tables, with bootstrap confidence intervals over checkpoints and partners |
| `pipeline.sh` | Runs everything in order; finished pieces are skipped |

Results are in `results/` (one compressed file per job) and `results/tables/` (the numbers used in the report and the slides).
The hypotheses were fixed before the results: [PREREG.md](../../docs/claude/PREREG.md).

## A bug in the benchmark that we reproduce on purpose

In ZSC-Eval's environment, `OvercookedState.all_objects_by_type` merges two dictionaries with `update`. As a result, while any
player holds an object, all other objects of that type vanish from the observation. While someone carries a soup, the contents
of every pot are invisible. The released agents were trained this way, so our simulator does the same.
