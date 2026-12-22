# Do "adaptive" teammates adapt? — code

Everything runs on a laptop CPU with the released ZSC-Eval checkpoints. No released ego agent is retrained or changed.
Report: [docs/claude/REPORT.md](../../docs/claude/REPORT.md) · hypotheses and logged changes: [PREREG.md](PREREG.md) · slides: [slides_claude/](../../slides_claude)

## Setup

1. Conda env `zsceval` and `experiments/external/` (ZSC-Eval + policy pool) as in the main [README](../../README.md), section 10.
2. `gcc`. The C simulator compiles itself on first use.
3. `python humans.py` once, to train the clones of individual people (about 2 minutes; the result is too large for git).
4. `python verify_sim.py` compares our simulator with ZSC-Eval's environment step by step (about 1 minute).
5. `./pipeline.sh` runs every experiment. Finished pieces are skipped, so it can be restarted at any time.

## Files

| File | What it does |
|---|---|
| `fastcook.c`, `sim.py` | Batched Overcooked and the frozen actors, about 10× faster than the original harness. The GRU memory is an explicit variable, so experiments can move it between games |
| `verify_sim.py` | 6,000 steps on 3 maps: observations, legal actions, rewards, events and network outputs are identical |
| `transplant.py` | **Memory transplant test.** Conditions `own`, `same`, `other`, `wipe`, `ghost`; with `--out results/late` the donor's memory is 20 to 80 steps old |
| `specialist.py`, `specmatrix.py` | One specialist per partner (PPO), a PPO generalist, and everyone with everyone |
| `distill.py` | **All specialists merged into one network.** `w0`: no memory at all, the strongest single policy. `w400`: same architecture as the released agents, with memory, "trained to adapt" |
| `adaptive.py` | **Built to adapt.** Recognise the partner, then switch to its specialist |
| `people.py`, `humans.py` | The same question with clones of individual people from the 2019 human games |
| `tracks.py` | **Two tracks.** Ranking of released agents on the partners with the lowest and the highest value of knowing them |
| `switching.py` | The same agents with the team's S2 partners, which switch roles during the game; also what knowing these partners is worth |
| `change.py` | The partner changes once: what does the memory of the previous partner cost? |
| `stale.py` | Loss with switching partners, with memory kept and erased. Supporting evidence only, see the report |
| `minimal.py` | A minimal game with known answers: one knob, and what our two numbers do |
| `probe.py` | Does the memory contain the partner's identity? |
| `behaviour.py` | Who does what with each partner |
| `payoff.py`, `headroom.py`, `quick.py`, `selfplay.py` | First screening with released policies only |
| `analyze.py` | All tables, with bootstrap confidence intervals over checkpoints and partners. `make.sh` calls everything after the experiments |
| `mid.py` | Finding 4 again with 30 new partners (the half-trained versions). Prediction written down first |
| `longer.py` | Are the specialists strong enough? Map random1 again with twice the training |
| `frame.py` | Pictures of game moments |
| `report_text.md`, `report.py` | The complete document: hand-written chapters with placeholders, and the program that fills in every number |
| `figures.py`, `paper_numbers.py` | Figures, and the numbers of the paper. Everything is written from `results/tables/` |

Results are in `results/` (one compressed file per job) and `results/tables/`.

## A bug in the benchmark that we reproduce on purpose

In ZSC-Eval's environment, `OvercookedState.all_objects_by_type` merges two dictionaries with `update`. As a result, while any
player holds an object, all other objects of that type vanish from the observation. While someone carries a soup, the contents
of every pot are invisible. The released agents were trained this way, so our simulator does the same.
