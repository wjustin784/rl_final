# AGENTS.md — rules for coding agents (Codex etc.)

Read `README.md` first. It explains the project, the terminology, the current state, and the file map.

**Source of truth for specs:** the team's Notion page "RL Final Project Spec":
https://app.notion.com/p/RL-FInal-Project-Spec-4355383f6c798030a9e4ec2991048b8c

- Read it through the Notion MCP before starting a task.
- If Notion and this repo disagree, follow Notion.
- This repo reflects the state at the 2026-12-14 handoff.

## Project in one paragraph
This is NTU RL Fall 2026, Group 15. It is an evaluation audit of Overcooked zero-shot coordination (ZSC) and ad-hoc teamwork (AHT) methods.

- **Ego agents (受測 AI):** ZSC-Eval pretrained checkpoints. There are 6 methods (SP, E3T, FCP, MEP, HSP, COLE), seeds 1–5, on 3 layouts (random1, random3, unident_s).
- **Question:** do method rankings change with how the "unseen partner" is defined?
- **Current focus:** a human-like non-stationary partner, the bias-switching partner. It is validated against Carroll et al. 2019 human data, using a split-half noise ceiling.
- **Deadlines:** final presentation 2026-12-24; report and code 2026-12-30.

## Hard rules
1. **Never modify `experiments/external/ZSC-Eval/`.** Wrap behaviour in `experiments/harness.py` instead.
2. **No 6-method ranking runs until the partner passes validation** (TA requirement). Partner-likeness runs are fine. In those runs the ego agents serve only as 陪玩 AI and their scores are not compared.
3. **Calibration and validation stay separate.**
   - Tune partner parameters only on SR (switch rate), with ego seeds 1–2.
   - Validate on SI, dwell, react, sw_same, sw_diff and soups, with ego seeds 3–4.
   - Never tune on a validation metric.
4. **SI, SR and similar metrics are evaluation-only.** Never use them as a training signal.
5. **No retraining of ego agents.** Compute is limited. Pilot every new experiment small (few episodes) before scaling.
6. **Fairness:** bias-switching partner members come from R only. ZSC-Eval excludes R from HSP training (`zsceval/utils/bias_agent_vars.py`).
7. **Security:** never load downloaded pickle files.
   - Use the human data only from `experiments/data/hh2019.csv.gz` (or the CSV).
   - Do not commit `*.pkl` or `*.pickle`.
8. **Results are append-only and resumable.**
   - Do not overwrite existing `experiments/results/*.csv`. Write new files with a new name.
   - Analysis outputs go under `experiments/results/analysis/`.
9. **Withdrawn claims, do not reuse:**
   - "humans are not reactive": react, sw_same and sw_diff cannot tell who reacts to whom, so they are descriptive only;
   - decoding bias-reward weights from ZSC-Eval scripts: ρ≈0 with behaviour.
10. **Language:** team documents are in Traditional Chinese with English technical terms.

## Environment
- Conda env `zsceval`, Python 3.9. Run everything from `experiments/`.
- `experiments/external/` (ZSC-Eval and policy_pool) is not in git. See README §9.

## Key entry points
- `harness.py`
  - `run_pair(layout, ego, partner, ego_pos, n_episodes, trace=, log=)`
  - `BiasSwitchPolicy`
  - `load_partner_net(spec)`, where spec can be `dict(switch=[...], hazard=h)`
- `partner_likeness.py`: experiment stages B / C / V. Resumable CSV.
- `likeness_analyze.py`: `python likeness_analyze.py B H C V`
- `human_likeness.py`: human metrics and the noise ceiling.
- `run.py` + `analyze.py`: ranking experiments (Kendall τ, bootstrap CI). Use only after the partner passes validation.
