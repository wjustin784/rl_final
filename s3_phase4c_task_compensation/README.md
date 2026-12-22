# S3 Phase 4C · Task-specific capability compensation

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


**Gate 1 passed. Gate 2 failed. Revise before formal S3 use.**

[Summary](reports/summary.md) · [Evidence matrix](reports/evidence_matrix.md) · [Partner validation](reports/partner_validation.md) · [Ego compensation](reports/ego_compensation.md) · [Plan](PLAN.md)

This archive contains 144 development games, 320 independent validation games, 48 natural scenario sources, 2,768 paired-branch trajectories, all analysis inputs and the code to regenerate them. No training, reward changes or reserved Phase 4B confirmation. Optional D was omitted. All scripts use Python assertions for integrity checks. Leave optimization disabled.

## Offline recomputation

Extract the archive and work inside this directory. Verify the shipped package before writing any outputs. A clean Python 3.10 environment with the following dependencies is sufficient for tests, numerical reports and the figure. Markdown reports are authored interpretations of the tables.

```bash
sha256sum --quiet -c manifests/files.sha256
python -m pip install numpy==1.26.4 pandas==2.2.3 orjson==3.13.0 matplotlib==3.10.9
bash recompute.sh
sha256sum --quiet -c manifests/outcomes.sha256
```

With this repository's installed environment use the following from the repository root.

```bash
source s3_phase4c_task_compensation/env.sh
S3_PYTHON="$py" bash "$C/recompute.sh"
```

## Native generation

Use the original directory name under the project root, alongside `experiments`, `s3_phase2_existing_partners`, `s3_phase3_ego_diagnostic` and `s3_phase4b_controlled_capability`. Keep the external ZSC-Eval checkout, policy pool and dependencies from the project, including the Phase 3 actors and Phase 4B validation data. Weights are external to this archive. [Inventory](manifests/checkpoint_inventory.csv) gives source, local paths, revisions and SHA-256 hashes inherited from 4B. The inventory script checks all 23 available actor/config pairs. Tested with Python 3.10.22, Torch 2.14.1+cu130 on CPU, Gym 0.22.0, SciPy 1.15.3, ZSC-Eval f940869afc42b688332a385892d8dbb57a190f95. Gym prints its upstream maintenance warning.

```bash
bash s3_phase4c_task_compensation/run_all.sh
(cd s3_phase4c_task_compensation && sha256sum --quiet -c manifests/outcomes.sha256)
```

The default interpreter is `~/miniconda3/envs/rl_assignment_3/bin/python`. Override with S3_PYTHON. WORKERS defaults to 6. Reference and source games resume if present. Pilot forks regenerate. For a fresh run, unpack a separate copy without the data and results files, keeping empty results and reports directories. Native replay alone is available after sourcing env.sh with `"$py" "$C/scripts/replay.py" development validation source pilot`. Frozen manifests check parameters before validation and exact scenarios before pilot. The scripts reproduce this fixed study and will halt on changed selections. Use a new experiment directory and new seeds for design changes.

## Data guide

* [Settings](configs/study.json) and [streams](manifests/seeds.csv) give all generation seeds. The NumPy step stream is only relevant to step diagnostics. Bootstrap seed 94000 is separate. The 4B reserved range 84000–84024 is unused.
* Each gzip file contains JSON `[metadata, steps, final_state]`. A step is `[pre_state, native_masks, partner_proposal, executed_actions, events, sparse_team_reward]`. Actions and events are indexed by physical seat. Actions 0–5 mean north, south, east, west, stay, interact. Original ego proposal equals execution. A/B/D mean placing onion, collecting ready soup, delivering soup. A take or put is a separate object transfer. Episode metadata is `[stage, seed, agent, ego_seat, condition, target, duration, step_probability]`. Pilot metadata gives the [source and scenario](manifests/scenarios.json), policy and arm. Witness actions are in ego, partner order. Batch zero is the first soup in a pot. Level 0–2 identifies the next placement, 3 denotes cooking and 4 denotes ready. Source step is zero-based.
* [Development](results/development/summary.csv) and [validation](results/validation/summary.csv) have episode metrics, first-opportunity rows and summaries. In episode columns P, E and T denote partner, ego and team. `moves` counts directional actions including turns. `moved` in [activity](results/validation/activity.csv) counts actual displacements. A block counts a suppressed proposal, regardless of how many clock steps remain.
* [Pilot rows](results/pilot/scenarios.csv) use one row per scenario, ego and arm. `partner`, `ego` and `unresolved` partition the outcomes. All times include the first action and assign 25 for a miss. `drop` tracks counter placement of the partner's initial item before resolution. `switch` tracks using it at the other pot. `transfer` tracks teammate uptake and `handoff` requires that item to complete the focal task. `eta` and `alt_eta` are lengths of feasible paths with a cooperative partner. `access_held` measures uninterrupted occupancy over the first 12 transitions. [By source](results/pilot/by_source.csv) and [by seat](results/pilot/by_seat.csv) show descriptive means.
* [Contrasts](results/pilot/contrasts.csv) use scenario-weighted paired differences. Probabilities are fractions. For `other_relative`, change is the ratio of mean event counts minus one. In `sp1-fcp2` rows baseline and treated columns contain the FCP2 and SP1 changes respectively. The `different` subset is a secondary check using only alternative tasks of another type.
* [Replay](results/replay.json) verifies pre/post states, masks, original MDP transition, intervention, item events and sparse score. [Fork checks](results/fork_checks.json) count observation-prefix reconstructions and natural FCP1 continuation matches. The offline scripts do not load the native simulator.

## Script map

| Stage | Entry points under scripts/ |
|---|---|
| Audit | inventory.py, audit_4b.py |
| Constraint and games | mechanics.py, run.py |
| Development and Gate 1 | metrics.py, analyze.py |
| Extraction and path verification | scenarios.py, extract.py |
| Branch generation and Gate 2 | pilot.py, compensation.py |
| Secondary checks and plot | diagnostics.py, sensitivity.py, figure.py |
| Native trajectory validation | replay.py |

## Verification performed

A clean run of run_all.sh in a separate directory started without any Phase 4C trajectory or result files. It regenerated all 3,280 trajectory files, all 23 result files, the seeds and scenario manifests, and the figure byte-for-byte. Five unit tests passed. The simulator replay checked 271,232 transitions. The regeneration used the same machine and external dependencies. This is a reproducibility check on the same seeds, with no increase to the statistical sample.
