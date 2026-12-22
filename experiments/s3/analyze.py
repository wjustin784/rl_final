"""Summarize B manipulation and matched-seed 2×2 effects."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PARTNER_SUMS = {
    "replaced_actions": "steps",
    "introduced_invalid": "replaced_actions",
    "introduced_suspected": "replaced_actions",
    "lost_partner_progress": "replaced_actions",
    "partner_invalid_interact": "partner_interact",
    "partner_suspected_errors": "partner_steps",
    "partner_repeats": "partner_repeat_pairs",
    "partner_collision_blocks": "partner_steps",
    "partner_cooking_wait_steps": "partner_steps",
    "partner_active_steps": "partner_steps",
    "partner_moved_steps": "partner_steps",
}
OUTCOMES = ["reward", "ego_onion_events", "ego_dish_events", "ego_pot_placements", "ego_soup_pickups",
            "ego_deliveries", "partner_pot_placements", "partner_deliveries", "ego_collision_block_rate",
            "partner_collision_block_rate", "ego_takeovers"]
TASKS = ["pot_placements", "soup_pickups", "deliveries"]


def paired_results(episodes):
    matching = ["layout", "ego", "seed", "ego_seat"]
    baseline = episodes[episodes.noise == 0].set_index(matching)
    fields = ["reward"] + [f"{role}_{t}" for role in ("ego", "partner") for t in TASKS]
    d = episodes.merge(
        baseline[fields].add_suffix("_baseline"), left_on=matching, right_index=True,
        validate="many_to_one",
    )
    if len(d) != len(episodes):
        raise ValueError("Each episode must have a baseline match for the same seed and seat")
    d["reward_drop"] = d["reward_baseline"] - d["reward"]
    d["reward_drop_fraction"] = d.reward_drop / d.reward_baseline.where(d.reward_baseline > 0)
    for field in fields[1:]:
        d[f"{field}_change"] = d[field] - d[f"{field}_baseline"]
    return d


def summarize_episodes(d, out):
    keys = ["layout", "ego", "noise"]
    reward = d.groupby(keys).agg(
        episodes=("reward", "size"), seeds=("seed", "nunique"), reward_mean=("reward", "mean"),
        reward_sd=("reward", "std"), reward_drop=("reward_drop", "mean"),
        reward_drop_fraction=("reward_drop_fraction", "mean"),
        team_scoring_episode_rate=("reward", lambda s: (s > 0).mean()),
        team_reward_min=("reward", "min"), team_reward_max=("reward", "max"),
    )
    allocation_fields = [
        f"{role}_{field}" for role in ("ego", "partner")
        for field in ("pot_placements", "soup_pickups", "deliveries", "onion_events", "dish_events", "onion_share",
                      "pause_steps", "action_interval_steps", "collision_block_rate", "cooking_wait_rate")
    ]
    reward.join(d.groupby(keys)[allocation_fields].mean()).to_csv(out / "ego_by_noise.csv")

    partner = []
    for k, block in d.groupby(keys):
        pooled = block.sum(numeric_only=True)
        metrics = {}
        for n, den in PARTNER_SUMS.items():
            metrics[n] = int(pooled[n])
            metrics[den] = int(pooled[den])
            metrics[n + "_rate"] = pooled[n] / pooled[den] if pooled[den] else np.nan
        partner.append(dict(
            **dict(zip(keys, k)), episodes=len(block), safe_fallbacks=int(pooled.safe_fallbacks),
            noise_eligible_steps=int(pooled.noise_eligible_steps),
            partner_scoring_episode_rate=(block.partner_deliveries > 0).mean(),
            partner_mean_deliveries=block.partner_deliveries.mean(),
            partner_mean_onion_event_share=block.partner_onion_share.mean(),
            partner_mean_onion_task_share=block.partner_task_onion_share.mean(),
            partner_mean_action_interval_steps=block.partner_action_interval_steps.mean(),
            partner_mean_pause_steps=block.partner_pause_steps.mean(), **metrics,
        ))
    pd.DataFrame(partner).to_csv(out / "partner_characteristics.csv", index=False)

    outcomes = []
    for k, block in d.groupby(keys):
        for task in TASKS:
            p = block[f"partner_{task}_change"]
            e = block[f"ego_{task}_change"]
            deficit = p < 0
            outcomes.append(dict(
                **dict(zip(keys, k)), task=task, episodes=len(block),
                partner_delta=p.mean(), ego_delta=e.mean(), partner_deficit_episodes=int(deficit.sum()),
                ego_gain_in_partner_deficit_episodes=int((deficit & (e > 0)).sum()),
                ego_mean_change_when_partner_deficit=e[deficit].mean(),
            ))
    pd.DataFrame(outcomes).to_csv(out / "allocation_changes.csv", index=False)

    counts = ["lost_partner_progress", "takeover_opportunities", "ego_takeovers", "partner_retries",
              "unresolved_losses", "superseded_losses", "right_censored_losses"]
    comp = d.groupby(keys)[counts].sum()
    eligible = comp.takeover_opportunities - comp.right_censored_losses
    comp["ego_takeover_rate"] = comp.ego_takeovers / eligible.where(eligible > 0)
    comp.to_csv(out / "takeovers.csv")
    return reward.reset_index()


def interaction(d, settings, out):
    controls = {v["control"]: k for k, v in settings["egos"].items()}
    positive_name, fixed_name = (controls.get(k) for k in ("candidate_positive", "fixed_negative"))
    if positive_name is None or fixed_name is None:
        return
    level = settings["interaction_noise"]
    primary = interaction_rows(d, settings, level, positive_name, fixed_name)
    pd.DataFrame(primary).to_csv(out / "interaction_2x2.csv", index=False)
    if "dual_role_comparison" in controls:
        secondary = []
        for rate in settings["noise_levels"]:
            if rate == 0:
                continue
            secondary.extend(interaction_rows(d, settings, rate, positive_name, controls["dual_role_comparison"]))
            if rate != level:
                secondary.extend(interaction_rows(d, settings, rate, positive_name, fixed_name))
        pd.DataFrame(secondary).to_csv(out / "sensitivity_2x2.csv", index=False)


def interaction_rows(d, settings, level, positive_name, comparison_name):
    names = [positive_name, comparison_name]
    selected = d[d.ego.isin(names) & d.noise.isin([0, level])]
    index = ["seed", "ego_seat"]
    expected = settings["seeds"] * len(settings["seats"])
    rng = np.random.default_rng(settings["bootstrap_seed"])
    resample = rng.integers(settings["seeds"], size=(settings["bootstrap_draws"], settings["seeds"]))
    rows = []
    for metric in OUTCOMES:
        cells = selected.pivot(index=index, columns=["ego", "noise"], values=metric)
        if len(cells) != expected or cells.shape[1] != 4 or not np.isfinite(cells).all().all():
            raise ValueError(f"Missing matched 2×2 cells for {metric}")
        positive = cells[names[0], level] - cells[names[0], 0]
        negative = cells[names[1], level] - cells[names[1], 0]
        contrasts = (positive - negative).groupby(level="seed").mean().to_numpy()
        lo, hi = np.quantile(contrasts[resample].mean(axis=1), [.025, .975])
        rows.append(dict(
            layout=d.layout.iloc[0], metric=metric, higher_noise=level,
            candidate_ego=names[0], comparison_ego=names[1],
            positive_baseline=cells[names[0], 0].mean(), positive_noise=cells[names[0], level].mean(),
            comparison_baseline=cells[names[1], 0].mean(), comparison_noise=cells[names[1], level].mean(),
            positive_delta=positive.mean(), comparison_delta=negative.mean(),
            difference_in_differences=contrasts.mean(), seed_cluster_ci_lo=lo, seed_cluster_ci_hi=hi,
            seeds=len(contrasts), seed_seat_pairs=len(cells),
        ))
    return rows


def plot_pilot(scores, out):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    for ego, g in scores.groupby("ego"):
        x = g.noise * 100
        axs[0].plot(x, g.reward_mean, ".-", label=ego)
        axs[1].plot(x, g.reward_drop, ".-", label=ego)
    axs[1].axhline(0, c="#777", lw=.8)
    for a, name in zip(axs, ["Mean team reward", "Mean paired reward drop"]):
        a.set(xlabel="Configured action noise (%)", ylabel=name, xticks=sorted(scores.noise.unique() * 100))
        a.grid(axis="y", alpha=.25)
    axs[0].legend()
    fig.savefig(out / "pilot_rewards.png", dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    args = p.parse_args()
    settings = json.loads((args.run_dir / "config.json").read_text())
    episodes = pd.read_csv(args.run_dir / "episodes.csv")
    d = paired_results(episodes)
    d.to_csv(args.run_dir / "matched_episodes.csv", index=False)
    scores = summarize_episodes(d, args.run_dir)
    interaction(d, settings, args.run_dir)
    plot_pilot(scores, args.run_dir)
    print(scores[["ego", "noise", "episodes", "reward_mean", "reward_drop"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
