"""Analyze the official Carroll 2019 cleaned DataFrame before interact insertion."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import shlex
import socket
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.human_roles import LAYOUT_MAP, ROOT as S2_ROOT, held, human_events
from .metrics import ACTIONS, INTERACT, STAY, derived_metrics, player_metrics, target, terrain, transition

DEFAULT_SOURCE = S2_ROOT / "external/human_data/2019_hh_trials_all.pickle"
METRICS = {
    "invalid_interaction_rate": ("B", "Invalid interactions / interactions"),
    "suspected_error_rate": ("B", "Suspected errors / steps"),
    "repeated_error_rate": ("B", "Same-type repeats / eligible error pairs"),
    "prep_cycle_steps": ("A1", "Onion pickup to pot (steps)"),
    "delivery_cycle_steps": ("A1", "Soup pickup to serving (steps)"),
    "action_interval_steps": ("A2", "Non-STAY action interval (steps)"),
    "pause_steps": ("A2", "Interior STAY run (steps)"),
    "pot_placements_per_100_steps": ("A1/A2", "Pot placements / 100 steps"),
    "deliveries_per_100_steps": ("A1/A2", "Deliveries / 100 steps"),
    "onion_share": ("Control", "Onion-side share of task events"),
    "collision_block_rate": ("Control", "Collision-blocked moves / steps"),
    "cooking_wait_rate": ("Control", "Pot-facing dish STAY / steps"),
    "active_rate": ("Control", "Non-STAY / steps"),
}


def action_pair(value):
    values = json.loads(value.replace("'", '"')) if isinstance(value, str) else value
    result = tuple(a.lower() if isinstance(a, str) else tuple(a) for a in values)
    if len(result) != 2 or any(a not in ACTIONS for a in result):
        raise ValueError(f"Unknown joint action {value!r}")
    return result


def is_virtual(before, after, actions, grid):
    """Fingerprint of upstream insert_cooking_interact on a duplicate recorded step."""
    if set(actions) - {STAY, INTERACT} or INTERACT not in actions or before["players"] != after["players"]:
        return False
    idle = {tuple(o["position"]) for o in before["objects"]
            if o["name"] == "soup" and o.get("_cooking_tick") == -1}
    started = {tuple(o["position"]) for o in after["objects"]
               if o["name"] == "soup" and o.get("_cooking_tick") == 1}
    starters = {i for i, p in enumerate(before["players"])
                if (pos := target(p)) in idle & started and terrain(grid, pos) == "P"}
    return starters == {i for i, a in enumerate(actions) if a == INTERACT}


def read_trials(path):
    if path.suffix in (".pickle", ".pkl"):
        d = pd.read_pickle(path)
        if not isinstance(d, pd.DataFrame):
            raise ValueError("Use the cleaned trial DataFrame with original actions and trial metadata")
        return d
    return pd.read_csv(path)


def audit_mirror(frame, comparison):
    other = read_trials(comparison)
    keys = ["trial_id", "cur_gameloop"]
    if frame.duplicated(keys).any() or other.duplicated(keys).any():
        return {"unique_source_keys": False, "path": str(comparison)}
    left = frame.set_index(keys).sort_index()
    right = other.set_index(keys).sort_index()
    fields = ["layout", "layout_name", "state", "joint_action", "reward", "score",
              "time_elapsed", "time_left", "player_0_id", "player_1_id",
              "player_0_is_human", "player_1_is_human"]
    common = left.index.intersection(right.index)
    mismatches = {}
    for field in fields:
        a, b = left.loc[common, field], right.loc[common, field]
        if field in ("time_elapsed", "time_left"):
            count = (~np.isclose(a, b, rtol=0, atol=1e-9, equal_nan=True)).sum()
        else:
            count = (~a.eq(b)).sum()
        mismatches[field] = int(count)
    return dict(path=str(comparison), rows=len(other), matching_keys=len(common), field_mismatches=mismatches)


def analyze_trial(d, repeat_window):
    grid = [r.replace("1", " ").replace("2", " ") for r in ast.literal_eval(d["layout"].iloc[0])]
    d = d.copy()
    states = [json.loads(s) for s in d["state"]]
    actions = [action_pair(a) for a in d["joint_action"]]
    ticks = list(d.cur_gameloop.astype(int))
    elapsed = list(d.time_elapsed)
    removed = set()
    for j in range(len(d) - 1):
        if ticks[j] == ticks[j + 1] and is_virtual(states[j], states[j + 1], actions[j], grid):
            removed.add(j)
    if removed:
        keep = [j for j in range(len(d)) if j not in removed]
        d = d.iloc[keep]
        ticks, states, actions, elapsed = ([array[j] for j in keep] for array in (ticks, states, actions, elapsed))
    if len(ticks) != len(set(ticks)):
        raise ValueError(f"Unidentified duplicate gameloop in trial {d.trial_id.iloc[0]}")

    # S2 emits state-pair events at the index of the second state.
    event_at = {(t - 1, i): e for t, i, e in human_events(d, grid)}
    rows, events, context = [[], []], [{}, {}], Counter()
    valid = 0
    changed_align = Counter()
    adjacent_seconds = []
    for t in range(len(d) - 1):
        if ticks[t + 1] != ticks[t] + 1:
            continue
        valid += 1
        adjacent_seconds.append(elapsed[t + 1] - elapsed[t])
        for i in (0, 1):
            if held(states[t]["players"][i]) != held(states[t + 1]["players"][i]):
                changed_align["held_changes"] += 1
                changed_align["on_action_row"] += actions[t][i] == INTERACT
                changed_align["on_next_row"] += actions[t + 1][i] == INTERACT
        ts = transition(states[t], states[t + 1], actions[t], grid, legacy_cook_time=20)
        for i, s in enumerate(ts):
            e = event_at.get((t, i))
            if e and actions[t][i] == INTERACT:
                events[i][ticks[t]] = e
            s.update(t=ticks[t], action=actions[t][i],
                     held_changed=held(states[t]["players"][i]) != held(states[t + 1]["players"][i]))
            rows[i].append(s)
            if s["interaction"]:
                context[(i, s["tile"], s["held"] or "empty", s["interaction"])] += 1
    result = [player_metrics(rows[i], events[i], repeat_window) for i in (0, 1)]
    deliveries = sum(m["deliveries"] for m in result)
    # Two simultaneous deliveries may share a row. Only compare rewards for
    # logged transitions, since the last row has no following state.
    rewards = [r for t, r in enumerate(d.reward.iloc[:-1]) if ticks[t + 1] == ticks[t] + 1]
    reward_servings = sum(rewards) / 5
    return result, context, dict(
        rows=len(d), valid_transitions=valid, removed_virtual_rows=len(removed),
        last_row_interacts=actions[-1].count(INTERACT), gaps=len(d) - 1 - valid,
        first_gameloop=ticks[0], last_gameloop=ticks[-1], last_elapsed_seconds=elapsed[-1],
        median_seconds_per_step=float(np.median(adjacent_seconds)) if adjacent_seconds else None,
        internal_state_timestep_values=len({s.get("timestep") for s in states}),
        delivery_events=deliveries, scoring_steps=int((d.reward > 0).sum()),
        reward_servings_with_poststate=reward_servings, last_row_reward=float(d.reward.iloc[-1]),
        score_matches=bool(deliveries == reward_servings), **{k: int(v) for k, v in changed_align.items()},
    )


def summarize(players, pairs, out):
    records = []
    fig, axes = plt.subplots(5, 3, figsize=(14, 16), layout="constrained")
    layouts = sorted(players.layout.unique())
    for ax, (metric, (category, label)) in zip(axes.flat, METRICS.items()):
        values = []
        for layout in layouts:
            d = players[players.layout == layout].dropna(subset=[metric])
            p = pairs[pairs.layout == layout][f"{metric}_gap"].dropna()
            values.append(d[metric])
            records.append(dict(
                layout=layout, category=category, metric=metric,
                valid_players=len(d), total_players=int((players.layout == layout).sum()),
                valid_dyads=len(p), median=d[metric].median(), q25=d[metric].quantile(.25),
                q75=d[metric].quantile(.75), median_abs_within_dyad_gap=p.abs().median(),
            ))
        ax.boxplot(values, tick_labels=[f"{name}\nn={len(v)}" for name, v in zip(layouts, values)])
        ax.set_title(f"{category} | {label}", fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=24)
        ax.grid(axis="y", alpha=.25)
    for ax in list(axes.flat)[len(METRICS):]:
        ax.set_visible(False)
    fig.savefig(out / "distributions.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(records).to_csv(out / "distribution_summary.csv", index=False)


def run(args):
    frame = read_trials(args.input)
    required = {"trial_id", "layout", "layout_name", "cur_gameloop", "joint_action", "state", "reward",
                "time_elapsed", "player_0_id", "player_1_id", "player_0_is_human", "player_1_is_human"}
    if missing := required - set(frame):
        raise ValueError(f"Missing trial metadata: {sorted(missing)}")
    data = frame[frame.player_0_is_human.eq(True) & frame.player_1_is_human.eq(True)]
    trial_groups = data.groupby(["layout_name", "trial_id"], sort=True)
    metrics, diagnostic, contexts = [], [], []
    for (layout, trial), d in trial_groups:
        if args.max_trials is not None and len(diagnostic) >= args.max_trials:
            break
        d = d.sort_values("cur_gameloop", kind="stable")
        ids = [d[f"player_{i}_id"].iloc[0] for i in (0, 1)]
        dyad = "|".join(sorted(map(str, ids)))
        m, c, audit = analyze_trial(d, args.repeat_window)
        info = dict(layout=layout, s2_layout=LAYOUT_MAP.get(layout, ""), trial_id=trial, dyad=dyad)
        diagnostic.append({**info, **audit})
        metrics.extend({**info, "seat": i, "player_id": ids[i], **m[i], **derived_metrics(m[i])} for i in (0, 1))
        contexts.extend({**info, "player_id": ids[i], "tile": tile, "held": item,
                         "interaction": kind, "count": count} for (i, tile, item, kind), count in c.items())
    if not metrics:
        raise ValueError("No human-human trials selected")
    trial_players = pd.DataFrame(metrics)
    identifiers = ["layout", "s2_layout", "player_id"]
    counts = [k for k in metrics[0] if k not in (*identifiers, "trial_id", "dyad", "seat", *METRICS)]
    grouped = trial_players.groupby(identifiers, dropna=False)
    players = grouped[counts].sum().reset_index()
    players["trials"] = grouped.size().to_numpy()
    players["dyads"] = grouped.dyad.nunique().to_numpy()
    players = players.assign(**derived_metrics_frame(players))
    # Align seats by player identity before collapsing repeat trials within dyad and layout.
    paired = trial_players.pivot(index=["layout", "dyad", "trial_id"], columns="seat", values=list(METRICS))
    first_is_lower = trial_players[trial_players.seat == 0].set_index(
        ["layout", "dyad", "trial_id"]).player_id.astype(str)
    sign = pd.Series([1 if str(p) == idx[1].split("|")[0] else -1 for idx, p in first_is_lower.items()],
                     index=first_is_lower.index)
    gaps = pd.DataFrame({f"{m}_gap": (paired[m][0] - paired[m][1]) * sign for m in METRICS})
    pairs = gaps.groupby(level=["layout", "dyad"]).mean().reset_index()
    d = pd.DataFrame(diagnostic)
    args.out.mkdir(parents=True, exist_ok=False)
    d.to_csv(args.out / "trial_audit.csv", index=False)
    trial_players.to_csv(args.out / "trial_player_metrics.csv", index=False)
    players.to_csv(args.out / "player_map_metrics.csv", index=False)
    pairs.to_csv(args.out / "within_dyad_gaps.csv", index=False)
    pd.DataFrame(contexts).to_csv(args.out / "interaction_context.csv", index=False)
    summarize(players, pairs, args.out)
    audit = dict(
        host=socket.gethostname(), python=sys.executable, command=shlex.join([sys.executable, "-m", __spec__.name, *sys.argv[1:]]),
        path=str(args.input), sha256=sha256_file(args.input),
        fields={str(k): str(v) for k, v in frame.dtypes.items()},
        source_rows=len(frame), rows_analyzed=int(d.rows.sum()), human_human_rows=len(data),
        trials=len(d), players=players.player_id.nunique(), dyads=d.dyad.nunique(),
        removed_virtual_rows=int(d.removed_virtual_rows.sum()), valid_transitions=int(d.valid_transitions.sum()),
        held_changes={k: int(d[k].sum()) for k in ("held_changes", "on_action_row", "on_next_row")},
        score_agreement_trials=int(d.score_matches.sum()), repeat_window_steps=args.repeat_window,
        mirror=audit_mirror(frame, args.compare) if args.compare else None,
    )
    (args.out / "availability.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({k: audit[k] for k in ("trials", "players", "dyads", "valid_transitions", "held_changes",
                                           "removed_virtual_rows", "score_agreement_trials")}, indent=2))


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derived_metrics_frame(d):
    return pd.DataFrame([derived_metrics(c) for c in d.to_dict("records")], index=d.index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--compare", type=Path, help="Optional S2 CSV mirror for field-by-field audit")
    p.add_argument("--repeat-window", type=int, default=10)
    p.add_argument("--max-trials", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.repeat_window < 1 or (a.max_trials is not None and a.max_trials < 1):
        p.error("repeat window and max trials must be positive")
    run(a)


if __name__ == "__main__":
    main()
