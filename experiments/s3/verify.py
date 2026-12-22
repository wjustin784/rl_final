"""Audit primitive-action logs against episode summaries and optional baseline replication."""
import argparse
import gzip
import json
from pathlib import Path

import pandas as pd


def check_episode(group, lines):
    n = group.steps
    mismatches = set()
    counts = dict(replaced_actions=0, introduced_invalid=0, introduced_suspected=0, lost_partner_progress=0,
                  ego_deliveries=0, partner_deliveries=0, reward=0)
    closure = None
    partner = 1 - group.ego_seat
    for t in range(n):
        line = next(lines)
        entry = json.loads(line)
        src, dst = entry["intended_joint_action"], entry["executed_joint_action"]
        transition = entry["state"], entry["next_state"]
        if entry["seed"] != group.seed or entry["step"] != t or entry["ego_seat"] != group.ego_seat:
            mismatches.add("episode key/order")
        if (closure is not None and closure != transition[0]) or any(
            s["timestep"] != t + j for j, s in enumerate(transition)
        ):
            mismatches.add("state continuity")
        closure = transition[1]
        changed = src[partner] != dst[partner]
        if src[group.ego_seat] != dst[group.ego_seat] or changed != entry["changed"]:
            mismatches.add("intervention applied outside partner action")
        if changed and (group.noise == 0 or not entry["eligible"] or entry["partner_safe_fallback"]):
            mismatches.add("replacement at an ineligible step")
        invalid = changed and dst[partner] == "interact" and entry["interaction"][partner] != "effective"
        if invalid != entry["introduced_invalid"]:
            mismatches.add("invalid interaction")
        cf_event = entry["partner_counterfactual_event"]
        loss = cf_event in ("PLACEMENT_IN_POT", "SOUP_PICKUP", "delivery") and cf_event != entry["events"][partner]
        if bool(entry["partner_lost_progress"]) != loss:
            mismatches.add("counterfactual progress")
        counts["replaced_actions"] += changed
        counts["introduced_invalid"] += invalid
        counts["introduced_suspected"] += entry["introduced_suspected"]
        counts["lost_partner_progress"] += loss
        counts["ego_deliveries"] += entry["events"][group.ego_seat] == "delivery"
        counts["partner_deliveries"] += entry["events"][partner] == "delivery"
        counts["reward"] += entry["sparse_reward"]
    mismatches.update(k for k, v in counts.items() if v != getattr(group, k))
    if mismatches:
        raise ValueError(f"{group.trace}, seed {group.seed}: {sorted(mismatches)}")


def verify(path, against):
    rows = pd.read_csv(path / "episodes.csv")
    settings = json.loads((path / "config.json").read_text())
    uniqueness = ["layout", "ego", "noise", "ego_seat", "seed"]
    expected = len(settings["egos"]) * len(settings["noise_levels"]) * len(settings["seats"]) * settings["seeds"]
    if len(rows) != expected or rows.duplicated(uniqueness).any():
        raise ValueError("Missing or duplicated episode cells")
    for trace, d in rows.groupby("trace"):
        with gzip.open(path / trace, "rt") as f:
            for episode in d.sort_values("seed").itertuples():
                check_episode(episode, f)
            if next(f, None) is not None:
                raise ValueError(f"Unexpected trailing rows in {trace}")

    result = dict(episodes=len(rows), trace_files=rows.trace.nunique(), verified_steps=int(rows.steps.sum()))
    if against is not None:
        other = pd.read_csv(against / "episodes.csv")
        keys = [k for k in uniqueness if k != "noise"]
        matched = rows[rows.noise == 0].merge(other[other.noise == 0], on=keys,
                                            validate="one_to_one", suffixes=("", "_other"))
        if matched.empty:
            raise ValueError("No matching baselines")
        pairs = matched[["trace", "trace_other"]].drop_duplicates()
        # Matching runs used identical seed ranges. Optional comparisons of a
        # subset still audit the matched seeds rather than the whole file.
        for left, right in pairs.itertuples(index=False, name=None):
            seeds = set(matched.loc[matched.trace == left, "seed"])
            with gzip.open(path / left, "rt") as a, gzip.open(against / right, "rt") as b:
                actual = [x for x in a if json.loads(x)["seed"] in seeds]
                reference = [x for x in b if json.loads(x)["seed"] in seeds]
            # The two models define eligibility differently at p=0.
            for x, y in zip(actual, reference):
                xa, ya = json.loads(x), json.loads(y)
                xa.pop("eligible")
                ya.pop("eligible")
                if xa != ya:
                    raise ValueError(f"Baseline trace mismatch in {left} against {right}")
            if len(actual) != len(reference):
                raise ValueError(f"Baseline trace length mismatch in {left} against {right}")
        result["replicated_baseline_episodes"] = len(matched)
    (path / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--against", type=Path)
    a = p.parse_args()
    verify(a.run_dir, a.against)


if __name__ == "__main__":
    main()
