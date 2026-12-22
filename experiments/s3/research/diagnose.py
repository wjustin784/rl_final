"""Reconstruct the original B opportunities and test whether intervention was feasible."""
import argparse
import ast
import json
from pathlib import Path

import pandas as pd

from ..metrics import PROGRESS, held, target
from .observations import read_trace
from .routes import OUTCOMES, eta_to_task


def review_loss(fs, f, match, seat, grid, window, reason):
    event = f.lost
    stage = next(k for k, v in OUTCOMES.items() if v == event)
    dest = target(f.state["players"][1-seat])
    observed_delay = match - f.step
    exact_eta = eta_to_task(grid, f.next_state, seat, stage, dest)
    functional_eta = eta_to_task(grid, f.next_state, seat, stage)
    avail = fs[f.step + 1:match]
    forward = fs[f.step + 1:f.step + window + 1]
    holding = held(f.next_state["players"][seat])
    return dict(
        step=f.step, event=event, goal=dest, status=reason, delay=observed_delay, ego_cargo=holding,
        exact_eta=exact_eta, functional_eta=functional_eta, before_retry_exact=exact_eta is not None and exact_eta < observed_delay,
        before_retry_functional=functional_eta is not None and functional_eta < observed_delay,
        other_critical_cargo=holding is not None and holding != {"prep":"onion", "plate":"dish", "serve":"soup"}[stage],
        different_target_before_retry=any(g.events[seat] == event and target(g.state["players"][seat]) != dest for g in avail),
        other_progress_before_retry=any(g.events[seat] in PROGRESS - {event} for g in avail),
        different_target_within_window=any(g.events[seat] == event and target(g.state["players"][seat]) != dest for g in forward),
        other_progress_within_window=any(g.events[seat] in PROGRESS - {event} for g in forward),
    )


def diagnose(fs, seat, grid, window):
    pending = {}
    for f in fs:
        t = f.step
        for key, start in list(pending.items()):
            if t - start.step > window:
                del pending[key]
                yield review_loss(fs, start, t, seat, grid, window, "unresolved")
        actual = [
            (e, target(f.state["players"][i])) if e in PROGRESS else None for i, e in enumerate(f.events)
        ]
        for i, key in enumerate(actual):
            if key in pending:
                yield review_loss(fs, pending.pop(key), t, seat, grid, window,
                                  "ego" if i == seat else "partner_retry")
        if f.lost:
            key = f.lost, target(f.state["players"][1-seat])
            if key not in actual:
                pending.setdefault(key, f)
    for start in pending.values():
        yield review_loss(fs, start, fs[-1].step + 1, seat, grid, window,
                          "unresolved" if fs[-1].step - start.step >= window else "right_censored")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("followup", type=Path)
    p.add_argument("--grid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    parsed = ast.literal_eval(args.grid.read_text())
    grid = tuple("".join(" " if c.isnumeric() else c for c in r.strip()) for r in parsed["grid"].splitlines())
    d = pd.read_csv(args.followup / "episodes.csv").query("noise > 0")
    window = json.loads((args.followup / "config.json").read_text())["compensation_window_steps"]
    rows = []
    for trace, metadata in d.groupby("trace"):
        lookup = metadata.set_index("seed")
        for seed, fs in read_trace(args.followup / trace, grid, parsed["cook_time"]):
            m = lookup.loc[seed]
            gained = list(diagnose(fs, int(m.ego_seat), grid, window))
            assert len(gained) == m.takeover_opportunities
            assert sum(r["status"] == "partner_retry" for r in gained) == m.partner_retries
            assert sum(r["status"] == "ego" for r in gained) == m.ego_takeovers
            rows.extend(r | dict(ego=m.ego, noise=m.noise, seat=m.ego_seat, seed=seed) for r in gained)
    result = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.out / "opportunities.csv", index=False)
    summary = result.groupby(["noise", "event"]).agg(
        opportunities=("seed", "size"), median_repair_steps=("delay", "median"), max_repair_steps=("delay", "max"),
        retry_within_one=("delay", lambda s: (s <= 1).sum()),
        exact_time=("before_retry_exact", "sum"), functional_time=("before_retry_functional", "sum"),
        other_cargo=("other_critical_cargo", "sum"), other_progress=("other_progress_before_retry", "sum"),
        alternate_target=("different_target_before_retry", "sum"),
        alternate_target_within_20=("different_target_within_window", "sum"),
        other_progress_within_20=("other_progress_within_window", "sum"),
    ).reset_index()
    summary.to_csv(args.out / "diagnosis.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
