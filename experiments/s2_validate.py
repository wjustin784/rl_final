"""Recompute human 400-step reference and the tiered partner validation from raw logs.

  python s2_validate.py reference results/s2_20261214
  python s2_validate.py historical results/s2_20261214
  python s2_validate.py validate results/s2_20261214
  python s2_validate.py primary results/s2_20261214
"""
import argparse
import hashlib
import json
import os
import tempfile
import zlib
from datetime import datetime
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from human_likeness import human_metrics
from human_roles import HH
from partner_likeness import LAYOUTS, METHODS, agent_metrics

CORE = ("SR", "SI", "dwell")
DIAGNOSTIC = ("interact_active", "idle", "react", "sw_same", "sw_diff")
METRICS = CORE + DIAGNOSTIC + ("soups",)
RESULTS = Path(__file__).resolve().parent / "results"
REF_FILES = ("human_metrics.csv", "noise_ceiling.csv")
RUNS = ("R", "Stochastic", "Reactive")
TZ = ZoneInfo("Asia/Taipei")


def timestamp():
    return datetime.now(TZ).isoformat(timespec="seconds")


def atomic_csv(frame, path):
    # A rerun may recover an interrupted analysis, but cannot overwrite a completed file.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
    try:
        frame.to_csv(name, index=False)
        if path.exists() and Path(name).read_bytes() == path.read_bytes():
            return
        os.link(name, path)
    finally:
        Path(name).unlink()


def with_active_rate(frame):
    frame = frame.copy()
    frame["interact_active"] = frame.interact / (1 - frame.idle).replace(0, np.nan)
    return frame


def human_halves(human, metric, layout, count, tag):
    """Split trials as clusters, keeping both players and all segments together."""
    ordered = human.loc[human.layout.eq(layout), ["unit", metric]].dropna().sort_values("unit")
    units, ids = np.unique(ordered.unit, return_inverse=True)
    values = ordered[metric].to_numpy()
    seed = zlib.crc32(f"s2-400-v1|{tag}|{layout}|{metric}".encode())
    rng = np.random.default_rng(seed)
    for _ in range(count):
        chosen = rng.choice(len(units), size=len(units) // 2, replace=False)
        mask = np.isin(ids, chosen)
        yield values[mask], values[~mask]


def median_distance(human, layout, metric, partner):
    """Median Wasserstein distance of 300 size-matched samples, using common draws."""
    values = np.sort(np.asarray(partner, dtype=float))
    values = values[np.isfinite(values)]
    if len(values) < 5:
        return np.nan
    seed = zlib.crc32(f"s2-400-v1|sample|{layout}|{metric}".encode())
    rng = np.random.default_rng(seed)
    distances = []
    for left, _ in human_halves(human, metric, layout, 300, "distance"):
        sample = rng.choice(values, size=len(left), replace=True)
        distances.append(wasserstein_distance(left, sample))
    return float(np.median(distances))


def reference(directory):
    reference_receipt = directory / "reference.json"
    if reference_receipt.exists():
        receipt = json.loads(reference_receipt.read_text())
        for name, digest in receipt["sha256"].items():
            path = HH if name == HH.name else directory / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"File changed since reference computation: {path}")
        return
    h = with_active_rate(human_metrics(full_segments_only=True))
    rows = []
    for layout, metric in product(LAYOUTS, METRICS):
        group = h.loc[h.layout.eq(layout)].dropna(subset=[metric])
        distances = [wasserstein_distance(left, right)
                     for left, right in human_halves(h, metric, layout, 500, "ceiling")]
        rows.append(dict(layout=layout, metric=metric, ceiling_p95=np.percentile(distances, 95),
                         n_human=len(group), n_trials=group.unit.nunique()))
    atomic_csv(h, directory / REF_FILES[0])
    atomic_csv(pd.DataFrame(rows), directory / REF_FILES[1])
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [HH] + [directory / n for n in REF_FILES]}
    manifest = dict(completed_at=timestamp(), sha256=hashes, steps=400, split_unit="trial", draws=500)
    with reference_receipt.open("x") as f:
        json.dump(manifest, f, indent=2)


def historical_episodes():
    populations = []
    for stage, group, seeds in [("B", "R", (1, 2)), ("V", "bsw_all", (3, 4))]:
        frame = pd.read_csv(RESULTS / f"likeness_{stage}.csv", keep_default_na=False)
        frame = frame.loc[frame.group.eq(group)].copy()
        frame["rep"] = frame.partner.str.extract(r"_r(\d+)$")[0].fillna(0).astype(int)
        if group == "bsw_all":
            frame["group"] = "Stochastic"
        check_coverage(frame, seeds, frame.group.iloc[0])
        populations.append(frame)
    return pd.concat(populations, ignore_index=True)


def check_coverage(episodes, seeds, group, layouts=LAYOUTS):
    roles = [f"bias{i}_{variant}" for i in range(1, 11) for variant in ("mid", "final")]
    members = roles if group == "R" else [""]
    reps = range(1 if group == "R" else 4)
    expected = set(product(layouts, METHODS, seeds, (0, 1), members, reps))
    keys = episodes.assign(member=episodes.partner if group == "R" else "")[
        ["layout", "ego", "ego_seed", "ego_pos", "member", "rep"]]
    actual = set(keys.itertuples(name=None, index=False))
    if actual != expected or len(actual) != len(episodes):
        raise ValueError(f"Incomplete or duplicate {group} episodes: {len(episodes)} rows, "
                         f"{len(expected - actual)} missing, {len(actual - expected)} unexpected.")
    for col in ["acts_ego", "acts_partner"]:
        if not episodes[col].str.fullmatch(r"[sim]{400}").all():
            raise ValueError(f"{group} invalid 400-step action record in {col}")


def heldout_episodes(directory):
    from s2_collect import PROTOCOL, encode

    frozen = json.loads((directory / "frozen.json").read_text())
    if frozen["protocol"] != PROTOCOL:
        raise ValueError("Validation protocol differs from the frozen calibration.")
    for name, label in [("calibrate.csv", "calibration_sha256"), (REF_FILES[0], "human_sha256"),
                        (REF_FILES[1], "ceiling_sha256")]:
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != frozen[label]:
            raise ValueError(f"File changed since calibration: {name}")
    freeze_time = datetime.fromisoformat(frozen["finished_at"])
    episodes = pd.read_csv(directory / "validate.csv", keep_default_na=False)
    if set(episodes.group) != set(RUNS) or episodes.job_id.duplicated().any():
        raise ValueError("Missing validation group or duplicate job_id.")
    for group, data in episodes.groupby("group"):
        check_coverage(data, (3, 4), group)
    for row in episodes.itertuples(index=False):
        setting = ({"member": row.partner} if row.group == "R"
                   else frozen["settings"][row.layout][row.group])
        trial = f"{PROTOCOL}/validate/{row.layout}/{row.ego}/{row.ego_seed}/{row.ego_pos}/{row.rep}"
        if (row.stage != "validate" or row.settings != encode(setting)
                or row.job_id != f"{trial}/{row.group}/{encode(setting)}"
                or row.episode_seed != zlib.crc32(trial.encode())
                or datetime.fromisoformat(row.finished_at) < freeze_time):
            raise ValueError(f"Validation episode differs from its frozen plan: {row.job_id}")
    return episodes


def primary_episodes(directory, initial):
    from s2_collect import PROTOCOL, encode

    selection = json.loads((directory / "primary.json").read_text())
    for name, field in [("frozen.json", "base_frozen_sha256"), ("calibrate_recovery.csv", "calibrate_recovery_sha256")]:
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != selection[field]:
            raise ValueError(f"Primary selection source changed: {name}")
    frozen = json.loads((directory / "frozen.json").read_text())
    layout, group = selection["layout"], selection["group"]
    if (layout, group) != ("random1", "Stochastic"):
        raise ValueError("Unexpected recovery scope.")
    selected_at = datetime.fromisoformat(selection["finished_at"])
    if selected_at < datetime.fromisoformat(frozen["finished_at"]):
        raise ValueError("Invalid primary selection time.")
    if not selection["use_recovery"]:
        if selection["params"] != frozen["settings"][layout][group]:
            raise ValueError("Selected settings differ from the initial frozen version.")
        return initial
    replacement = pd.read_csv(directory / "validate_recovery.csv", keep_default_na=False)
    check_coverage(replacement, (3, 4), group, layouts=(layout,))
    if (not replacement.group.eq(group).all() or not replacement.settings.eq(encode(selection["params"])).all()
            or replacement.finished_at.map(datetime.fromisoformat).min() < selected_at):
        raise ValueError("Recovery validation data do not match the primary calibration decision.")
    for row in replacement.itertuples(index=False):
        trial = f"{PROTOCOL}/validate/{layout}/{row.ego}/{row.ego_seed}/{row.ego_pos}/{row.rep}"
        if row.stage != "validate" or row.job_id != f"{trial}/{group}/{encode(selection['params'])}":
            raise ValueError(f"Recovery episode differs from its frozen plan: {row.job_id}")
    target = initial.layout.eq(layout) & initial.group.eq(group)
    keys = ["ego", "ego_seed", "ego_pos", "rep", "episode_seed"]
    if (len(initial.loc[~target]) != 1920 or len(replacement) != 96
            or set(initial.loc[target, keys].itertuples(index=False, name=None))
            != set(replacement[keys].itertuples(index=False, name=None))):
        raise ValueError("Primary validation must retain 1920 rows and replace exactly 96 matched trials.")
    result = pd.concat([initial.loc[~target], replacement], ignore_index=True)
    if result.job_id.duplicated().any():
        raise ValueError("Duplicate primary job identifiers.")
    return result


def validation_report(table, completed_at):
    labels = ["R", "Stochastic", "Reactive"]
    data = table.set_index(["layout", "metric", "group"]).sort_index()
    rows = [f"# S2 隊友留出驗證｜{completed_at}（台北）", ""]
    for tier, title, metrics in [(1, "核心門檻", CORE), (2, "行為診斷", DIAGNOSTIC)]:
        rows += [f"## Tier {tier}　{title}", ""]
        rows += ["每格為相對真人的 Wasserstein ratio，括號內為有效 partner 局數。" if tier == 2 else
                 "每格為相對真人的 Wasserstein ratio（有效 partner 局數）。ratio ≤ 1 通過。",
                 "", "| 地圖 | 指標 | 真人平均 | R | Stochastic | Reactive |",
                 "|---|---|---:|---:|---:|---:|"]
        for layout, metric in product(LAYOUTS, metrics):
            human_mean = data.loc[(layout, metric, "R"), "human_mean"]
            cells = []
            for label in labels:
                cell = data.loc[(layout, metric, label)]
                cells.append(f"{cell.ratio:.3f} ({int(cell.n_partner)})")
            rows.append(f"| {layout} | {metric} | {human_mean:.3f} | " + " | ".join(cells) + " |")
        rows.append("")
    rows += ["## Tier 3　合作產出", "", "每格為每局平均湯數及零湯局比例。",
             "", "| 地圖 | 真人 | R | Stochastic | Reactive |", "|---|---:|---:|---:|---:|"]
    for layout in LAYOUTS:
        group = data.loc[(layout, "soups")]
        cells = [f"{group.iloc[0].human_mean:.2f} / {group.iloc[0].human_zero_soup_rate:.1%}"]
        for label in labels:
            row = group.loc[label]
            cells.append(f"{row.partner_mean:.2f} / {row.partner_zero_soup_rate:.1%}")
        rows.append(f"| {layout} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


def tier_table(directory, episodes):
    partner = agent_metrics(episodes)
    partner = with_active_rate(partner.loc[partner.who.eq("partner")])
    h = pd.read_csv(directory / REF_FILES[0])
    ceilings = pd.read_csv(directory / REF_FILES[1]).set_index(["layout", "metric"])
    rows = []
    for (layout, group), data in partner.groupby(["layout", "group"]):
        hl = h.loc[h.layout.eq(layout)]
        for metric in METRICS:
            p95 = ceilings.loc[(layout, metric), "ceiling_p95"]
            distance = median_distance(h, layout, metric, data[metric])
            ratio = distance / p95 if p95 > 0 else np.nan
            rows.append(dict(layout=layout, group=group, metric=metric,
                             tier=1 if metric in CORE else 2 if metric in DIAGNOSTIC else 3,
                             n_episodes=len(data), n_partner=data[metric].count(), n_human=hl[metric].count(),
                             partner_mean=data[metric].mean(), human_mean=hl[metric].mean(),
                             distance=distance, ceiling_p95=p95, ratio=ratio,
                             partner_zero_soup_rate=data.soups.eq(0).mean() if metric=="soups" else np.nan,
                             human_zero_soup_rate=hl.soups.eq(0).mean() if metric=="soups" else np.nan))
    return pd.DataFrame(rows)


def summarize(directory, mode):
    reference(directory)
    episodes = historical_episodes() if mode == "historical" else heldout_episodes(directory)
    if mode == "primary":
        episodes = primary_episodes(directory, episodes)
    table = tier_table(directory, episodes)
    atomic_csv(table, directory / f"{mode}_tiers.csv")
    core = table.loc[table.tier.eq(1)]
    score = core.assign(passed=core.ratio.le(1)).groupby("group").passed.sum()
    counts = {k: int(v) for k, v in score.items()}
    receipt = directory / f"{mode}_result.json"
    inputs = ([RESULTS / "likeness_B.csv", RESULTS / "likeness_V.csv"] if mode == "historical"
              else [directory / "validate.csv", directory / "frozen.json"])
    if mode == "primary":
        inputs += [directory / "primary.json", directory / "calibrate_recovery.csv"]
        if json.loads((directory / "primary.json").read_text())["use_recovery"]:
            inputs.append(directory / "validate_recovery.csv")
    manifest = dict(mode=mode, core_pass=counts,
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if not all(previous.get(k) == v for k, v in manifest.items()):
            raise ValueError(f"Existing result {receipt} differs from analysis.")
    else:
        with receipt.open("x") as f:
            json.dump(dict(**manifest, completed_at=timestamp()), f, indent=2)
    if mode in ("validate", "primary"):
        completed = json.loads(receipt.read_text())["completed_at"]
        report = validation_report(table, completed)
        target = directory / f"{mode}_report.md"
        if target.exists():
            if target.read_text() != report:
                raise ValueError(f"Existing report {target} differs from this analysis.")
        else:
            with target.open("x") as stream:
                stream.write(report)
    print(receipt.read_text())
    print(core.pivot(index=["group","layout"], columns="metric", values="ratio")[list(CORE)].round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reference", "historical", "validate", "primary"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    if args.mode == "reference":
        reference(args.directory)
    else:
        summarize(args.directory, args.mode)


if __name__ == "__main__":
    main()
