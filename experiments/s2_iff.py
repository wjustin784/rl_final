"""Test the frozen S2 partners with known adaptive and partner-blind probes."""
import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import zlib
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from s2_collect import GROUPS, LAYOUTS, partner_spec, timestamp
from s2_refine import record
from s2_validate import atomic_csv

PROBES = ("adapt", "random", "fixed_onion")
ERRORS = (0., 0.2)
REPS = 20
B = 4000
FIELDS = ("layout", "partner", "probe", "error", "position", "rep", "seed", "finished_at", "score",
          "soups", "member_switches", "partner_event_changes", "ego_event_changes", "fallback_actions")


@lru_cache()
def spec(layout, partner, settings):
    return partner_spec(layout, partner, json.loads(settings))


def play(job):
    import harness
    layout, partner, probe, error, pos, rep, settings = job
    seed = zlib.crc32(f"s2-iff-v1/{layout}/{pos}/{rep}".encode())
    name = "probe_" + probe + ("_eps0.2" if error else "")
    before = harness.SafeAgent.failures
    row, = harness.run_pair(layout, dict(script=name), spec(layout, partner, settings),
                            pos, 1, seed=seed, log=True, paired_seed=True)
    events = json.loads(row["events"])
    changes = []
    for who in (0, 1):
        sides = [name in harness.ONION_SIDE for _, agent, name in events if agent == who]
        changes.append(sum(a != b for a, b in zip(sides, sides[1:])))
    soups = sum(event == "delivery" for _, _, event in events)
    if len(row["acts_ego"]) != 400 or row["reward"] != 20 * soups:
        raise ValueError("Episode duration or sparse reward mismatch")
    return (layout, partner, probe, error, pos, rep, seed, timestamp(), row["reward"], soups,
            len(json.loads(row["switches"])) - 1, changes[1], changes[0], harness.SafeAgent.failures - before)


def run(reference, directory, workers):
    frozen = json.loads((reference / "frozen.json").read_text())["settings"]
    primary = json.loads((reference / "primary.json").read_text())
    frozen[primary["layout"]][primary["group"]] = primary["params"]
    human = pd.read_csv(reference / "human_metrics.csv").drop_duplicates(["layout", "seg", "unit"])
    # Discrete upper quartile of team deliveries in independent human-human segments.
    thresholds = human.groupby("layout").soups.quantile(.75, interpolation="higher").astype(int).to_dict()
    protocol = record(directory / "protocol.json", dict(
        frozen_settings=frozen, human_high_score_soups=thresholds,
        human_sha256=hashlib.sha256((reference / "human_metrics.csv").read_bytes()).hexdigest(),
        probes=list(PROBES), action_error=list(ERRORS), positions=[0, 1], replicas=REPS,
        seed_formula="crc32(s2-iff-v1/{layout}/{position}/{rep})",
        high_definition="team deliveries >= layout human 75th percentile (higher order statistic)",
        endpoints="FPR separately for random/fixed, FNR for adapt. Paired contrasts in score and high-score rate.",
        bootstrap="4000 draws, independently resample episode seeds within layout and seat. Matched probes/skill/partner stay together."
    ))
    jobs = [(l, p, probe, err, pos, rep, json.dumps(frozen[l][p], sort_keys=True))
            for l, p, probe, err, pos, rep in product(LAYOUTS, GROUPS, PROBES, ERRORS, (0, 1), range(REPS))]
    raw = directory / "episodes.csv"
    expected = {j[:6] for j in jobs}
    done = set()
    if raw.exists() and raw.stat().st_size:
        frame = pd.read_csv(raw)
        done = set(frame.loc[:, FIELDS[:6]].itertuples(index=False,name=None))
        if len(frame) != len(done) or not done.issubset(expected) or frame.isna().any().any():
            raise ValueError("Incomplete or inconsistent saved probe rows")
    with raw.open("a", newline="") as f, mp.get_context("spawn").Pool(workers) as pool:
        writer = csv.writer(f)
        if not f.tell():
            writer.writerow(FIELDS)
        for row in pool.imap_unordered(play,(j for j in jobs if j[:6] not in done)):
            writer.writerow(row)
            f.flush()
    frame = pd.read_csv(raw)
    if len(frame) != len(jobs) or set(frame.loc[:,FIELDS[:6]].itertuples(index=False,name=None)) != expected:
        raise RuntimeError("Missing probe episodes")
    return frame, protocol


def check_probe_labels():
    """Swap the partner's held item at a subtask boundary with all RNG/state fixed."""
    from types import SimpleNamespace as Data
    import harness

    effects = {}
    for probe in PROBES:
        flips = 0
        for seed in range(100):
            names = []
            for item in ("dish", "onion"):
                np.random.seed(seed)
                agent = harness.SCRIPTED["probe_" + probe]()
                if probe == "adapt":
                    other = Data(has_object=lambda: True, get_object=lambda: Data(name=item))
                    agent._ctx = (None, Data(players=[None, other]), 0)
                task, _ = agent.make_new_period()
                names.append(task)
            flips += names[0] != names[1]
        effects[probe] = flips
    if effects != {"adapt": 100, "random": 0, "fixed_onion": 0}:
        raise ValueError(f"Partner cue manipulation failed: {effects}")
    return effects


def summarize(frame, protocol):
    thresholds = protocol["human_high_score_soups"]
    f = frame.assign(high=frame.soups >= frame.layout.map(thresholds))
    rates, effects = [], []
    rng = np.random.default_rng(20261214)
    for group in GROUPS:
        data = f[f.partner == group]
        for layout in [*LAYOUTS, "all"]:
            layouts = LAYOUTS if layout == "all" else [layout]
            # Rows of stratified paired arrays: layout/seat; columns: common replicate seed.
            keys = pd.MultiIndex.from_product((layouts,(0,1),range(REPS)),names=["layout","position","rep"])
            n_strata = len(layouts) * 2
            draws = rng.integers(REPS, size=(B,n_strata,REPS))
            offsets = np.arange(n_strata)[None,:,None] * REPS
            sampled = (draws + offsets).reshape(B,-1)
            def interval(x):
                return (x.mean(), *np.quantile(x[sampled].mean(axis=1), [.025,.975]))
            for error in ERRORS:
                cells = {p: data.loc[(data.error==error) & (data.probe==p)].set_index(keys.names).loc[keys]
                         for p in PROBES}
                for probe, cell in cells.items():
                    hi = cell.high.to_numpy(dtype=float)
                    alpha,lo,up = interval(1-hi if probe=="adapt" else hi)
                    rates.append(dict(partner=group,layout=layout,error=error,probe=probe,
                                      classification="false_negative" if probe=="adapt" else "false_positive",
                                      n=len(hi),rate=alpha,ci_low=lo,ci_high=up,mean_soups=cell.soups.mean()))
                for probe in PROBES[1:]:
                    for metric in ("score","high"):
                        delta = cells["adapt"][metric].to_numpy(float) - cells[probe][metric].to_numpy(float)
                        mean,lo,up = interval(delta)
                        effects.append(dict(partner=group,layout=layout,error=error,contrast=f"adapt-minus-{probe}",
                                            metric=metric,n_pairs=len(delta),difference=mean,ci_low=lo,ci_high=up))
    return pd.DataFrame(rates),pd.DataFrame(effects)


def write_report(directory, rates, effects, result):
    rows = [f"## S2 合作得分與適應能力｜{result['completed_at']}（台北時間）", "",
            "兩種 S2 隊友各與會互補、隨機選角色、固定洋蔥角色的探針合作，三圖共 1,440 局。",
            "高分採各圖完整真人對局送湯數第 75 百分位，random1 ≥6、random3 ≥5、unident_s ≥10。",
            "表中是單局被誤判的比例與配對分層 bootstrap 95% CI，各格 120 局。", "",
            "| 隊友 | 隨機動作率 | 互補探針低分 | 隨機角色探針高分 | 固定洋蔥探針高分 |",
            "|---|---:|---:|---:|---:|"]
    for group, error in product(GROUPS, ERRORS):
        d = rates[(rates.layout == "all") & (rates.partner == group) & (rates.error == error)].set_index("probe")
        cells = [f"{r.rate:.1%} [{r.ci_low:.1%}, {r.ci_high:.1%}]" for r in (d.loc[p] for p in PROBES)]
        rows.append(f"| {group} | {error:.0%} | " + " | ".join(cells) + " |")
    rows += ["", "各組同時出現無隊友感知卻高分，以及有感知卻低分的對局。此門檻下，單局得分無法鑑別探針是否運用了隊友訊號。",
             f"所有對局中，{result['n_with_member_switch']} 局有 partner 成員切換，"
             f"{result['n_with_realized_partner_role_change']} 局可觀察到 partner 任務事件換邊。"
             f"Scripted 路徑搜尋在 {result['n_with_script_fallback']} 局啟用過隨機動作備援。", "",
             "固定其餘輸入、只交換隊友手持物後，互補探針 100/100 次改選子任務，隨機與固定角色探針均為 0/100。"
             "能力標籤代表已知腳本是否利用隊友訊號；結果適用於所測腳本與高分門檻。",
             "每圖及三圖合併的得分差、達標率差與配對區間見 paired_effects.csv。"]
    report = directory / "report.md"
    text = "\n".join(rows) + "\n"
    if report.exists() and report.read_text() != text:
        raise ValueError("Existing probe report differs")
    report.write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=12)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        flips = check_probe_labels()
        record(a.out/"probe_cues.json", {"flips_in_100_held_item_counterfactuals": flips})
        frame,proto=run(a.reference,a.out,a.workers)
        rates,effects=summarize(frame,proto)
        atomic_csv(rates,a.out/"error_rates.csv")
        atomic_csv(effects,a.out/"paired_effects.csv")
        result = dict(
            n_episodes=len(frame),episodes_sha256=hashlib.sha256((a.out/"episodes.csv").read_bytes()).hexdigest(),
            n_with_member_switch=int(frame.member_switches.gt(0).sum()),
            n_with_realized_partner_role_change=int(frame.partner_event_changes.gt(0).sum()),
            n_with_script_fallback=int(frame.fallback_actions.gt(0).sum()),
            fallback_actions=int(frame.fallback_actions.sum()),
            high_scores=proto["human_high_score_soups"],
            supports_iff=bool((rates.rate==0).all()),completed_at=frame.finished_at.max()
        )
        record(a.out/"result.json",result)
        write_report(a.out, rates, effects, result)
        print(json.dumps(result,ensure_ascii=False))

if __name__=="__main__":
    main()
