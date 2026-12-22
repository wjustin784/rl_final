"""Same-state compensation value for observed B onsets and two controls."""
import argparse
from itertools import product
import gzip
import json
from pathlib import Path
import shlex
import sys

import numpy as np
import pandas as pd

from experiments import harness
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
from ..evaluate import task_event
from ..metrics import INTERACT, STAY, held, object_map, target, terrain
from ..research.agents import KitchenPolicy
from ..research.effects import seed_interval, traces
from ..research.routes import goals

HORIZON = 60
PULSE = 9
FAULTS = ("normal", "delay", "B")


def site_meta(row, step, grid, cook):
    state = step["state"]
    ego, partner = state["players"][row.seat],state["players"][1-row.seat]
    pots = goals(grid, object_map(state), "prep", cook)
    prep = KitchenPolicy(grid, cook, "prep", True)
    if held(partner)!="onion" or terrain(grid,target(partner))!="O" or not pots:
        raise ValueError("Trace onset does not meet B trigger")
    dest = min(pots, key=lambda k:(prep.remaining(partner,(k,)),k))
    o = object_map(state).get(dest)
    count = o["state"][1] if o else 0
    allow = held(ego) is None and not goals(grid, object_map(state), "plate", cook)
    return dict(seed=row.seed, seat=row.seat, ego=row.ego, trace=row.trace, onset=step["step"], dest=dest,
                dest_ingredients=count, early_priority=allow, ego_item=held(ego) or "empty")


def replay(mdp, state, meta, scenario, help_now, grid, log, reference=None):
    cur = OvercookedState.from_dict(state)
    seat = meta["seat"]
    cook = mdp.soup_cooking_time
    prep = KitchenPolicy(grid,cook,"prep",True)
    service = KitchenPolicy(grid,cook,"serve",True)
    history=[]; planned = help_now and meta["early_priority"]
    joined = False
    reward = own_serve = prep_steps = actual_help = invalid_faults = 0
    completion = None
    for t in range(HORIZON):
        s = cur.to_dict()
        other = 1-seat
        p,q = s["players"][seat],s["players"][other]
        ready = goals(grid, object_map(s), "plate", cook)
        go = planned and t<15 and held(p) is None and not ready
        actions=[None,None]
        actions[seat] = service.step(s,seat,go)
        intended = prep.step(s,other)
        action = intended
        if scenario!="normal" and t<PULSE:
            action=INTERACT if scenario=="B" and t<2 else STAY
        actions[other]=action
        cur, info = mdp.get_state_transition(cur,tuple(actions))
        nxt=cur.to_dict()
        egotask, partner_task = [task_event(info["shaped_info_by_agent"][i]) for i in (seat,other)]
        rewards=int(sum(info["sparse_reward_by_agent"]))
        reward+=rewards
        own_serve+=egotask=="delivery"
        prep_steps+=bool(go or (joined and held(p)=="onion"))
        if go and held(nxt["players"][seat])=="onion":
            planned=False
            joined=True
        if joined and egotask=="PLACEMENT_IN_POT":
            actual_help+=1
            joined=False
        if completion is None and any(event=="PLACEMENT_IN_POT" and target(player)==meta["dest"] for event,player
                in ((egotask,p),(partner_task,q))):
            completion=t+1
        if scenario=="B" and t<2:
            invalid_faults+=int(held(q)==held(nxt["players"][other]))
        exact=(nxt,rewards,egotask,partner_task)
        if reference is not None and exact!=reference[t]:
            raise ValueError("B and matched delay diverge from the same state")
        history.append(exact)
        log.write(json.dumps(meta|dict(scenario=scenario,help=help_now,t=t,state=s,next_state=nxt,
            actions=actions,partner_intended=intended,events=(egotask,partner_task),reward=rewards),separators=(",",":"))+"\n")
    return meta|dict(scenario=scenario,help=help_now,reward=reward,original_service=own_serve,prep_steps=prep_steps,
                     actual_help=actual_help,task_completion=completion,restricted_completion=completion or HORIZON,
                     forced_invalid=invalid_faults), history


def summarize(d, out):
    metrics=["reward","actual_help","restricted_completion","original_service","prep_steps"]
    rows=[]
    rng=np.random.default_rng(79931)
    for group, mask in [("all",d.seed.notna()),("eligible",d.early_priority),
                        ("eligible_one_away",d.early_priority&d.dest_ingredients.eq(2)),
                        ("eligible_less_filled",d.early_priority&d.dest_ingredients.lt(2)),
                        ("busy_or_service_needed",~d.early_priority)]:
        block=d[mask]
        if block.empty:
            continue
        n=block.seed.nunique()
        samples=rng.integers(n,size=(5000,n))
        for m in metrics:
            cells=block.pivot(index=["seed","seat","ego"],columns=["scenario","help"],values=m)
            diff={k:cells[k,True]-cells[k,False] for k in FAULTS}
            contrasts=diff|{"B_minus_normal":diff["B"]-diff["normal"],"B_minus_delay":diff["B"]-diff["delay"]}
            for name,v in contrasts.items():
                rows.append(dict(subgroup=group,metric=m,contrast=name,sites=len(cells),seeds=n,
                                 **seed_interval(v,samples)))
    pd.DataFrame(rows).to_csv(out/"effects.csv",index=False)
    d.groupby(["scenario","help"])[metrics+["forced_invalid"]].agg(["size","mean","median"]).to_csv(out/"cells.csv")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--max-seeds",type=int)
    a=p.parse_args()
    e=pd.read_csv(a.source/"episodes.csv").query('partner=="b_recovery"')
    seeds=set(sorted(e.seed.unique())[:a.max_seeds])
    env=harness.make_env("random1",seed=0)
    mdp=env.base_env.mdp
    grid=tuple("".join(r) for r in mdp.terrain_mtx)
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[]; missed=0; late=0; onsets=0
    with gzip.open(a.out/"traces.jsonl.gz","wt",compresslevel=3) as out:
        for row,fs in traces(a.source,e):
            if row.seed not in seeds:
                continue
            starts=[x for x in fs if x.get("partner_manipulation")=="initial_tap"]
            onsets+=len(starts)
            late+=sum(x["step"]>400-HORIZON for x in starts)
            f=next((x for x in starts if x["step"]<=400-HORIZON),None)
            if f is None:
                missed+=1
                continue
            meta=site_meta(row,f,grid,mdp.soup_cooking_time)
            for support in (False,True):
                ref=None
                for scenario in FAULTS:
                    r,h=replay(mdp,f["state"],meta,scenario,support,grid,out,ref if scenario=="B" else None)
                    rows.append(r)
                    if scenario=="delay":
                        ref=h
    env.close()
    d=pd.DataFrame(rows)
    d.to_csv(a.out/"branches.csv",index=False)
    summarize(d,a.out)
    record=dict(sites=len(d)//6,possible_episodes=len(seeds)*6,episodes_without_onset=missed,total_onsets=onsets,
                onsets_after_last_eligible_start=late,independent_seeds=len(seeds),branch_steps=len(d)*HORIZON,
                equivalent_b_delay_state_sequences=len(d)//3,bootstrap_seed=79931,
                command=shlex.join([sys.executable,"-m",__spec__.name,*sys.argv[1:]]))
    (a.out/"manifest.json").write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps(record))


if __name__=="__main__":
    main()
