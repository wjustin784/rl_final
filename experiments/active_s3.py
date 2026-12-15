"""Shared segment reader and descriptive S3 audit on validation players only."""
import ast
import csv
import gzip
import json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from active_rank import OUT, WIDTH
from human_roles import HH
from s2_validate import atomic_csv


def iter_segments(role, include_inactive=False):
    """Yield complete windows from hh2019 only. Never join events across a boundary."""
    manifest = pd.read_csv(OUT/'segments.csv')
    subset = manifest[manifest.role.eq(role)]
    if not include_inactive:
        subset = subset[subset.keep]
    windows = {(r.trial_id,r.seg): r for r in subset.itertuples()}
    data = defaultdict(list)
    with gzip.open(HH, 'rt') as file:
        for row in csv.DictReader(file):
            key = (int(row['trial_id']), int(float(row['cur_gameloop']))//WIDTH)
            if key in windows:
                data[key].append(row)
    assert set(windows)==set(data)
    for key,r in windows.items():
        rows = sorted(data[key],key=lambda x:float(x['cur_gameloop']))
        assert len(rows)==WIDTH
        assert all(int(float(row['cur_gameloop']))==r.seg*WIDTH+j for j,row in enumerate(rows))
        yield r, rows


def held(player):
    return (player["held_object"] or {}).get("name")


def pose(player):
    return tuple(player["position"]+player["orientation"])


def inspect_window(rows, counts, routes):
    grid = ast.literal_eval(rows[0]["layout"])
    people = [json.loads(row["state"])["players"] for row in rows]
    joint = [ast.literal_eval(row["joint_action"]) for row in rows]
    counts['segments'] += 1
    for seat in (0,1):
        pickup = None
        actions = [ab[seat] for ab in joint]
        states = [p[seat] for p in people]
        for t,(a,p) in enumerate(zip(actions,states)):
            if a == [0,0]:
                counts["stay"] += 1
            if a=="INTERACT":
                counts["interacts"] += 1
                x,y,dx,dy = pose(p)
                tile = grid[y+dy][x+dx]
                if tile=="S":
                    counts["service_interacts"] += 1
                    counts["empty_at_service"] += int(held(p) is None)
                if t+1 == WIDTH:
                    break
                new = held(states[t+1])
                if tile=="P" and held(p)=="dish" and new=="soup":
                    pickup = t
                if tile=="S" and held(p)=="soup" and new is None and pickup is not None:
                    span = range(pickup+1,t)
                    if all(actions[j]!="INTERACT" and (actions[j]==[0,0] or
                           pose(states[j+1])!=pose(states[j])) for j in span):
                        path = tuple(tuple(actions[j]) for j in span if actions[j]!=[0,0])
                        routes[pose(states[pickup]),path,pose(p)].append(t-pickup)
                    pickup = None
            if held(p)!="soup" and t!=pickup:
                pickup = None


def describe(include_inactive):
    counts, routes = defaultdict(Counter),defaultdict(lambda:defaultdict(list))
    for r,rows in iter_segments('validation',include_inactive):
        inspect_window(rows,counts[r.layout],routes[r.layout])
    results = []
    for layout,count in sorted(counts.items()):
        durations = sorted(routes[layout].items(),key=lambda x:(-len(x[1]),x[0]))
        route, times = durations[0] if durations else ((),[])
        results.append(dict(layout=layout, **count, idle=count['stay']/(800*count['segments']),
                            common_route=json.dumps(route), deliveries=len(times),
                            min_steps=min(times,default=None),median_steps=np.median(times) if times else None,
                            max_steps=max(times,default=None)))
    return pd.DataFrame(results).fillna({'empty_at_service':0})


if __name__=='__main__':
    out = OUT/'s3'
    out.mkdir(exist_ok=True)
    for include in (False,True):
        table = describe(include)
        assert table.segments.sum()==(39 if include else 34)
        print(table.drop(columns='common_route').to_string(index=False))
        atomic_csv(table,out/('before.csv' if include else 'validation.csv'))
