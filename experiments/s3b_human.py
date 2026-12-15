"""Validation-only hh2019 measurements. One extra state per segment for the last transition."""
import ast
import csv
import gzip
import json
from collections import defaultdict

import pandas as pd

from s3b import D, REF, HH, WIDTH, summarize, digest, record
from s2_validate import atomic_csv


def held(p):
    return (p["held_object"] or {}).get("name","")


def main():
    segments=pd.read_csv(REF/'segments.csv')
    split=pd.read_csv(REF/'split.csv')
    assert digest(REF/'split.csv')==json.loads((REF/'frozen.json').read_text())['split']
    assert segments.keep.equals(segments.active0.gt(0)&segments.active1.gt(0))
    groups=[set(g.player_0_id)|set(g.player_1_id) for _,g in split.groupby('role')]
    assert len(set.union(*groups))==sum(map(len,groups))==38
    chosen=segments[segments.role.eq("validation") & segments.keep]
    people=split[split.role.eq('validation')].set_index('trial_id')
    pairs=sorted({tuple(sorted(x)) for x in people[['player_0_id','player_1_id']].values})
    assert len(pairs)==5 and len(chosen)==34 and set(chosen.trial_id)==set(people.index)
    states=defaultdict(dict)
    with gzip.open(HH,'rt') as f:
        for row in csv.DictReader(f):
            trial=int(row['trial_id'])
            if trial not in people.index:
                continue
            assert row['player_0_is_human']==row['player_1_is_human']=='True'
            t=int(float(row['cur_gameloop']))
            assert t not in states[trial]
            states[trial][t]=row
    rows=[]
    for s in chosen.itertuples():
        trial=states[s.trial_id]
        start=WIDTH*s.seg
        block=[trial[start+t] for t in range(WIDTH+1)]
        ps=[json.loads(row['state'])['players'] for row in block]
        grid=[line.replace('1',' ').replace('2',' ') for line in ast.literal_eval(block[0]['layout'])]
        actions=[ast.literal_eval(r['joint_action']) for r in block[:-1]]
        for i in (0,1):
            trace=[]
            for t,ab in enumerate(actions):
                p=ps[t][i]
                x,y=p['position']
                dx,dy=p['orientation']
                tile=grid[y+dy][x+dx]
                act=ab[i]
                assert act=='INTERACT' or isinstance(act,list)
                trace.append((tile,held(p),held(ps[t+1][i]),act=='INTERACT',False))
            assert sum(ab[i]!=[0,0] for ab in actions)==getattr(s,'active'+str(i))
            counts=summarize(trace)
            pair=tuple(sorted(int(block[0][f'player_{j}_id']) for j in (0,1)))
            rows.append(dict(layout=s.layout,cluster=pairs.index(pair),window=s.seg,seat=i,**counts))
    f=pd.DataFrame(rows)
    assert not f.duplicated(['layout','cluster','window','seat']).any()
    prior=pd.read_csv(REF/'s3/validation.csv').set_index('layout')
    for layout,sub in f.groupby('layout'):
        assert sub.interacts.sum()==prior.loc[layout,'interacts']
        assert sub.i_S.sum()==prior.loc[layout,'service_interacts']
    print(f.groupby('layout')[['interacts','invalid','non_interact_changes','bad_S','i_S','eligible','corrected']].sum())
    atomic_csv(f,D/'human_local.csv')
    record(D/'human.json',dict(hh=digest(HH),hash=digest(D/'human_local.csv'),windows=len(chosen),pairs=len(pairs),
         removed=int((segments.role.eq('validation')&~segments.keep).sum()),
         transitions=len(f)*WIDTH,inventory_changes_without_recorded_interact=int(f.non_interact_changes.sum())))
    print('Human audit passed')


if __name__=='__main__':
    main()
