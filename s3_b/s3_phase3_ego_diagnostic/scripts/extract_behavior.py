"""Retain Phase 2 task boundaries. Recover concurrent roles and ordered pots from the common records."""
from pathlib import Path
import pandas as pd,numpy as np,gzip,orjson
P=Path('s3_phase3_ego_diagnostic')
Q=Path('s3_phase2_existing_partners')
D=Q/'data/raw'
dest=P/'data/processed'
ids=set(pd.read_csv(P/'manifests/checkpoint_inventory.csv').query('primary').policy_id)
assert len(ids)==19
def pot(s,pos):
    o=next((o for o in s['objects'] if o['position']==pos),None)
    if not o:return 'empty'
    n,c=o['state'][1:]
    return str(n) if n<3 else 'ready' if c>=20 else 'cooking'
def cargo(player):
    return (player['held_object'] or {}).get('name','empty')
def analyze():
    tt=pd.read_csv(D/'R_tasks.csv')
    tt=tt[tt.policy_id.isin(ids)&tt.acquired&tt.origin.ne('X')].copy()
    tt['event_id']=tt.episode_id+'@'+tt.start.astype(str)
    assert tt.event_id.is_unique
    lookup={k:g for k,g in tt.groupby('episode_id')}
    ep=pd.read_csv(D/'R_episodes.csv').set_index('episode_id')
    rows=[];seen=set()
    with gzip.open(Q/'data/common_trajectories/R.jsonl.gz','rb') as f:
        while True:
            raw=f.readline()
            if not raw:break
            first=orjson.loads(raw)
            assert first['timestep']==0
            batch=[f.readline() for _ in range(399)]
            if not first['focus'] or first['policy_id'] not in ids:continue
            eid=first['episode_id']
            assert eid not in seen
            seen.add(eid)
            seq=[first]+[orjson.loads(x) for x in batch]
            i=first['player_index']
            assert all(x['timestep']==k and x['episode_id']==eid and x['available_action_mask'][x['action']] for k,x in enumerate(seq))
            assert sum(x['invalid_interaction'] for x in seq)==ep.loc[eid,'invalid']
            if eid not in lookup:continue
            for r in lookup[eid].itertuples():
                s=seq[r.start]['state_after']
                assert tuple(s['players'][i]['position'])==eval_tuple(r.start_xy)
                sl=seq[r.start+1:r.stop+1]
                a=[x for x in sl if x['invalid_interaction']]
                assert len(a)==r.invalid_steps
                rows.append(dict(event_id=r.event_id,pot_top=pot(s,[3,0]),pot_right=pot(s,[4,1]),
                     other_cargo=cargo(s['players'][1-i]),within_I=sum(x['action']==5 for x in sl),
                     within_allowed=sum(x['zsc_interact_allowed'] for x in sl),
                     within_full=sum(x['invalid_interaction_type']=='full_pot' for x in a),
                     within_dish=sum(x['invalid_interaction_type']=='dish_incomplete_pot' for x in a)))
    assert len(rows)==len(tt) and len(seen)==1900
    tt.merge(pd.DataFrame(rows),on='event_id',validate='1:1').to_csv(dest/'attempts.csv',index=False)
    print(len(rows),'attempts in',len(seen),'episodes')
from ast import literal_eval as eval_tuple
if __name__=='__main__':analyze()
