"""Cross-check exported per-seat records against episode totals and native datasets."""
import orjson,gzip,hashlib,json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
p=Path('s3_phase2_existing_partners')
d=p/'data/raw'
out={}
fields=set('source environment_id environment_version layout episode_id seed timestep player_id player_index policy_id partner_id state_before state_after position_before position_after orientation_before orientation_after held_object_before held_object_after action available_action_mask sparse_reward effective_interaction invalid_interaction invalid_interaction_type blocked_movement stay task_event'.split())
for src in 'HRJ':
    stats=Counter()
    starts=pd.read_csv(d/f'{src}_sources.csv')
    ep=pd.read_csv(d/f'{src}_episodes.csv')
    path=p/'data/common_trajectories'/(src+'.jsonl.gz')
    previous=None
    deliveries=Counter(); rewards=Counter()
    with gzip.open(path,'rb') as f:
        for raw in f:
            a=orjson.loads(raw)
            t=a['timestep']; i=a['player_index']; key=a['episode_id']
            if not t:assert fields<=a.keys()
            else:assert t==last+1 and a['state_before']==previous and seat==i and k==key
            k=key;seat=i;last=t;previous=a['state_after']
            assert a['action']==a['joint_action'][i]
            if a['available_action_mask'] is not None:assert a['available_action_mask'][a['action']]
            if a['task_event']=='delivery':
                deliveries[key]+=1
                assert a['sparse_reward']==(5 if src=='H' else 20)
            if not i:rewards[key]+=a['sparse_reward']
            stats['rows']+=1
            if a['analyzed'] and a['focus']:
                stats['invalid']+=a['invalid_interaction']
                stats['steps']+=1
                stats['interactions']+=a['action']==5
                stats['stay']+=a['stay']
                stats['blocked']+=a['blocked_movement']
    for r in starts.itertuples():
        assert deliveries[r.episode_id]*(5 if src=='H' else 20)==rewards[r.episode_id]==r.sparse
    for field in ['invalid','steps','interactions','stay','blocked']:assert stats[field]==ep[field].sum()
    assert stats['rows']==2*starts.steps.sum()
    out[src]=dict(stats,deliveries=sum(deliveries.values()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(src,out[src],flush=True)
a0=None
for file in sorted((d/'j').glob('J??__J??.npz')):
    with np.load(file) as z:
        initial=[z[k][:,0] for k in ['pos','dir','inv','maze']]+[z['keys']]
        if a0 is None:a0=initial
        assert all(np.array_equal(u,v) for u,v in zip(a0,initial))
        if file.stem.startswith('J02'):
            with np.load(file.with_name(file.name.replace('J02','J01'))) as b:
                assert all(np.array_equal(z[k],b[k]) for k in z)
out['J']['matched_resets']=True
out['J']['J01_equals_J02']=True
(p/'manifests/export_checks.json').write_text(json.dumps(out,indent=2))
