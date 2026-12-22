import pandas as pd,orjson,gzip
from collections import defaultdict,Counter
from capability_wrapper import *
v=defaultdict(Counter)
with gzip.open('s3_phase2_existing_partners/data/common_trajectories/R.jsonl.gz') as f:
    for line in f:
        r=orjson.loads(line)
        if not r['focus']:continue
        c=v[r['policy_id'],r['partner_id']]
        t=opportunity(r['state_before'],r['player_index'])
        if t:
            c[t+'_opp']+=1;c[t+'_attempt']+=r['action']==5
        if r['task_event'] in ('placement','soup_pickup','delivery'):c[r['task_event']]+=1
        c['return']+=r['sparse_reward']/50
d=pd.DataFrame.from_dict(v,orient='index').fillna(0)
d.index.names=['policy_id','reference']
d['prep_fraction']=d.placement/(d.placement+d.soup_pickup)
d['score']=d[['placement','soup_pickup']].min(axis=1)
d.to_csv('s3_phase4b_controlled_capability/results/base.csv')
print(d.loc[d.groupby(level=0).score.transform('min')>25].to_string())
d=d.reset_index()
d=d[(d['return']>0)&(d.prep_fraction.between(.1,.9))&(d.score>=50)]
s=d.groupby('policy_id').score.agg(['min','size'])
print('maximin',s[s['size']==2].sort_index()['min'].idxmax())
