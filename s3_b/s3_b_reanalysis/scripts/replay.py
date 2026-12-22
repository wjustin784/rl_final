"""Paired archive checks and restricted task-time contrasts, clustered by source seed."""
from itertools import groupby
from pathlib import Path
import gzip
import json
import numpy as np
import pandas as pd

OUT=Path('s3_b_reanalysis/results')
SRC=Path('experiments/s3/results/b_validation/compensation')
KEY=['seed','seat','ego','help']
pots={(3,0),(4,1)}


def pot_objects(s):
    return [o for o in s['objects'] if tuple(o['position']) in pots]


def branches():
    archive=pd.read_csv(SRC/'branches.csv').set_index(KEY+['scenario'])
    rows=[]
    with gzip.open(SRC/'traces.jsonl.gz','rt') as stream:
        for key,rows_iter in groupby(map(json.loads,stream),lambda x:tuple(x[k] for k in KEY)):
            d={k:list(v) for k,v in groupby(rows_iter,lambda x:x['scenario'])}
            row=dict(zip(KEY,key))
            seat=key[1]
            for scenario,seq in d.items():
                record=archive.loc[key+(scenario,)]
                assert len(seq)==60 and seq[0]['state']==d['normal'][0]['state']
                assert all(x['t']==i and (not i or x['state']==seq[i-1]['next_state']) for i,x in enumerate(seq))
                assert sum(x['reward'] for x in seq)==record.reward
                # The events tuple is in ego/partner order. Actions and players are in seat order.
                hits=[]
                for x in seq:
                    for person,ev in zip((seat,1-seat),x['events']):
                        p=x['state']['players'][person]
                        dest=[a+b for a,b in zip(p['position'],p['orientation'])]
                        if ev=='PLACEMENT_IN_POT' and dest==x['dest']:
                            hits.append(x['t']+1)
                assert (min(hits) if hits else 60)==record.restricted_completion
                assert bool(hits)==pd.notna(record.task_completion)
                row.update({scenario+'_reward':record.reward,scenario+'_task_time':record.restricted_completion,
                            scenario+'_completed':bool(hits)})
            for i,(b,w) in enumerate(zip(d['B'],d['delay'])):
                if i<9:
                    assert w['actions'][1-seat]==[0,0] and b['actions'][1-seat]==('interact' if i<2 else [0,0])
                if i<2:
                    p=b['state']['players'][1-seat]
                    assert p['held_object']['name']=='onion' and p==b['next_state']['players'][1-seat]
                    assert tuple(a+c for a,c in zip(p['position'],p['orientation'])) in [(0,3),(1,4)]
            tests=dict(action=lambda x:x['actions'],ego_action=lambda x:x['actions'][seat],
                       player=lambda x:x['next_state']['players'],object=lambda x:x['next_state']['objects'],
                       pot=lambda x:pot_objects(x['next_state']),events=lambda x:x['events'],
                       transition=lambda x:(x['state'],x['next_state']),reward=lambda x:x['reward'])
            for label,get in tests.items():
                row[label+'_diff_steps']=sum(get(a)!=get(b) for a,b in zip(d['B'],d['delay']))
            rows.append(row|dict(onset=d['B'][0]['onset'],steps=60))
    tab=pd.DataFrame(rows)
    assert len(tab)==442 and not tab.duplicated(KEY).any() and len(archive)==len(tab)*3
    assert (tab.action_diff_steps==2).all()
    assert not tab.filter(regex='_diff_steps$').drop(columns='action_diff_steps').any().any()
    tab.rename(columns={'seat':'ego_seat'}).to_csv(OUT/'b_matched_wait_reassessment.csv',index=False)
    return tab


def contrast(group,ref,metric,b,a):
    z=pd.DataFrame(dict(b=b,a=a)).dropna()
    z['diff']=z.b-z.a
    agg=z.groupby(level='seed')['diff'].agg(['sum','size'])
    rng=np.random.default_rng(21645)
    sample=rng.integers(len(agg),size=(5000,len(agg)))
    draws=agg['sum'].values[sample].sum(1)/agg['size'].values[sample].sum(1)
    low,high=np.quantile(draws,[.025,.975])
    return dict(sample=group,reference=ref,metric=metric,pairs=len(z),seeds=len(agg),
                b_mean=z.b.mean(),reference_mean=z.a.mean(),delta=z['diff'].mean(),ci_low=low,ci_high=high,
                increased=(z['diff']>0).sum(),decreased=(z['diff']<0).sum(),equal=(z['diff']==0).sum())


if __name__=='__main__':
    pairs=branches()
    rows=[]
    for label,sub in [('all',pairs),('help_off',pairs[~pairs.help]),('help_on',pairs[pairs.help])]:
        z=sub.set_index(KEY)
        for ref in ('normal','delay'):
            for metric in ('task_time','completed','reward'):
                rows.append(contrast('60_'+label,ref,metric,z['B_'+metric].astype(float),z[ref+'_'+metric].astype(float)))
    w=pd.read_csv(OUT/'windows.csv').query('run=="confirm"').copy()
    w['mean_cycle']=w.cycle_steps/w.cycles.replace(0,np.nan)
    w['stay']=w.steps-w.active
    w['rate']=w.invalid/w.interactions.replace(0,np.nan)
    for anchor in ['all',*sorted(w.anchor.unique())]:
        s=w if anchor=='all' else w[w.anchor==anchor]
        z=s.set_index(['seed','anchor','seat','group']).unstack('group')
        for metric in ['invalid','rate','pauses','stay','interactions','prep','cycles','mean_cycle','collisions','reward']:
            rows.append(contrast('400_'+anchor,'base',metric,z[metric,'B'],z[metric,'Base']))
    pd.DataFrame(rows).to_csv(OUT/'b_task_efficiency_impact.csv',index=False)
    print('442 paired sequences and 300 paired full games checked')
