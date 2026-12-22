"""Descriptive paired diagnostic and task opportunities. Only formal trials are read."""
import json,sys,gzip,orjson,yaml
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import pandas as pd,numpy as np
from gate import verify,P
from extract_behavior import pot,cargo
from match_partners import quant,divide
from s3_phase2_existing_partners.scripts import extract as ext
from experiments.s3.research.effects import traces
from experiments.s3.human import action_pair
from experiments.s3.metrics import target
from s3_b_reanalysis.scripts.extract import context
O=P/'results/e7'
D=P/'data/processed'
R=P/'data/raw/evaluation'
T=['onion','plate','soup']
progress=['placement','soup_pickup','delivery']
pots=[[3,0],[4,1]]
def games():
    for r,s in traces(R,pd.read_csv(R/'episodes.csv')):
        names=[r.partner]*2;names[r.seat]=r.ego
        yield f'{r.ego}__{r.partner}__{r.seed}__{r.seat}',r.seed,names,[0,1],[v['state'] for v in s]+[s[-1]['next_state']],[
            action_pair(v['executed_joint_action']) for v in s],[v['sparse_reward'] for v in s],None,str(R/r.trace)
def sequences():
    with gzip.open(P/'data/common_trajectories/R.jsonl.gz','rb') as f:
        while True:
            line=f.readline()
            if not line:break
            rows=[orjson.loads(line)]+[orjson.loads(f.readline()) for _ in range(799)]
            ego,pid,seed,seat=rows[0]['episode_id'].split('__')
            info=dict(episode_id=rows[0]['episode_id'],ego=ego,partner=pid,seed=int(seed),seat=int(seat))
            idx=int(seat)
            yield info,rows[400*idx:400*(idx+1)],rows[400*(1-idx):400*(2-idx)]
def endpoint(x):return list(target(x['state_before']['players'][x['player_index']]))
def stat(v):
    a=np.array(v,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return dict(n=0)
    ci=[None,None]
    if len(a)>=5:
        boot=np.random.default_rng(37202).choice(a,(3000,len(a))).mean(1)
        ci=np.quantile(boot,[.025,.975])
    return dict(n=len(a),mean=a.mean(),median=np.median(a),q25=np.quantile(a,.25),q75=np.quantile(a,.75),
        lo=ci[0],hi=ci[1],dz=divide(a.mean(),a.std(ddof=1)) if len(a)>1 else None)
def save(name,z):pd.DataFrame(z).to_csv(O/(name+'.csv'),index=False)
def weighted_tasks(a,pair):
    # Same E6 strata on the new Ego, including teammate cargo and actual endpoint.
    rows=[]
    for (ego,t),g in a.groupby(['ego','task']):
        g=g.copy()
        keys=['player_index','task','origin','start_xy','start_dir','pot_top','pot_right','other_cargo']
        for field,sub,k in [('a',g,keys),('c',g[g.end=='complete'],keys+['dest'])]:
            counts=sub.groupby(k+['partner']).size().unstack().reindex(columns=pair).fillna(0)
            data=sub.join(counts.min(axis=1).rename('overlap'),on=k)
            g[field]=data.overlap/data.groupby(k+['partner']).start.transform('size')
        g['c']=g.c.fillna(0)
        for pid in pair:
            v=g[g.partner==pid]
            total=lambda x:np.dot(v.a,x)
            count=total(v.end=='complete')
            r=dict(ego=ego,partner=pid,task=t,matched_events=round(v.c.sum()),matched_attempts=round(v.a.sum()),
                matched_seeds=v[v.c>0].seed.nunique(),matched_completion=divide(count,total(v.end!='right_censored')),
                matched_v_attempt=divide(total(v.invalid_steps),v.a.sum()),matched_within_B=divide(total(v.invalid_steps),total(v.within_I)))
            for key in ['duration','path_efficiency']:
                r['matched_'+key]=quant(v[key].values,v.c.values)
            rows.append(r)
    return pd.DataFrame(rows)
def main():
    select=verify()
    assert len(select)==1
    pair=[select[0]['lower_B'],select[0]['higher_B']]
    assert json.loads((P/'manifests/evaluation_checks.json').read_text())['verified']==200
    # Redirect the old exporter in memory to the new two-seat sample and output directory.
    (P/'data/common_trajectories').mkdir(exist_ok=True)
    ext.P=P;ext.RAW=D;ext.r_games=games
    ext.process('R')
    data=lambda k:pd.read_csv(D/f'R_{k}.csv')
    tasks=data('tasks')
    tasks=tasks[tasks.origin.ne('X')&tasks.policy_id.isin(pair)].copy()
    by={k:g for k,g in tasks.groupby('episode_id')}
    ep=[];contexts=[];bn=[]
    for meta,e,b in sequences():
        i=1-meta['seat']; eid=meta['episode_id']
        onset=None
        P0=Counter();E0=Counter()
        for j,x in enumerate(b):
            state=x['state_before']
            kind,allowed=context(ext.GRID,SimpleNamespace(state=state),i)
            P0[kind+'_opps']+=1;P0['allowed']+=allowed
            P0[x['task_event']]+=1;E0[e[j]['task_event']]+=1
            if x['invalid_interaction']:P0[x['invalid_interaction_type']]+=1
            pos=endpoint(x)
            ready=pos in pots and x['held_object_before']=='onion' and pot(state,pos)=='ready'
            if ready and onset!=pos:
                stop=min(400,j+20)
                pickup=next(((t,who) for t in range(j,stop) for who,seq in [('ego',e),('partner',b)]
                           if seq[t]['task_event']=='soup_pickup' and endpoint(seq[t])==pos),None)
                place=next((t for t in range(pickup[0]+1,stop) if any(seq[t]['task_event']=='placement' and endpoint(seq[t])==pos for seq in [e,b])),None) if pickup else None
                bn.append(meta|dict(start=j,pot=pos,window=stop-j,ego_item=e[j]['held_object_before'] or 'empty',invalid_onset=x['invalid_interaction'],
                    pickup_by=pickup[1] if pickup else None,pickup_latency=pickup[0]-j+1 if pickup else None,restored_latency=place-j+1 if place is not None else None,
                    restored=1 if place is not None else 0 if stop-j==20 else None,right_censored=place is None and stop-j<20))
            onset=pos if ready else None
        for z in by.get(eid,pd.DataFrame()).itertuples():
            s=b[z.start]['state_after']
            contexts.append(dict(episode_id=eid,start=z.start,ego=meta['ego'],partner=meta['partner'],
                     pot_top=pot(s,pots[0]),pot_right=pot(s,pots[1]),other_cargo=cargo(s['players'][1-i]),
                     within_I=sum(y['action']==5 for y in b[z.start+1:z.stop+1])))
        row=meta|dict(team_return=sum(x['sparse_reward'] for x in b),I=sum(x['action']==5 for x in b),V=sum(x['invalid_interaction'] for x in b),
            full_pot=P0['full_pot'],dish_incomplete_pot=P0['dish_incomplete_pot'],allowed=P0['allowed'],
            full_opps=P0['full_pot_opps'],dish_opps=P0['dish_incomplete_pot_opps'],stay=sum(x['stay'] for x in b))
        for t,m in zip(T,progress):
            row['ego_'+t]=E0[m];row['partner_'+t]=P0[m];row['team_'+t]=E0[m]+P0[m]
            row['share_'+t]=divide(E0[m],E0[m]+P0[m])
        row['deliveries']=row['team_soup']
        row['B']=divide(row['V'],row['I'])
        assert row['team_return']==20*row['deliveries'] and row['V']==row['full_pot']+row['dish_incomplete_pot']
        ep.append(row)
    x=pd.DataFrame(ep)
    assert len(x)==200 and x.seed.nunique()==25
    save('episode_metrics',x)
    save('task_allocation',x[['episode_id','ego','partner','seed','seat']+[k+'_'+t for k in ['ego','partner','team','share'] for t in T]])
    a=tasks.merge(pd.DataFrame(contexts),on=['episode_id','start'],validate='1:1')
    a.to_csv(D/'formal_attempts.csv',index=False)
    paired=weighted_tasks(a,pair)
    info=[];matrix=[];response=[]
    events=pd.DataFrame(bn,columns=list(meta)+['start','pot','window','ego_item','invalid_onset','pickup_by','pickup_latency','restored_latency','restored','right_censored'])
    save('bottleneck_events',events)
    for (ego,pid),g in x.groupby(['ego','partner']):
        u=a[(a.ego==ego)&(a.partner==pid)]
        base=dict(ego=ego,partner=pid)
        b=events[(events.ego==ego)&(events.partner==pid)]
        byseed=b.groupby('seed').restored.agg(['sum','count']).reindex(sorted(g.seed.unique()),fill_value=0)
        rng=np.random.default_rng(37202)
        num,den=byseed.values[rng.integers(25,size=(3000,25))].sum(1).T
        lo,hi=np.nanquantile(num/np.where(den==0,np.nan,den),[.025,.975]) if (byseed['count']>0).sum()>=5 else (None,None)
        response.append(base|dict(n=len(b),exposed_seeds=b.seed.nunique(),episodes=b.episode_id.nunique(),censored=b.right_censored.sum(),
            pickups=b.pickup_latency.count(),ego_pickups=b.pickup_by.eq('ego').sum(),resolved=b.restored.sum(),
            resolution=b.restored.mean(),lo=lo,hi=hi,median_pickup=b.pickup_latency.median() if b.pickup_latency.count() else np.nan,median_restored=b.restored_latency.median() if b.restored_latency.count() else np.nan))
        r=g.team_return
        stats=stat(g.groupby('seed').team_return.mean())
        matrix.append(base|stats|dict(episodes=len(g),zero_return=r.eq(0).sum(),episode_median=r.median(),episode_q25=r.quantile(.25),episode_q75=r.quantile(.75),
                           mean_deliveries=g.deliveries.mean(),mean_absolute_return=r.abs().mean()))
        v=g.groupby('seed')[['V','I']].sum().values
        num,den=v[rng.integers(25,size=(3000,25))].sum(1).T
        lo,hi=np.nanquantile(num/np.where(den==0,np.nan,den),[.025,.975])
        for t in T:
            z=u[u.task==t];ok=z[z.end=='complete']
            info.append(base|dict(task=t,attempts=len(z),completed=len(ok),transfers=z.end.eq('counter_exit').sum(),
                censored=z.end.eq('right_censored').sum(),completion=divide(len(ok),z.end.ne('right_censored').sum()),
                role_share=divide(len(z),len(u)),duration=ok.duration.median() if len(ok) else np.nan,path_efficiency=ok.path_efficiency.median() if len(ok) else np.nan,
                invalid_per_attempt=z.invalid_steps.mean(),B=divide(g.V.sum(),g.I.sum()),B_lo=lo,B_hi=hi,invalid_per100=g.V.sum()/200,
                **g[['I','V','allowed','full_pot','full_opps','dish_incomplete_pot','dish_opps']].sum().to_dict()))
    save('partner_characterization',pd.DataFrame(info).merge(paired,how='left'))
    save('ego_partner_matrix',matrix);save('response_latency',response)
    delta=[];effects=[];summary=[]
    for ego,g in x.groupby('ego'):
        for m in ['team_return','deliveries','B','full_opps','dish_opps']+['partner_'+t for t in T]+['ego_'+t for t in T]+['share_'+t for t in T]:
            wide=g.pivot(index=['seed','seat'],columns='partner',values=m)
            gap=wide[pair[0]]-wide[pair[1]]
            block=gap.groupby(level=0).mean()
            effects.append(dict(ego=ego,metric=m,abs_mean_difference=abs(block.mean()),mean_absolute_paired_gap=block.abs().mean(),**stat(block)))
            if m=='team_return':
                for idx,v in gap.items():delta.append(dict(ego=ego,seed=idx[0],seat=idx[1],low=wide.loc[idx,pair[0]],high=wide.loc[idx,pair[1]],delta=v))
            for pid,h in g.groupby('partner'):
                summary.append(dict(ego=ego,partner=pid,metric=m,observed=h[m].count(),missing=h[m].isna().sum(),**stat(h.groupby('seed')[m].mean())))
    d=pd.DataFrame(delta)
    save('paired_return_differences',d)
    w=d.groupby(['seed','ego']).delta.mean().unstack()
    w['sensitivity']=w.sp1-w.fcp2
    save('paired_seed_blocks',w.reset_index())
    effects.append(dict(ego='sp1 - fcp2',metric='team_return',abs_mean_difference=abs(w.sensitivity.mean()),mean_absolute_paired_gap=w.sensitivity.abs().mean(),**stat(w.sensitivity)))
    save('ego_sensitivity',effects);save('behavior_summary',summary)
    print('episodes',len(x),'bottlenecks',len(events))
if __name__=='__main__':main()
