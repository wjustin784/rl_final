"""Equal-window sensitivity. Comparisons of noisy short records are not estimates of policy means."""
from shared import *
a=pd.read_csv(B4/'temporal_clocks.csv').set_index('policy_id')
n=3000;rng=np.random.default_rng(21645)
base=read('temporal_400')
ep=pd.read_csv(B3/'b3_episode_metrics.csv')
ep['window']=0
records=pd.concat([base,ep])[['policy_id','episode_id','window']]
g=pd.concat([pd.read_csv(D/f'clock_{s}.csv') for s in ['H','R','J','BC','SP']])
ids=['policy_id','episode_id','window']
records=records.join(g[g.within].groupby(ids)[['gap','active','interactions']].median(),on=ids)
records=records[records.policy_id.isin(a.index)]
h=records[records.policy_id.isin(a.query("source=='H'").index)]
rows=[]
import warnings
for length in sorted(h.groupby('policy_id').size().unique()):
    simulated={}
    for pid,v in records[~records.policy_id.isin(h.policy_id)].groupby('policy_id'):
        idx=rng.random((n,len(v))).argsort(1)[:,:length]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            simulated[pid]=np.nanmedian(v[['gap','active','interactions']].values[idx],axis=1)
    for pool,src in [('P1',['R','J']),('Pall',['R','J','SP','BC'])]:
        z=np.stack([w for pid,w in simulated.items() if a.loc[pid,'source'] in src])
        mx=np.nanmax(z,axis=0)
        for pid,f in h.groupby('policy_id'):
            if len(f)!=length:continue
            for j,metric in enumerate(['gap','active','interactions']):
                obs=a.loc[pid,metric+'_400']
                rows.append(dict(human=pid,pool=pool,windows=length,with_gap=f.gap.count(),metric=metric,observed=obs,draws=n,estimable_policies=np.isfinite(z[:,:,j]).sum(0).mean(),p_above_all=(mx[:,j]<obs).mean() if pd.notna(obs) else None,median_max=np.median(mx[:,j])))
save(B4/'equal_windows.csv',rows)
print(pd.DataFrame(rows).groupby(['pool','metric']).p_above_all.agg(['mean',lambda s:(s>.9).sum()]))
# Restrict to event-rich people with human-scale calibration held fixed.
v=pd.read_csv(B4/'b4_per_human_improvement.csv').query("pool=='Pall' and profile in ['post','full','type']")
v['invalid']=v.human.map(metadata().invalid)
r=[]
for k in [1,3,5,10]:
    for key,x in v[v.invalid>=k].groupby('profile'):
        r.append(dict(profile=key,min_events=k,n=len(x),dyads=x.lineage.nunique(),P1=x.covered90_P1.sum(),Pall=x.covered90.sum(),median_gain=x.gain.median()))
save(B4/'min_events.csv',r)
