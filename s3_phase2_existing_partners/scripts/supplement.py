"""Paired checkpoint sensitivity, matched durations and equal-length windows."""
from analyze import *
def load(f):return pd.read_csv(O/(f+'.csv'))
x=load('partner_metrics')
meta=x[['policy_id','group','primary','lineage']]
event=load('invalid_interaction_events')
ep=load('episode_metrics')
task=pd.concat([pd.read_csv(D/f'{s}_tasks.csv') for s in 'HRJ']).merge(meta)
task=task[task.acquired & task.origin.ne('X')]
done=task[task.end.eq('complete')]
a=done[done.primary].copy()
pose=['task','start_xy','start_dir','dest']
def check_equal(a,keys):
    z=a.groupby(keys).agg(n=('start','size'),units=('policy_id','nunique'),low=('invalid_steps','min'),high=('invalid_steps','max')).reset_index()
    return z[z.n>1]
equal=check_equal(a,['group']+pose+['duration'])
save('equal_duration',equal)
within=check_equal(a,['group','policy_id']+pose+['duration'])
save('equal_duration_within',within)
# Hold seed, seat, reference and task fixed. Compare successful trips to the same endpoint.
r=ep[ep.source.eq('R')].copy()
for k in ['full_pot','dish_incomplete_pot']:
    r[k]=r.episode_id.map(event[event.kind==k].groupby('episode_id').size()).fillna(0)/r.interactions.replace(0,np.nan)
r['side']=r.policy_id.str.split('_').str[-1]
b=done[done.source=='R'].copy()
b['side']=b.policy_id.str.split('_').str[-1]
rows=[]
def matched(frame,keys,m,scope,t):
    for fam,g in r.groupby('lineage'):
        idx=['seed','partner_id','player_index']+keys
        f=frame[frame.lineage==fam]
        w=f.pivot_table(index=idx,columns='side',values=m).reindex(columns=['mid','final']).dropna()
        diff=w.final-w.mid
        z=diff.groupby(level=0).agg(['sum','size'])
        lo,hi=ci_ratio(z.rename_axis('cluster'),'sum','size')
        rows.append(dict(lineage=fam,distinct=g.weight.nunique()==2,scope=scope,task=t,metric=m,matched=len(w),seeds=len(z),
                        mid=w.mid.mean(),final=w.final.mean(),delta=diff.mean(),lo=lo,hi=hi))
for k in ['full_pot','dish_incomplete_pot']:matched(r,[],k,'per_interaction','all')
for t,g in b.groupby('task'):
    for m in ['duration','path_efficiency','invalid_steps']:
        matched(g,pose,m,'pose',t)
        matched(g,pose+['start_pots'],m,'pose_load',t)
c=pd.DataFrame(rows)
save('checkpoint_context',c)
rows=[]
for k,g in c[c.distinct].groupby(['scope','task','metric']):
    v=g.delta.dropna().to_numpy()
    ci=interval(np.random.default_rng(SEED).choice(v,(N,len(v))).mean(1)) if len(v)>=4 else [None,None]
    rows.append(dict(scope=k[0],task=k[1],metric=k[2],n=len(v),pairs=g.matched.sum(),positive=sum(v>0),negative=sum(v<0),
                     delta=v.mean() if len(v) else None,lo=ci[0],hi=ci[1]))
save('checkpoint_context_summary',rows)
# Exclude inter-window gaps, and use the max run within each 400-step window.
e=event[event.primary].copy()
e['window']=e.timestep//400
idx=['policy_id','episode_id','window']
e['gap400']=e.groupby(idx).timestep.diff()
e['run']=e.gap400.ne(1).cumsum()
w=e.groupby(idx).agg(invalid=('run','size'),median_gap=('gap400','median'))
w['max_run']=e.groupby(idx+['run']).size().groupby(level=[0,1,2]).max()
allwin=ep[ep.primary][['policy_id','episode_id','group','steps']].copy()
allwin=allwin.loc[allwin.index.repeat(allwin.steps//400)]
allwin['window']=allwin.groupby(['policy_id','episode_id']).cumcount()
w=allwin.join(w,on=idx).fillna({'invalid':0,'max_run':0})
save('temporal_400',w)
u=w.groupby(['group','policy_id']).agg(windows=('steps','size'),max_run=('max_run','median'),gap=('median_gap','median'),
                         with_gap=('median_gap','count'),fraction_any=('invalid',lambda x:x.gt(0).mean())).reset_index()
save('temporal_400_units',u)
# Range addition versus R. Separate BC from the other lineages.
dist=[]
for t in tasks:
    fields=[t+'_duration','invalid_rate']
    h=x[x.source=='H'].dropna(subset=fields)
    scale=h[fields].quantile(.75)-h[fields].quantile(.25)
    for _,v in h.iterrows():
        row=dict(task=t,human=v.policy_id)
        for group,y in x[x.primary & x.source.ne('H')].groupby('group'):
            d=(((y[fields]-v[fields].astype(float))/scale)**2).sum(axis=1,min_count=2)**.5
            row[group]=d.min()
        dist.append(row)
save('joint_by_group',dist)
# Per-policy contrasts between fixed reference partners (seats pooled).
refs=[]
for (pid,anchor),g in ep[ep.source!='H'].groupby(['policy_id','partner_id']):
    row=dict(policy_id=pid,reference=anchor,group=g.group.iloc[0],primary=g.primary.iloc[0])|b_metrics(g)
    for t in tasks:
        f=task[(task.policy_id==pid)&(task.partner_id==anchor)&(task.task==t)]
        summary=task_summary(f)
        for k in ['duration','completions','path_efficiency','completion_rate']:row[t+'_'+k]=summary[k]
    refs.append(row)
save('reference_pooled',refs)
print(equal.assign(varies=equal.low!=equal.high).groupby('group').varies.agg(['size','sum']))
print(within.assign(varies=within.low!=within.high).groupby('group').varies.agg(['size','sum']))
print(u.groupby('group')[['max_run','gap','fraction_any']].median())
# Pooled opportunity rates with all rows from an actor family resampled together.
rows=[]
for group,g in ep[ep.primary].groupby('group'):
    by=g.groupby('lineage')[['invalid','interactions','allowed_invalid','allowed_hits']].sum()
    draws=by.to_numpy()[np.random.default_rng(SEED).integers(len(by),size=(N,len(by)))].sum(1)
    for label,i in [('all',0),('permitted',2)]:
        num,den=by.sum().to_numpy()[i:i+2]
        lo,hi=interval(draws[:,i]/np.where(draws[:,i+1]>0,draws[:,i+1],np.nan)) if len(by)>=4 else [None,None]
        rows.append(dict(group=group,scope=label,blocks=len(by),numerator=num,denominator=den,rate=num/den,lo=lo,hi=hi))
save('pooled_intervals',rows)
# Sample-size sensitivity for observed task medians.
rows=[]
for t in tasks:
    h=x[x.source=='H'].dropna(subset=[t+'_duration'])
    for threshold in [1,5,10]:
        obs=h[h[t+'_completions']>=threshold]
        for label,y in subsets(x):
            z=y[y[t+'_completions']>=threshold][t+'_duration']
            if not len(z):continue
            rows.append(dict(task=t,threshold=threshold,pool=label,units=len(z),humans=len(obs),minimum=z.min(),maximum=z.max(),
                            covered=obs[t+'_duration'].between(z.min(),z.max()).sum()))
save('range_sensitivity',rows)
