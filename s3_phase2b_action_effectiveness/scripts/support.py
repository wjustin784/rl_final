from analyze_joint_coverage import *
import sys
expanded='all' in sys.argv
out=B4 if expanded else B1
src=['H','R','J']+(['BC','SP'] if expanded else [])
folders=[B1,B3] if expanded else [B1]
c=pd.concat([pd.read_csv(o/(o.name+'_context_support.csv')) for o in folders])
p=pd.concat([pd.read_csv(o/(o.name+'_behavior_profiles.csv')) for o in folders]).set_index('policy_id')
cl=pd.concat([pd.read_csv(D/f'clock_{s}.csv') for s in src])
def clocks(g):
    return g.groupby('policy_id')[['gap','active','interactions']].median()
w=cl[cl.within].groupby(['policy_id','episode_id','window'])[['gap','active','interactions']].median().reset_index()
m=p[['source','group','lineage','interval']].join(clocks(cl)).join(clocks(w).add_suffix('_400')).join(w.groupby('policy_id').size().rename('windows_with_gap'))
assert np.allclose(m.interval,m.gap,equal_nan=True)
assert np.allclose(m.loc[metadata().index,'gap_400'],read('temporal_400_units').set_index('policy_id').loc[metadata().index,'gap'],equal_nan=True)
save(out/'temporal_clocks.csv',m.reset_index())
def distribution(g):
    print(g.groupby('source')[['gap','active','interactions','gap_400','active_400','interactions_400']].max().to_string())
    h=g[g.source=='H'];a=g[g.source!='H']
    print('above', (h.iloc[:,4:10]>a.iloc[:,4:10].max()).sum())
distribution(m)
h=c[c.group=='H']
rows=[]
for group,y in c[c.group!='H'].groupby('group'):
    z=h.merge(y,how='left',on=cols,suffixes=('_H','_pool'))
    z['pool']=group
    z['structural']=~z.zsc_allowed & (group in ('R','SP'))
    z['absent']=z.steps_pool.isna()
    z['common']=z.support_H&z.support_pool.eq(True)
    z['delta']=z.p_invalid_step_pool-z.p_invalid_step_H
    z['exposure_ratio']=(z.steps_pool/y.steps.sum())/(z.steps_H/h.steps.sum())
    z['category']=np.select([z.structural,z.absent|(z.steps_pool<100),z.common],['Structural Gap','Context Distribution Gap','Behavioral comparison'],'Insufficient Evidence')
    rows.append(z)
s=pd.concat(rows)
save(out/'common_cells.csv',s)
L=[]
for group,z in s.groupby('pool'):
    for scope,t in [('all',z),('allowed',z[z.zsc_allowed])]:
        r=t[t.common]
        L.append(dict(group=group,scope=scope,common=len(r),human_steps=r.steps_H.sum(),human_invalid=r.invalid_H.sum(),human_hits=r.hits_H.sum(),agent_steps=r.steps_pool.sum(),agent_hits=r.hits_pool.sum(),agent_invalid=r.invalid_pool.sum(),human_per_step=ratio(r.invalid_H.sum(),r.steps_H.sum()),pool_std_per_step=ratio((r.steps_H*r.p_invalid_step_pool).sum(),r.steps_H.sum()),human_per_hit=ratio(r.invalid_H.sum(),r.hits_H.sum()),pool_std_per_hit=ratio((r.hits_H*r.p_invalid_hit_pool).sum(),r.hits_H.sum())))
save(out/'common_standardized.csv',L)
hc=pd.read_csv(B1/'individual_contexts.csv').query("group=='H' and invalid>0")
a=hc.merge(s[cols+['pool','category','exposure_ratio','delta']],on=cols)
save(out/'human_gap_cells.csv',a)
save(out/'gap_categories.csv',a.groupby(['policy_id','pool','category']).invalid.sum().reset_index())
if expanded:
    # Hold cell selection fixed across the unmasked learned sources.
    shared=c[c.group.isin(['H','J learned','BC']) & c.support].groupby(cols).size()
    cells=shared[shared==3].reset_index()[cols]
    frame=c.merge(cells,on=cols)
    target=frame[frame.group=='H'][cols+['steps','hits']].rename(columns={'steps':'w','hits':'hw'})
    def std(z):
        rows=[]
        for name,b in z.merge(target,on=cols).groupby('group'):
            rows.append(dict(group=name,cells=len(b),human_steps=b.w.sum(),steps=b.steps.sum(),invalid=b.invalid.sum(),per_step=np.average(b.p_invalid_step,weights=b.w),per_hit=np.average(b.p_invalid_hit,weights=b.hw),interact=np.average(b.p_interact,weights=b.w)))
        return rows
    save(B4/'fixed_common.csv',std(frame))
    by=pd.concat([pd.read_csv(i/'individual_contexts.csv') for i in [B1,B3]])
    rows=[]
    for pid,a in by.merge(cells,on=cols).groupby('policy_id'):
        if len(a)==len(cells) and a.steps.min()>=100:
            rows.append(dict(policy_id=pid,**std(a)[0]))
    save(B4/'fixed_common_policies.csv',rows)
