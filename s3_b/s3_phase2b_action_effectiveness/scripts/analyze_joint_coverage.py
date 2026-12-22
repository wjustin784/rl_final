from shared import *
from scipy.spatial.distance import cdist
types=read('invalid_types').columns[1:].tolist()
groups={'F':['invalid_rate','invalid_per100'],'D':types,'T':['interval','run_length'],'O':['restricted_steps','restricted_hits','allowed_interactions','pot_exposure'],'P':['repeat','valid_step10','valid_active10','self_10','valid_interaction1']}
sets={'FD':'FD','FT':'FT','DT':'DT','full':'FDTO','post':'P','type':'D','temporal':'T','extended':'FDTOP','withoutO':'FDT'}
cols=['held','tile','object_state','zsc_allowed']
def rates(x):
    return x.assign(p_interact=x.hits/x.steps,p_invalid_hit=x.invalid/x.hits,p_invalid_step=x.invalid/x.steps)
def profiles(meta,src,e,out):
    c=pd.concat([pd.read_csv(D/f'contexts_{i}.csv') for i in src]).join(meta[['group','source']],on='policy_id')
    assert c.groupby('policy_id').invalid.sum().eq(meta.invalid).all()
    c['restricted_steps']=c.steps*(~c.zsc_allowed)
    c['restricted_hits']=c.hits*(~c.zsc_allowed)
    c['allowed_interactions']=c.hits*c.zsc_allowed
    c['pot_exposure']=c.steps*(c.tile=='P')
    x=meta['source group lineage episodes steps interactions invalid invalid_rate invalid_per100 interval run_length longest_run'.split()].copy()
    x=x.join(c.groupby('policy_id')[groups['O']].sum().div(x.steps,axis=0))
    y=pd.crosstab(e.policy_id,e.kind).reindex(index=x.index,columns=types,fill_value=0)
    assert y.sum(1).eq(x.invalid).all()
    x=x.join(y.div(x.invalid,axis=0)).join(e.groupby('policy_id')[groups['P']].mean())
    save(out/(out.name+'_behavior_profiles.csv'),x.reset_index())
    save(out/'individual_contexts.csv',rates(c))
    v=c.groupby(['group']+cols)['steps hits invalid active'.split()].sum().reset_index()
    if out==B1:
        ref=read('mask_opportunities')
        for col in ['steps','hits','invalid']:
            assert v.groupby('group')[col].sum().eq(ref.groupby('group')[col].sum()).all()
    u=rates(v)
    u['support']=(u.steps>=config(1)['common_min_steps'])&(u.hits>=config(1)['common_min_hits'])
    u['H_support']=u.set_index(cols).index.isin(u.query("group=='H' and support").set_index(cols).index)
    save(out/(out.name+'_context_support.csv'),u)
    return x
def matrices(x,key,metric,weight=None):
    gs=sets[key];z=x.dropna(subset=sum([groups[g] for g in gs],[]))
    h=z[z.source=='H'];d=0;w=0
    for g in gs:
        a,b=h[groups[g]],z[groups[g]]
        if g=='D' and metric=='JS':
            m=cdist(a,b,'jensenshannon')/np.sqrt(np.log(2))
        else:
            sd=x[x.source=='H'][groups[g]].std().replace(0,1)
            l1=metric=='L1'
            m=cdist(a/sd,b/sd,'cityblock' if l1 else 'euclidean')/(len(sd) if l1 else np.sqrt(len(sd)))
        f=(weight or {}).get(g,1)
        d+=m*f;w+=f
    dist=pd.DataFrame(d/w,index=h.index,columns=z.index)
    assert np.isfinite(dist).all().all()
    return dist.mask(h.lineage.values[:,None]==z.lineage.values[None,:])
def nearest(x,pools,out):
    rows=[];summ=[]
    for key in sets:
        for metric in config(1)['metrics']:
            weights=[{}]+([{g:f} for g in sets[key] for f in [.5,2]] if key=='full' else [])
            for w in weights:
                d=matrices(x,key,metric,w)
                base=d[d.index].min(axis=1)
                for pool,sources in dict(H=['H'],**pools).items():
                    a=d.loc[:,d.columns.isin(x.index[x.source.isin(sources)])]
                    m=a.min(axis=1)
                    info=dict(profile=key,metric=metric,weight=str(w),pool=pool)
                    r=pd.DataFrame(dict(human=d.index,nearest=a.idxmin(axis=1),distance=m,human_reference=base,lineage=x.loc[d.index,'lineage'])).assign(**info)
                    for q in config(1)['operating_percentiles']:
                        cut=base.quantile(q/100);hit=m<=cut
                        r[f'covered{q}']=hit
                        summ.append(info|dict(q=q,cut=cut,n=len(m),excluded_H=36-len(m),policies=a.shape[1],excluded=sum(x.source.isin(sources))-a.shape[1],covered=hit.sum(),missing_dyads=r.lineage[~hit].nunique(),median=m.median(),mean=m.mean()))
                    rows.append(r)
    v=pd.concat(rows,ignore_index=True);s=pd.DataFrame(summ)
    save(out/(out.name+'_pool_coverage.csv'),s)
    return v,s
if __name__=='__main__':
    e=pd.read_csv(B2/'b2_post_invalid_events.csv',low_memory=False)
    x=profiles(metadata(),'HRJ',e,B1)
    marg=read('range_coverage')
    save(B1/'marginals.csv',marg[marg.metric.isin(['invalid_rate','invalid_per100','interval','longest_run','conditional_rate'])])
    v,s=nearest(x,{'R':['R'],'J':['J'],'R+J':['R','J']},B1)
    save(B1/'b1_joint_coverage.csv',v)
    save(B1/'b1_human_reference_distances.csv',v[v.pool=='H'])
    a=v.query("profile=='full' and weight=='{}' and metric=='L2' and pool!='H' and not covered90").copy()
    a['blocked_V']=a.human.map(metadata().forbidden_invalid)
    a['R_structural']=a.blocked_V.gt(0)&a.pool.eq('R')
    a['interval_above']=a.apply(lambda r:x.loc[r.human,'interval']>x[x.source.isin(r.pool.split('+'))].interval.max(),axis=1)
    save(B1/'b1_uncovered_human_profiles.csv',a.merge(x,left_on='human',right_index=True))
    x=x.join(read('temporal_400_units').set_index('policy_id')[['gap','with_gap']])
    h=x[x.source=='H'].copy();other=x[x.source!='H']
    for k in ['interval','gap']:
        h['above_'+k]=h[k]>other[k].max()
    save(B1/'timing.csv',h.reset_index())
    j=s.query("profile=='full' and weight=='{}' and q==90 and pool=='R+J'")
    z=h[h.above_gap&h.above_interval]
    ans=dict(joint=bool(((j.n-j.covered>=5)&(j.missing_dyads>=4)).all()),timing_people=len(z),timing_dyads=z.lineage.nunique())
    ans['pass']=ans['joint'] or (len(z)>=5 and z.lineage.nunique()>=4)
    print(j.to_string(index=False),ans)
    (M/'gate1.json').write_text(json.dumps(ans,indent=2))
