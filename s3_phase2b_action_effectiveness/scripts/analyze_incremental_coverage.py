from analyze_joint_coverage import *
pools={'P0':['R'],'J':['J'],'P1':['R','J'],'R+SP':['R','SP'],'J+BC':['J','BC'],'P4_SP':['R','J','SP'],'P4_BC':['R','J','BC'],'Pall':['R','J','SP','BC']}
def policy_ci(x):
    a=pd.concat([pd.read_csv(Q/f'data/raw/{s}_episodes.csv') for s in 'RJ']+[pd.read_csv(B3/'b3_episode_metrics.csv')])
    b=pd.concat([pd.read_csv(o/'b2_post_invalid_events.csv',usecols=['policy_id','episode_id','repeat','valid_step10']) for o in [B2,B3]])
    agg=b.groupby(['policy_id','episode_id']).agg(retries=('repeat','sum'),next_hits=('repeat','count'),valid=('valid_step10','sum'),available=('valid_step10','count'))
    a=a.join(agg,on=['policy_id','episode_id']);a['unit']=a.episode_index.fillna(a.seed)
    rows=[]
    for pid,g in a[a.policy_id.isin(x.index)].groupby('policy_id'):
        for num,den in [('invalid','interactions'),('retries','next_hits'),('valid','available')]:
            z=g.groupby('unit')[[num,den]].sum().to_numpy()
            u=z[draws(len(z))].sum(1)
            lo,hi=ci(u[:,0]/np.where(u[:,1]>0,u[:,1],np.nan)) if sum(z[:,1]>0)>=5 else (None,None)
            rows.append(dict(policy_id=pid,n=len(g),blocks=len(z),informative=sum(z[:,1]>0),numerator=num,denominator=den,estimate=ratio(*z.sum(0)),lo=lo,hi=hi))
    save(B4/'policy_seed_ci.csv',rows)
def compare(x):
    v,s=nearest(x,pools,B4)
    save(B4/'all_distances.csv',v)
    v=v[(v.metric=='L2')&(v.weight=='{}')]
    v=v.merge(v.query("pool=='P1'")[['human','profile','nearest','distance','covered90']],on=['human','profile'],suffixes=('','_P1'))
    v['gain']=v.distance_P1-v.distance
    save(B4/'b4_per_human_improvement.csv',v)
    save(B4/'b4_remaining_gaps.csv',v.query("pool=='Pall' and not covered90"))
    marg=[];out=[];sens=[];size=[];rng=np.random.default_rng(config(4)['seed']);n=config(4)['bootstrap']
    for pool,sources in pools.items():
        h=x[x.source=='H'];p=x[x.source.isin(sources)]
        for col in sum(groups.values(),[])+['longest_run']:
            y=h[col].dropna();l=p[col].min();u=p[col].max()
            marg.append(dict(pool=pool,feature=col,n=len(y),policies=p[col].count(),minimum=l,maximum=u,inside=y.between(l,u).sum(),below=(y<l).sum(),above=(y>u).sum()))
    for key in sets:
        d=matrices(x,key,'L2')
        cut=d[d.index].min(axis=1).quantile(.9)
        h=x.loc[d.index].lineage
        fam=x.loc[d.columns.difference(d.index)].lineage
        def weights(series):
            labels,c=np.unique(series,return_inverse=True)
            return rng.multinomial(len(labels),np.ones(len(labels))/len(labels),size=n)[:,c]
        hw=weights(h)
        hw=hw/hw.sum(1,keepdims=True)
        fw=pd.concat([pd.DataFrame(weights(z),columns=z.index) for name,z in fam.groupby(x.loc[fam.index,'source'].replace({'BC':'J'}))],axis=1)
        def data(pool):
            ids=fam.index[x.loc[fam.index,'source'].isin(pools[pool])]
            z=d[ids].to_numpy()
            boot=np.where(fw[ids].to_numpy()[:,None,:]>0,z[None,:,:],np.inf).min(2)
            return ids,z,boot
        for pool in pools:
            base={'R+SP':'P0','J+BC':'J','P1':'P0'}.get(pool,'P1')
            ids,z,boot=data(pool)
            _,before,boot0=data(base)
            old=before.min(1);new=z.min(1);delta=old-new
            dg=(hw*(boot0-boot)).sum(1)
            dc=(hw*((boot<=cut).astype(int)-(boot0<=cut))).sum(1)
            lo,hi=ci(dg);cl,ch=ci(dc);hl,hh=ci(hw@delta)
            out.append(dict(profile=key,pool=pool,base=base,n=len(h),dyads=h.nunique(),policies=len(ids),families=fam[ids].nunique(),closer=sum(delta>1e-12),mean_gain=delta.mean(),fixed_pool_lo=hl,fixed_pool_hi=hh,resample_lo=lo,resample_hi=hi,coverage_gain=(new<=cut).mean()-(old<=cut).mean(),cov_lo=cl,cov_hi=ch))
            if pool in ['Pall','P1']:
                for axis,values in [('source',x.source[ids]),('family',fam[ids]),('policy',pd.Series(ids,index=ids))]:
                    for label in values.unique():
                        after=z[:,(values!=label).values].min(1)
                        sens.append(dict(profile=key,pool=pool,axis=axis,removed=label,n=len(h),loss=(after-new).mean(),covered=(after<=cut).sum(),mean=after.mean(),worse=(after>new).sum()))
            if key not in ['full','post','temporal','type']:continue
            for unit in ['policy','family']:
                y=z if unit=='policy' else d[ids].T.groupby(fam[ids]).min().T.to_numpy()
                order=rng.random((n,y.shape[1])).argsort(1)
                best=np.full((n,len(h)),np.inf)
                for i,k in enumerate(order.T,1):
                    best=np.minimum(best,y[:,k].T)
                    prop=(best<=cut).mean(1);avg=best.mean(1)
                    l,u=ci(avg);a,b=ci(prop)
                    size.append(dict(profile=key,pool=pool,unit=unit,size=i,samples=n,humans=len(h),distance=avg.mean(),p025=l,p975=u,coverage=prop.mean(),c025=a,c975=b))
    for name,rows in zip(['incremental_coverage','family_sensitivity','pool_size_sensitivity','marginals'],[out,sens,size,marg]):
        save(B4/f'b4_{name}.csv',rows)
if __name__=='__main__':
    x=pd.concat([pd.read_csv(o/f'{o.name}_behavior_profiles.csv') for o in [B1,B3]]).set_index('policy_id')
    assert x.index.is_unique
    policy_ci(x);compare(x)
