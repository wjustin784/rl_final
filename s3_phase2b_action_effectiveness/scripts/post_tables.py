from shared import *
def summarize(e,out):
    save(out/'b2_post_invalid_events.csv',e)
    e['known_run']=e.retry_length.where(e.run_start&~e.retry_censored)
    axes=[['source'],['group'],['group','kind'],['group','zsc_allowed'],['group','signature'],['policy_id'],['group','partner_id']]
    windows=[];summ=[];changes=[];curves=[]
    for ax in axes:
        g=e.groupby(ax)
        def means(cols):
            df=g[cols].agg(['mean','median','count'])
            df.columns=['_'.join(c) for c in df]
            return g.size().rename('events').to_frame().join(df).reset_index().assign(stratum='+'.join(ax))
        summ.append(means(['repeat','known_run','delay','delay_nonstay','valid_same_target','repeat_censored','valid_censored','run_start']))
        changes.append(means([c for c in e if c.startswith(('self_','teammate_','natural_','stay_'))]))
        for unit,ks in [('step',config(2)['windows']),('active',config(2)['windows']),('interaction',config(2)['interact'])]:
            for k in ks:
                key=unit+str(k)
                v,r=['%s_'%f+key for f in ('valid','repeat')]
                e['complete']=e[v].where(e['available_'+key]==k)
                df=means([v,r,'complete'])
                df.columns=[c.replace(key+'_','_') for c in df]
                windows.append(df.assign(unit=unit,k=k))
    for name,data in zip(['repeat_summary','window_sensitivity','context_change'],[summ,windows,changes]):
        save(out/f'b2_{name}.csv',pd.concat(data))
    for name,x in e.groupby('group'):
        t=x.delay.fillna(x.followup).astype(int)
        surv=1
        for k in range(t.max()+1):
            n=(t>=k).sum();d=(x.delay==k).sum()
            surv*=1-d/n
            curves.append(dict(group=name,k=k,risk=n,valid=d,censored=((t==k)&x.valid_censored).sum(),cumulative=1-surv))
    save(out/'b2_valid_interaction_delay.csv',curves)
    for key in ['next_action','first_change','next_interact_kind']:
        save(out/f'b2_{key}.csv',e.groupby(['group',key],dropna=False).size().reset_index(name='events'))
    stats=[]
    for name,x in e.groupby('group'):
        for col in ['repeat','valid_step10','valid_active10','valid_interaction1','self_10','teammate_10','natural_10']:
            a=x.groupby('lineage')[col].agg(['sum','count']).to_numpy()
            z=a[draws(len(a))].sum(1)
            lo,hi=ci(z[:,0]/np.where(z[:,1],z[:,1],np.nan)) if (a[:,1]>0).sum()>=5 else [None,None]
            stats.append(dict(group=name,metric=col,events=len(x),observed=x[col].count(),blocks=(a[:,1]>0).sum(),estimate=x[col].mean(),lo=lo,hi=hi))
    save(out/'b2_block_summary.csv',stats)
if __name__=='__main__':
    e=pd.concat([pd.read_csv(D/f'events_{s}.csv',low_memory=False) for s in 'HRJ'],ignore_index=True).join(metadata()[['group','lineage']],on='policy_id')
    f=read('invalid_interaction_events').query('primary')
    cols='policy_id episode_id player_index timestep kind zsc_allowed'.split()
    assert len(e.merge(f,on=cols,validate='1:1'))==len(f)==len(e)
    save(B2/'spot_checks.csv',e.groupby(['group','kind','valid_step10'],dropna=False).head(1))
    summarize(e,B2)
