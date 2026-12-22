"""Descriptive estimates, blocked bootstrap and conditional comparisons."""
import json,sys
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
P=Path('s3_phase2_existing_partners')
D=P/'data/raw'
O=P/'results'
M=P/'manifests'
N=3000
SEED=21645
idcol='policy_id'
tasks=['onion','plate','soup']
def save(name,v):pd.DataFrame(v).to_csv(O/(name+'.csv'),index=False)
def read(k):
    return pd.concat([pd.read_csv(D/f'{s}_{k}.csv',keep_default_na=True) for s in sources],ignore_index=True)
def div(a,b):return a/b if b else np.nan
def stats(x):
    z=pd.Series(x,dtype=float).dropna()
    if len(z)==0:return [np.nan]*3
    return list(np.quantile(z,[.25,.5,.75]))
def interval(a):
    arr=np.asarray(a)
    return list(np.nanquantile(arr,[.025,.975])) if np.isfinite(arr).sum()>=N*.8 else [np.nan]*2
def rho(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    if valid.sum()<3 or len(set(x[valid]))<2 or len(set(y[valid]))<2:return np.nan
    return spearmanr(x[valid],y[valid]).statistic
def boot_rows(x,labels):
    # Rows from a dyad, R family or J run stay together.
    k,indices=np.unique(labels,return_inverse=True)
    if len(k)<4:return None
    idx=np.random.default_rng(SEED).integers(0,len(k),size=(N,len(k)))
    lookup=[np.where(indices==j)[0] for j in range(len(k))]
    width=max(map(len,lookup))
    pad=np.full((len(k),width),len(x),int)
    for i,v in enumerate(lookup):pad[i,:len(v)]=v
    return np.r_[np.asarray(x,float),np.nan][pad[idx].reshape(N,-1)]
def ci_ratio(f,num,den):
    z=f.groupby('cluster')[[num,den]].sum()
    if len(z)<5:return [np.nan]*2
    a=z.to_numpy()[np.random.default_rng(SEED).integers(len(z),size=(N,len(z)))].sum(1)
    return interval(a[:,0]/np.where(a[:,1]==0,np.nan,a[:,1]))
def task_summary(x,clustered=False):
    y=x[x.acquired]
    done=y[y.end=='complete']
    exited=(y.end=='counter_exit').sum()
    n=len(done)+exited
    q=dict(attempts=len(y),completions=len(done),counter_exits=exited,left_censored=(~x.acquired).sum(),
           right_censored=(y.end=='right_censored').sum(),completion_rate=div(len(done),n),
           abandonment_rate=div(exited,n),completion_all=div(len(done),len(y)),zero_movement=(done.distance==0).sum())
    for field in ['duration','distance','shortest','path_efficiency','speed_efficiency','excess','action_bound','invalid_steps','stays']:
        q[field+'_q25'],q[field],q[field+'_q75']=stats(done[field])
    if clustered:
        cols=['completed','observed','time_sum','eff_sum','eff_n']
        by=y.assign(completed=y.end=='complete',observed=y.end!='right_censored',
                    time_sum=y.duration.where(y.end=='complete',0),eff_sum=y.path_efficiency.fillna(0),eff_n=y.path_efficiency.notna())
        # Map seed-level totals to all observed seeds, including seeds without a task.
        agg=by.groupby('cluster')[cols].sum().reindex(cluster_keys,fill_value=0)
        for target,a,b in [('completion_rate','completed','observed'),('mean_steps','time_sum','completed'),('mean_path','eff_sum','eff_n')]:
            q[target]=div(agg[a].sum(),agg[b].sum())
            q[target+'_lo'],q[target+'_hi']=ci_ratio(agg,a,b)
    return q
def b_metrics(x):
    a=x.sum(numeric_only=True)
    hits=a.interactions
    return dict(episodes=len(x),steps=a.steps,interactions=hits,invalid=a.invalid,invalid_rate=div(a.invalid,hits),
        strict_rate=div(a.strict,hits),broad_rate=div(a.invalid+a.waiting+a.contested,hits),
        invalid_per100=100*a.invalid/a.steps,interaction_per100=100*hits/a.steps,
        stay_rate=a.stay/a.steps,blocked_rate=a.blocked/a.steps,collision_rate=a.collision/a.steps,
        turn_rate=a.wall_turn/a.steps,move_per100=100*a.moved/a.steps,conditional_rate=div(a.allowed_invalid,a.allowed_hits),
        allowed_hits=a.allowed_hits,allowed_invalid=a.allowed_invalid,forbidden_interactions=hits-a.allowed_hits,
        forbidden_invalid=a.invalid-a.allowed_invalid,cooking_wait=a.waiting,contested=a.contested,
        zero_interact_episodes=(x.interactions==0).sum())
def summarize():
    global cluster_keys
    rows=[];sub=[];refs=[];sensitivity=[]
    for name,x in ep.groupby(idcol):
        info=x.iloc[0]
        meta=dict(source=info.source,policy_id=name,group=info['group'],lineage=info.lineage,
                  primary=info.primary,weight=info.weight)
        z=tt[tt.policy_id==name];ev=errors[errors.policy_id==name];r=runs[runs.policy_id==name]
        cluster_keys=x.cluster.unique()
        row=meta|b_metrics(x)
        for metric,num,den in [('invalid_rate','invalid','interactions'),('stay_rate','stay','steps'),('blocked_rate','blocked','steps')]:
            row[metric+'_lo'],row[metric+'_hi']=ci_ratio(x,num,den)
        for label,v in [('run_length',r.length),('interval',ev.gap)]:
            row[label+'_q25'],row[label],row[label+'_q75']=stats(v)
            row[label+'_n']=v.count()
        row['longest_run']=r.length.max()
        for task in tasks:
            t=z[z.task==task]
            standard=t[t.origin!='X']
            summary=task_summary(standard,True)
            sub.append(meta|dict(task=task,restriction=('outside_role' if (name==onion_only and task!='onion') or
                                                        (name==plate_only and task=='onion') else 'in_scope'))|summary)
            for col in ['duration','path_efficiency','completion_rate','excess','attempts','completions']:
                row[task+'_'+col]=summary[col]
            sensitivity.append(meta|dict(task=task,definition='including_counter_pickups')|task_summary(t))
        rows.append(row)
        if info.source!='H':
            for (ref,seat),xx in x.groupby(['partner_id','player_index']):
                for task in tasks:
                    zz=z[(z.partner_id==ref)&(z.player_index==seat)&(z.task==task)&(z.origin!='X')]
                    refs.append(meta|dict(reference=ref,seat=seat,task=task)|b_metrics(xx)|task_summary(zz))
    save('partner_metrics',rows);save('subtask_metrics',sub);save('reference_sensitivity',refs)
    save('task_definition_sensitivity',sensitivity)
    return pd.DataFrame(rows),pd.DataFrame(sub)
def summarize_groups(partners,sub):
    summary=[];corr=[]
    for group,x in partners[partners.primary].groupby('group'):
        for task,z in [('all',x)]+[(task,sub[(sub.group==group)&sub.primary&(sub.task==task)&(sub.restriction=='in_scope')]) for task in tasks]:
            fields=['invalid_rate','invalid_per100','strict_rate','broad_rate','conditional_rate','stay_rate','blocked_rate',
                    'collision_rate','interval','run_length','longest_run'] if task=='all' else ['duration','distance','shortest','path_efficiency','speed_efficiency','excess','completion_rate','abandonment_rate']
            for field in fields:
                vals=z[field]
                lo,med,hi=stats(vals)
                boot=boot_rows(vals,z.lineage)
                ci=interval(np.nanmedian(boot,axis=1)) if boot is not None else [None,None]
                summary.append(dict(group=group,task=task,metric=field,n=vals.count(),missing=vals.isna().sum(),
                          blocks=z.lineage.nunique(),q25=lo,median=med,q75=hi,ci_low=ci[0],ci_high=ci[1],minimum=vals.min(),maximum=vals.max()))
            if task=='all':continue
            for a in ['duration','path_efficiency','excess']:
                for b in ['invalid_rate','strict_rate','conditional_rate']:
                    both=z[[idcol,'lineage',a]].merge(x[[idcol,b]]).dropna()
                    v=both[a].to_numpy();u=both[b].to_numpy()
                    point=rho(v,u)
                    ci=[None,None]
                    if np.isfinite(point) and both.lineage.nunique()>=5:
                        vb=boot_rows(v,both.lineage);ub=boot_rows(u,both.lineage)
                        # Re-rank after resampling, including ties.
                        vr=pd.DataFrame(vb).rank(axis=1);ur=pd.DataFrame(ub).rank(axis=1)
                        ci=interval(vr.corrwith(ur,axis=1))
                    corr.append(dict(group=group,task=task,A=a,B=b,n=len(both),blocks=both.lineage.nunique(),
                                     rho=point,lo=ci[0],hi=ci[1]))
    save('group_summary',summary);save('ab_correlation',corr)
def opportunities():
    c=read('opportunities').merge(meta,on=idcol)
    c=c[c.primary]
    key=['context','tile','item','zsc_allowed']
    g=c.groupby(['group']+key,as_index=False)[['steps','active','hits','invalid']].sum()
    shared=g.pivot(index=key,columns='group',values='active').fillna(0)
    common=(shared.H>=100)&(shared.R>=100)&shared.index.get_level_values('zsc_allowed')
    ids=shared.index[common]
    g['common']=g.set_index(key).index.isin(ids)
    g['rate']=g.invalid/g.hits.replace(0,np.nan)
    g['invalid_per_active']=g.invalid/g.active.replace(0,np.nan)
    save('mask_opportunities',g)
    rows=[]
    for label,x in g.groupby('group'):
        for typ,z in [('actual',x),('would_block',x[~x.zsc_allowed]),('permitted',x[x.zsc_allowed]),('common100',x[x.common])]:
            v=z[['steps','active','hits','invalid']].sum()
            row=dict(group=label,scope=typ,**v.to_dict(),invalid_rate=div(v.invalid,v.hits),invalid_per_active=div(v.invalid,v.active))
            if typ=='common100' and len(z)==len(ids) and (z.active>0).all():
                row['standardized']=np.average(z.set_index(key).loc[ids,'invalid_per_active'],weights=shared.loc[ids,'H'])
            rows.append(row)
    save('mask_summary',rows)
    e=errors.merge(meta,on=idcol)
    save('invalid_interaction_events',e)
    counts=e.groupby([idcol,'kind']).size().unstack(fill_value=0).reindex(meta.policy_id,fill_value=0)
    save('invalid_types',counts.reset_index())
    save('type_by_group',e[e.primary].groupby(['group','kind']).size().rename('count').reset_index())
def checkpoint(partners):
    pairs=[];totals=[]
    for line,x in ep[ep.source=='R'].groupby('lineage'):
        pids=x.policy_id.unique()
        ids=[next(y for y in pids if y.endswith(s)) for s in ['mid','final']]
        distinct=x.weight.nunique()>1
        def contrast(metric,task,frame):
            wide=frame.pivot_table(index=['cluster','partner_id','player_index'],columns=idcol,values=metric).reindex(columns=ids).dropna()
            dif=wide.iloc[:,1]-wide.iloc[:,0]
            a=dif.groupby(level=0).agg(['sum','size'])
            lo,hi=ci_ratio(a,'sum','size')
            pairs.append(dict(lineage=line,mid=ids[0],final=ids[1],distinct_weights=distinct,chronology='Unverified',
                    selection_return='Unknown',task=task,metric=metric,pairs=len(wide),clusters=len(a),mid_mean=wide.iloc[:,0].mean(),
                    final_mean=wide.iloc[:,1].mean(),final_minus_mid=dif.mean(),ci_low=lo,ci_high=hi))
        x=x.copy()
        x['invalid_rate']=x.invalid/x.interactions.replace(0,np.nan)
        for m,num in [('stay_rate','stay'),('blocked_rate','blocked'),('collision_rate','collision')]:x[m]=x[num]/x.steps
        for m in ['invalid_rate','stay_rate','blocked_rate','collision_rate']:contrast(m,'all',x)
        for task in tasks:
            a=tt[tt.policy_id.isin(ids)&(tt.origin!='X')&tt.acquired&(tt.task==task)].copy()
            a['completion']=a.end.eq('complete').astype(float).mask(a.end=='right_censored')
            a.loc[a.end!='complete','duration']=np.nan
            for m in ['duration','path_efficiency','completion','excess']:contrast(m,task,a)
    d=pd.DataFrame(pairs)
    save('checkpoint_comparisons',d)
    for (task,m),x in d[d.distinct_weights].groupby(['task','metric']):
        v=x.final_minus_mid.dropna().to_numpy()
        ci=interval(np.random.default_rng(SEED).choice(v,(N,len(v))).mean(1)) if len(v)>=4 else [None,None]
        totals.append(dict(task=task,metric=m,n=len(v),positive=(v>0).sum(),negative=(v<0).sum(),
                        mean=v.mean() if len(v) else None,lo=ci[0],hi=ci[1]))
    save('checkpoint_summary',totals)
def coverage(x,sub):
    rows=[];common=[]
    for metric in ['invalid_rate','conditional_rate','strict_rate','invalid_per100','stay_rate','blocked_rate',
                   'interval','longest_run']+[a+'_'+b for a in tasks for b in ['duration','path_efficiency','completion_rate','excess']]:
        h=x[x.group=='H'][metric].dropna()
        for label,z in subsets(x):
            v=z[metric].dropna()
            if len(v)==0:continue
            rows.append(dict(metric=metric,pool=label,n=len(v),human=len(h),minimum=v.min(),maximum=v.max(),
                   below=(h<v.min()).sum(),above=(h>v.max()).sum(),inside=h.between(v.min(),v.max()).sum()))
    save('range_coverage',rows)
    # Same source, starting pose, destination and pot load at acquisition.
    zz=tt[(tt.end=='complete')&tt.acquired&(tt.origin!='X')].merge(meta,on=idcol)
    zz=zz[zz.primary]
    for match,cols in [('pose',['task','start_xy','start_dir','dest']),('pose_load',['task','start_xy','start_dir','dest','start_pots'])]:
        table=zz.groupby(cols+['group',idcol]).agg(duration=('duration','median'),invalid=('invalid_steps','mean'),n=('start','size')).reset_index()
        for k,v in table.groupby(cols):
            if 'H' not in set(v.group):continue
            for label,g in v.groupby('group'):
                common.append(dict(match=match,**dict(zip(cols,k)),group=label,units=len(g),attempts=g.n.sum(),
                                   median=g.duration.median(),invalid_steps=g.invalid.median()))
    save('conditional_tasks',common)
    # Joint coverage: for each human report nearest actual partner in two dimensions, in human-IQR units.
    jrows=[]
    for task in tasks:
        col=task+'_duration'
        h=x[x.group=='H'].dropna(subset=[col,'invalid_rate'])
        scale=h[[col,'invalid_rate']].quantile(.75)-h[[col,'invalid_rate']].quantile(.25)
        for label,partners in subsets(x):
            z=partners.dropna(subset=[col,'invalid_rate'])
            if not len(z) or (scale==0).any():continue
            for _,r in h.iterrows():
                dist=np.sqrt((((z[[col,'invalid_rate']]-r[[col,'invalid_rate']].astype(float))/scale)**2).sum(axis=1))
                jrows.append(dict(task=task,pool=label,human=r.policy_id,nearest=z.loc[dist.idxmin(),idcol],distance=dist.min(),
                                 scale_steps=scale.iloc[0],scale_rate=scale.iloc[1]))
    save('joint_coverage',jrows)
def subsets(x):
    for label,groups in [('R',['R']),('J learned',['J learned']),('J scripted',['J scripted']),('J',['J learned','J scripted','J BC']),('R+J',['R','J learned','J scripted','J BC'])]:
        z=x[x.group.isin(groups)&x.primary]
        if len(z):yield label,z
if __name__=='__main__':
    sources=sys.argv[1:] or ['H','R','J']
    ep=read('episodes');tt=read('tasks');errors=read('events');runs=read('runs')
    prior=pd.read_csv(M/'r_checkpoint_metadata.csv').set_index('partner')
    onion_only=plate_only=''
    rows=[]
    if 'J' in sources:
        jdata=json.loads((M/'jax_loaded.json').read_text())['entries']
        jinfo={v[idcol]:v for v in jdata}
    for pid in ep.policy_id.unique():
        primary=True
        if pid.startswith('H'):group='H';lineage=pid[:-1];weight=pid
        elif pid.startswith('bias'):
            group='R';lineage='HSP'+str(prior.loc[pid,'family']);weight=prior.loc[pid,'sha256']
            primary=not (prior.loc[pid,'shared_weight'] and pid.endswith('mid'))
        else:
            v=jinfo[pid];base=v['base']
            group='J BC' if base=='human_proxy' else 'J learned' if v['index'] is not None else 'J scripted'
            weight=v['params_sha256'] or base
            lineage=base
            primary=v['in_bounds'] and weight not in [s['weight'] for s in rows if s['primary']]
            if base=='onion_agent_0':onion_only=pid
            if base=='plate_agent_0':plate_only=pid
        rows.append(dict(policy_id=pid,group=group,lineage=lineage,weight=weight,primary=primary))
    meta=pd.DataFrame(rows)
    ep=ep.merge(meta,on=idcol)
    for data in [ep,tt]:
        data['cluster']=data.seed.where(data.source!='J',data.episode_index).fillna(-1).astype(int)
    assert ep.invalid.sum()==len(errors)==runs.length.sum()
    assert ep[ep.source=='H'].invalid.sum()==207
    save('episode_metrics',ep);save('invalid_runs',runs)
    partners,sub=summarize()
    summarize_groups(partners,sub);opportunities();checkpoint(partners);coverage(partners,sub)
    print(partners.groupby('group').agg(dict(policy_id='size',primary='sum',steps='sum',invalid='sum',interactions='sum')))
