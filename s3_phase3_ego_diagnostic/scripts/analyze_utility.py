"""Paired out-of-fold forecasts. All inputs end immediately before the first target action."""
from gate import P
from gate import verify
from pathlib import Path
import pandas as pd,numpy as np,yaml,json,sys
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from itertools import groupby
O=P/'results/e8'
design=yaml.safe_load((P/'configs/e8_utility_analysis.yaml').read_text())
def save(n,x):pd.DataFrame(x).to_csv(O/(n+'.csv'),index=False)
def build():
    from diagnostic import sequences,P,D,ext,progress,pots,context,SimpleNamespace,pot,cargo
    data=[]
    for info,e,b in sequences():
        i=1-info['seat']
        # From left to right. No future task duration or future destination is read.
        history=[];since=None
        for j,v in enumerate(b):
            s=v['state_before']; kind,ok=context(ext.GRID,SimpleNamespace(state=s),i)
            start=v['task_event'] in ('pickup_onion','pickup_plate','soup_pickup')
            if v['task_event'] in progress and since is not None:history.append((since,j))
            if v['effective_interaction']:since=j if start else None
            v['ctx']=kind
        for h in [design['primary']]+design['sensitivity']:
            for t in range(h,401-h,design['stride']):
                a=b[t-h:t];c=e[t-h:t]
                s=b[t]['state_before'];p=s['players'][i];q=s['players'][1-i]
                food=cargo(p);potstate=[pot(s,k) for k in pots]
                usable=[tuple(k) for k,z in zip(pots,potstate) if z in ['empty','1','2']]
                ready=[tuple(k) for k,z in zip(pots,potstate) if z=='ready']
                goals={'onion':usable,'dish':ready,'soup':[(2,4)]}.get(food,[])
                target={'onion':'placement','dish':'soup_pickup','soup':'delivery'}.get(food) if goals else None
                dist=lambda v:min((ext.shortest(tuple(v['position']),tuple(v['orientation']),k)[0] for k in goals),default=np.nan)
                start=next((k for k in reversed(range(len(a))) if a[k]['effective_interaction']),None)
                elapsed=h-start-1 if start is not None else h if food!='empty' else 0
                recent=[j-k for k,j in history if t-h<=k<j<t]
                d=dist(p)
                old=dist(a[start]['state_after']['players'][i]) if start is not None else dist(a[0]['state_before']['players'][i])
                I=sum(v['action']==5 for v in a)
                labels=[v['invalid_interaction'] for v in a]
                V=sum(labels)
                counts=[len(list(g)) for k,g in groupby(labels) if k]
                row=info|dict(t=t,h=h,task=target or 'ineligible',ego_FCP=int(info['ego']=='fcp2'),episode_fraction=t/400,
                    x=p['position'][0],y=p['position'][1],dx=p['orientation'][0],dy=p['orientation'][1],
                    ego_x=q['position'][0],ego_y=q['position'][1],ego_dx=q['orientation'][0],ego_dy=q['orientation'][1],
                    elapsed=elapsed,elapsed_truncated=int(start is None and food!='empty'),
                    completed_n=len(recent),duration=np.mean(recent) if recent else np.nan,shortest=d,path_progress=old-d,
                    moved=sum(v['position_before']!=v['position_after'] for v in a),
                    blocked=sum(v['blocked_movement'] for v in a),stay=sum(v['stay'] for v in a),
                    I=I,allowed=sum(v['zsc_interact_allowed'] for v in a),
                    full_opps=sum(v['ctx']=='full_pot' for v in a),dish_opps=sum(v['ctx']=='dish_incomplete_pot' for v in a),
                    current_allowed=int(b[t]['zsc_interact_allowed']),no_I=int(I==0),
                    V=V,V_ratio=V/I if I else np.nan,V_full=sum(v['invalid_interaction_type']=='full_pot' for v in a),
                    V_dish=sum(v['invalid_interaction_type']=='dish_incomplete_pot' for v in a),
                    V_longest=max(counts,default=0),V_lag=labels[::-1].index(True)+1 if V else np.nan)
                for who,item in [('own',food),('other',cargo(q))]:
                    for k in ['empty','onion','dish','soup']:row[who+'_'+k]=int(item==k)
                for j,z in enumerate(potstate):
                    for k in ['empty','1','2','ready','cooking']:row[f'pot{j}_{k}']=int(z==k)
                    o=next((o for o in s['objects'] if o['position']==pots[j]),None)
                    row[f'pot{j}_clock']=o['state'][2] if o else 0
                for k in progress:
                    row['recent_ego_'+k]=sum(v['task_event']==k for v in c)
                    row['recent_partner_'+k]=sum(v['task_event']==k for v in a)
                # Only outcome columns see actions at or after t.
                future_e=[v['task_event'] for v in e[t:t+h]]
                future_b=[v['task_event'] for v in b[t:t+h]]
                all_events=future_e+future_b
                row.update(y_primary=int(target in all_events) if target else np.nan,
                    y_ego_progress=int(any(k in future_e for k in progress)),y_team_progress=int(any(k in all_events for k in progress)),
                    y_team_delivery=int('delivery' in all_events))
                data.append(row)
    x=pd.DataFrame(data)
    assert len(x)==200*(39+37+33) and x.V.eq(x.V_full+x.V_dish).all()
    assert x.V_ratio.isna().equals(x.I.eq(0))
    save('feature_dataset',x)
    return x
def auc(y,p):
    k=y.sum()
    return (rankdata(p)[y==1].sum()-k*(k+1)/2)/(k*(len(y)-k)) if k and k<len(y) else np.nan
def model(x,y,tr,te):
    # Train-only imputation and standardization. Fixed C for every model.
    a=x[tr];b=x[te];label=y[tr].astype(float)
    means=np.nansum(a,axis=0)/np.maximum(1,np.isfinite(a).sum(0))
    a=np.where(np.isnan(a),means,a)
    b=np.where(np.isnan(b),means,b)
    sd=a.std(0);sd[sd<1e-7]=1
    a=(a-means)/sd;b=(b-means)/sd
    def loss(w):
        z=a@w[1:]+w[0]
        err=expit(z)-label
        reg=w[1:]/design['C']
        return np.logaddexp(0,z).sum()-z@label+reg@w[1:]/2,np.r_[err.sum(),a.T@err+reg]
    fit=minimize(loss,np.zeros(a.shape[1]+1),jac=True,method='L-BFGS-B',options=dict(maxiter=2000,ftol=1e-12))
    assert fit.success and len(set(label))==2,fit.message
    return expit(b@fit.x[1:]+fit.x[0])
def metrics(v):
    y=v.y.to_numpy();result=dict(n=len(v),positive=int(y.sum()),seeds=v.seed.nunique(),episodes=v.episode_id.nunique(),V_windows=(v.V>0).sum())
    loss={}
    for m in ['A','AB']:
        p=np.clip(v['p_'+m].to_numpy(),1e-12,1-1e-12)
        loss[m]=-y*np.log(p)-(1-y)*np.log1p(-p)
        result['LL_'+m]=loss[m].mean()
        result['brier_'+m]=np.mean((p-y)**2)
        result['auc_'+m]=auc(y,p)
    delta=loss['A']-loss['AB']
    by=v.assign(improvement=delta).groupby('seed').improvement.agg(['sum','size'])
    rng=np.random.default_rng(design['seed'])
    x=by.to_numpy()[rng.integers(len(by),size=(3000,len(by)))].sum(axis=1)
    ci=np.quantile(x[:,0]/x[:,1],[.025,.975]) if len(by)>=5 else [np.nan,np.nan]
    result.update(delta=delta.mean(),lo=ci[0],hi=ci[1],positive_seeds=(by['sum']>0).sum())
    for k in ['seed','episode_id']:
        z=v.assign(improvement=delta).groupby(k).improvement.agg(['sum','size'])
        vals=(delta.sum()-z['sum'])/(len(delta)-z['size'])
        result['without_one_'+k+'_min']=vals.min()
        result['without_one_'+k+'_max']=vals.max()
    return result
def analyze(x):
    rng=np.random.default_rng(design['seed'])
    seeds=rng.permutation(sorted(x.seed.unique()))
    fold={int(s):j%5 for j,s in enumerate(seeds)}
    splits=pd.DataFrame([dict(seed=s,heldout_fold=f) for s,f in fold.items()])
    save('cross_validation_splits',splits)
    exclude=['episode_id','ego','partner','seed','t','h','task']
    targets=[k for k in x if k.startswith('y_')]
    B=[k for k in x if k.startswith('V')]
    A=[k for k in x if k not in exclude+targets+B]
    cfg=dict(baseline=A,extension=B,excluded=exclude,targets=targets,window='[t-h,t) plus pre-action state t; outcomes [t,t+h)',
         duration='Both pickup and completion inside history. Direct trips only.',elapsed='Steps since latest observed acquisition, censored at h.',
         path_progress='Static distance reduction to nearest currently usable destination since acquisition or window start.',
         V_lag='1 for previous tick. Missing if none in history.',V_ratio='V/I, missing for I=0, retain I and no_I.',
         V_longest='Longest consecutive invalid run in history',V_full='full_pot',V_dish='dish_incomplete_pot',
         opportunities='allowed, full_opps and dish_opps count pre-action states including STAY',
         primary='With an actionable partner carry, any team placement for onion, soup pickup for dish or delivery for soup. Missing otherwise.',
         validation='Five disjoint seed folds. Train-only mean imputation, standardization, ridge logistic C=1, unpenalized intercept.')
    (O/'feature_definitions.json').write_text(json.dumps(cfg,indent=2))
    x['partner_ID']=x.partner.eq('bias1_final').astype(int)
    comparisons=[];ablations=[];predictions=[];support=[]
    for h,g in x.groupby('h'):
        for target in targets:
            v=g[g[target].notna()].reset_index(drop=True)
            for (ego,pid,task),u in g.groupby(['ego','partner','task']):
                support.append(dict(h=h,target=target,ego=ego,partner=pid,task=task,points=len(u),valid=u[target].count(),
                    positives=u[target].sum(),seeds=u.seed.nunique(),V_windows=(u.V>0).sum(),no_I=u.no_I.sum(),episodes=u.episode_id.nunique()))
            y=v[target].to_numpy(dtype=int)
            k=v.seed.map(fold).to_numpy()
            f=v[['episode_id','ego','partner','seed','seat','t','h','task','V']].copy()
            f['target']=target;f['y']=y;f['fold']=k
            models={'A':A,'AB':A+B}
            if h==20 and target=='y_primary':
                models.update(count=A+['V','V_ratio'],types=A+['V_full','V_dish'],timing=A+['V_longest','V_lag'],
                              with_id=A+['partner_ID'],both_id=A+B+['partner_ID'])
            for name,features in models.items():
                matrix=v[features].to_numpy(float);p=np.full(len(v),np.nan)
                for i in range(5):
                    tr=k!=i;te=~tr
                    assert not set(v.seed[tr])&set(v.seed[te])
                    p[te]=model(matrix,y,tr,te)
                assert np.isfinite(p).all()
                f['p_'+name]=p
            predictions.append(f)
            comparisons.append(dict(h=h,target=target,scope='overall',**metrics(f)))
            if target=='y_primary':
                for key in ['ego','partner','task','fold']:
                    for label,a in f.groupby(key):comparisons.append(dict(h=h,target=target,scope=f'{key}={label}',**metrics(a)))
                for (ego,pid),a in f.groupby(['ego','partner']):comparisons.append(dict(h=h,target=target,scope=ego+'/'+pid,**metrics(a)))
                if h==20:
                    for name in ['count','types','timing','AB','both_id']:
                        z=f.copy();z.p_AB=z['p_'+name]
                        if name=='both_id':z.p_A=z.p_with_id
                        ablations.append(dict(features=name,**metrics(z)))
    save('sample_support',support);save('feature_ablation',ablations)
    comp=pd.DataFrame(comparisons);save('model_comparison',comp);save('horizon_sensitivity',comp.query('scope=="overall"'))
    save('heldout_predictions',pd.concat(predictions,ignore_index=True))
    print(comp.query("scope=='overall'")[['h','target','n','positive','V_windows','LL_A','LL_AB','delta','lo','hi']].to_string(index=False))
if __name__=='__main__':
    verify()
    assert (P/'manifests/evaluation_checks.json').exists()
    analyze(pd.read_csv(O/'feature_dataset.csv',float_precision='round_trip') if '--from-csv' in sys.argv else build())
