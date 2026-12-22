"""Stratified overlap weighting for every pair. Missing comparisons always fail their numeric test."""
from pathlib import Path
from itertools import combinations,product
import json,yaml
import numpy as np
import pandas as pd
P=Path('s3_phase3_ego_diagnostic')
O=P/'results/e6'
D=P/'data/raw/e6/s3_phase2_existing_partners/data/raw'
cfg=yaml.safe_load((P/'configs/e6_partner_matching.yaml').read_text())
rule=cfg['primary']
refs=cfg['references']
names=pd.read_csv(P/'manifests/checkpoint_inventory.csv').query('primary').set_index('policy_id').lineage.to_dict()
ids=list(names)
assert len(ids)==19
tasks=cfg['tasks']
pairs=list(combinations(ids,2))
def read(name):
    x=pd.read_csv(D/('R_'+name+'.csv'))
    return x[x.policy_id.isin(ids)].copy()
def divide(x,y):return x/y if y else np.nan
def save(name,rows):pd.DataFrame(rows).to_csv(O/(name+'.csv'),index=False)
def quant(x,w,p=.5):
    ok=np.isfinite(x)&(w>0)
    if not ok.any():return np.nan
    a=x[ok];b=w[ok]
    idx=a.argsort()
    v=a[idx];s=np.cumsum(b[idx])
    j=np.searchsorted(s,p*s[-1]-1e-9)
    return (v[j]+v[j+1])/2 if j<len(v)-1 and abs(s[j]-p*s[-1])<1e-8 else v[j]
def describe():
    ep=read('episodes');e=read('events');r=read('runs');o=read('opportunities')
    assert set(e.kind)=={'full_pot','dish_incomplete_pot'} and e.zsc_allowed.all() and ep.forbidden.sum()>0
    out=[];boot={}
    for (pid,ref),x in ep.groupby(['policy_id','partner_id']):
        f=lambda a:a[(a.policy_id==pid)&(a.partner_id==ref)]
        z=f(e);v=f(r);ops=f(o)
        assert len(x)==50 and x.seed.nunique()==25 and x.invalid.sum()==len(z)==v.length.sum()
        dat=x.groupby('seed')[['invalid','interactions']].sum().sort_index()
        draw=np.random.default_rng(cfg['bootstrap']['seed']).integers(25,size=(cfg['bootstrap']['replicates'],25))
        a=dat.to_numpy()[draw].sum(1)
        boot[pid,ref]=a[:,0]/np.where(a[:,1]>0,a[:,1],np.nan)
        I=x.interactions.sum();V=len(z)
        row=dict(policy_id=pid,reference=ref,family=names[pid],episodes=len(x),seeds=x.seed.nunique(),steps=x.steps.sum(),
                 I=I,V=V,B=divide(V,I),V100=V/200,zero_I=x.interactions.eq(0).sum(),allowed_steps=ops[ops.zsc_allowed].steps.sum(),
                 B_lo=np.nanquantile(boot[pid,ref],.025),B_hi=np.nanquantile(boot[pid,ref],.975))
        for k in ['full_pot','dish_incomplete_pot']:
            y=ops[ops.context==k]
            row[k]=z.kind.eq(k).sum()
            row[k+'_opportunities']=y.steps.sum()
            row[k+'_active']=y.active.sum()
            row[k+'_per_opportunity']=divide(row[k],y.steps.sum())
        for k,a in [('interval',z.gap),('run_length',v.length)]:
            row[k+'_n']=a.count()
            row[k+'_q25'],row[k],row[k+'_q75']=a.quantile([.25,.5,.75])
            row[k+'_max']=a.max()
        out.append(row)
    save('partner_reference',out)
    return pd.DataFrame(out).set_index(['policy_id','reference']),boot
def main():
    desc,boot=describe()
    df=pd.read_csv(P/'data/processed/attempts.csv')
    assert (df.within_full+df.within_dish==df.invalid_steps).all()
    df['complete']=df.end.eq('complete')
    df['transfer']=df.end.eq('counter_exit')
    df['censored']=df.end.eq('right_censored')
    sums=df.groupby(['policy_id','partner_id','task','player_index'])[['complete','transfer','censored','invalid_steps','within_I','within_allowed']].sum()
    sums['attempts']=sums.complete+sums.transfer+sums.censored
    sums['role_share']=sums.attempts/sums.groupby(level=[0,1,3]).attempts.transform('sum')
    sums.reset_index().to_csv(O/'role_by_seat.csv',index=False)
    cols={k:x.to_numpy() for k,x in df.items()}
    rows=[];events=[];contrasts=[]
    for p,q in pairs:
        entry=dict(left=p,right=q,family_left=names[p],family_right=names[q],different_family=names[p]!=names[q])
        bs=[]
        for ref in refs:
            a=desc.loc[p,ref];b=desc.loc[q,ref]
            diff=boot[q,ref]-boot[p,ref]
            bs.append(diff)
            entry.update({ref+'_B_left':a.B,ref+'_B_right':b.B,ref+'_delta_B':b.B-a.B,
                          ref+'_B_lo':np.nanquantile(diff,.025),ref+'_B_hi':np.nanquantile(diff,.975)})
        entry.update(mean_delta_B=np.mean([entry[ref+'_delta_B'] for ref in refs]),B_lo=np.nanquantile(np.mean(bs,axis=0),.025),B_hi=np.nanquantile(np.mean(bs,axis=0),.975))
        contrasts.append(entry)
    save('all_candidate_pairs',contrasts)
    for variant in ['primary','without_other_cargo']:
        keys=[k for k in cfg['strata'] if variant=='primary' or k!='other_cargo']
        start=df.groupby(keys,sort=True).ngroup().to_numpy()
        end=df.groupby(keys+cfg['completed_extra'],dropna=False,sort=True).ngroup().to_numpy()
        for (ref,t),g in df.groupby(['partner_id','task']):
            indices=g.groupby('policy_id').groups
            by={p:np.array(indices.get(p,[]),int) for p in ids}
            counts={}
            for p,i in by.items():
                counts[p]=[np.bincount(start[i],minlength=start.max()+1),np.bincount(end[i[cols['complete'][i]]],minlength=end.max()+1)]
            for c in contrasts:
                p,q=c['left'],c['right']
                ma,mc=[np.minimum(x,y) for x,y in zip(counts[p],counts[q])]
                row=dict(variant=variant,left=p,right=q,reference=ref,task=t,matched_attempts=ma.sum(),matched_events=mc.sum(),
                         common_start_cells=(ma>0).sum(),common_end_cells=(mc>0).sum(),delta_B=c[ref+'_delta_B'])
                for side,pid in [('left',p),('right',q)]:
                    i=by[pid];na,nc=counts[pid]
                    u=ma[start[i]]/na[start[i]]
                    w=mc[end[i]]/np.maximum(1,nc[end[i]])*cols['complete'][i]
                    assert abs(u.sum()-ma.sum())<1e-6 and abs(w.sum()-mc.sum())<1e-6
                    total=lambda key:np.dot(u,cols[key][i])
                    ok=w>0
                    rec=dict(attempts=len(i),finished=cols['complete'][i].sum(),seeds=','.join(map(str,np.unique(cols['seed'][i][ok]))),
                             seats=','.join(map(str,np.unique(cols['player_index'][i][ok]))),
                             event_rows=ok.sum(),n_seeds=len(np.unique(cols['seed'][i][ok])),
                             I=total('within_I'),V=total('invalid_steps'),allowed=total('within_allowed'),
                             full_pot=total('within_full'),dish_incomplete_pot=total('within_dish'),
                             complete=total('complete'),counter=total('transfer'),censored=total('censored'),
                             B=desc.loc[pid,ref].B)
                    rec.update(completion=divide(rec['complete'],rec['complete']+rec['counter']),
                               transfer=divide(rec['counter'],rec['complete']+rec['counter']),
                               V_attempt=divide(rec['V'],ma.sum()),within_B=divide(rec['V'],rec['I']),
                               completed_V=divide(np.dot(w,cols['invalid_steps'][i]),mc.sum()))
                    for k in ['duration','path_efficiency']:
                        for suffix,pt in [('_q25',.25),('',.5),('_q75',.75)]:rec[k+suffix]=quant(cols[k][i],w,pt)
                    row.update({side+'_'+k:v for k,v in rec.items()})
                    if variant=='primary':
                        for ix in np.where(u>0)[0]:
                            h=i[ix]
                            events.append((p,q,ref,t,side,cols['event_id'][h],start[h],end[h] if w[ix] else None,u[ix],w[ix]))
                for k in ['duration','path_efficiency','completion','V_attempt','within_B','completed_V']:
                    row['delta_'+k]=row['right_'+k]-row['left_'+k]
                row['support']=row['matched_events']>=rule['min_events'] and min(row['left_n_seeds'],row['right_n_seeds'])>=rule['min_seeds'] and row['left_seats']=='0,1'
                rows.append(row)
    e=pd.DataFrame(events,columns=['left','right','reference','task','side','event_id','start_cell','end_cell','attempt_weight','completed_weight'])
    e.merge(df[['event_id','seed','player_index','end','duration','path_efficiency','invalid_steps','within_I','within_full','within_dish']],on='event_id',validate='m:1').to_csv(O/'context_matched_events.csv',index=False)
    raw=pd.DataFrame(rows)
    thresholds=cfg['sensitivity']
    def a_ok(x,step):return abs(x.delta_duration)<=step and abs(x.delta_path_efficiency)<=rule['max_path_gap'] and abs(x.delta_completion)<=rule['max_completion_gap']
    def local(x,step,b):return x.support and a_ok(x,step) and abs(x.delta_B)>=b and x.delta_V_attempt*x.delta_B>0
    raw['local_pass']=[local(x,rule['max_steps'],rule['min_B_gap']) for x in raw.itertuples()]
    raw['A_ok']=[a_ok(x,rule['max_steps']) for x in raw.itertuples()]
    save('reference_sensitivity',raw)
    summary=[];sensitivity=[]
    for key,g in raw.groupby(['variant','left','right','task']):
        variant,p,q,t=key
        a,b=g.sort_values('reference').itertuples(index=False)
        def union(field):return {int(s) for v in [getattr(a,field),getattr(b,field)] for s in v.split(',') if s}
        n=a.matched_events+b.matched_events
        ns=[len(union(s+'_seeds')) for s in ['left','right']]
        enough=n>=rule['min_events'] and min(ns)>=rule['min_seeds'] and len(union('left_seats'))==2
        both=min(a.matched_events,b.matched_events)>0
        mean=(a.delta_B+b.delta_B)/2
        same=a.delta_B*b.delta_B>0
        within=all(x.delta_V_attempt*x.delta_B>0 for x in [a,b])
        base=dict(variant=variant,left=p,right=q,task=t,different_family=names[p]!=names[q],matched_events=n,
           min_reference_events=min(a.matched_events,b.matched_events),left_seeds=ns[0],right_seeds=ns[1],
           support=enough and both,one_reference_support=a.support or b.support,balanced_delta_B=mean,
           B_same_direction=same,within_task_aligned=within,both_local=a.local_pass and b.local_pass,
           fcp1_local=a.local_pass,script_local=b.local_pass)
        for step,cut in product(thresholds['steps'],thresholds['B']):
            checks={'support':enough,'both_references':both,'steps':all(abs(x.delta_duration)<=step for x in (a,b)),
                'path':all(abs(x.delta_path_efficiency)<=rule['max_path_gap'] for x in (a,b)),
                'completion':all(abs(x.delta_completion)<=rule['max_completion_gap'] for x in (a,b)),
                'B_gap':abs(mean)>=cut,'B_direction':same,'within_task':within}
            numeric=all(v for k,v in checks.items() if k!='within_task')
            status='Pass' if numeric and within else 'Conditional' if any(local(x,step,cut) for x in (a,b)) else 'Inconclusive' if enough and both else 'Fail'
            sensitivity.append(dict(variant=variant,left=p,right=q,task=t,steps=step,B_gap=cut,numeric=numeric,status=status))
            if step==rule['max_steps'] and cut==rule['min_B_gap']:
                summary.append(base|dict(A_match=a.A_ok and b.A_ok,numeric=numeric,status=status,
                    unmet='|'.join(k for k,v in checks.items() if not v)))
    save('threshold_sensitivity',sensitivity)
    result=pd.DataFrame(summary)
    save('candidate_pair_summary',result)
    z=result[result.variant=='primary']
    passed=z[z.status=='Pass'].sort_values(['different_family','min_reference_events','matched_events','left','right','task'],ascending=[False,False,False,True,True,True])
    selected=[];families=set()
    for y in passed.itertuples():
        f={names[y.left],names[y.right]}
        if families&f:continue
        lo,hi=(y.left,y.right) if y.balanced_delta_B>0 else (y.right,y.left)
        selected.append(dict(lower_B=lo,higher_B=hi,task=y.task))
        families.update(f)
        if len(selected)==2:break
    status=next(s for s in ['Pass','Conditional','Inconclusive','Fail'] if s in set(z.status))
    report=dict(gate_1=status,selected=selected,proceed=bool(selected),n_pairs=len(pairs),n_pair_tasks=len(z),counts=z.status.value_counts().to_dict())
    for path in [O,P/'manifests']:(path/'selected_partners.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':main()
