"""All reported rates are fractions. Repeated windows are pooled before inference."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT=Path('s3_b_reanalysis/results')
MAIN='coordination_ring'
SEED=21645
DRAWS=5000
COUNTS='steps interactions invalid consecutive active strict suspected contested waiting unresolved effective prep plate serve prep_steps plate_steps serve_steps'.split()
QUANT=[0,.1,.25,.5,.75,.9,1]
QN=['min','p10','q25','median','q75','p90','max']


def read(name):
    return pd.read_csv(OUT/(name+'.csv'),dtype={'actor':str},low_memory=False)


def write(name,data):
    pd.DataFrame(data).to_csv(OUT/(name+'.csv'),index=False)


def rates(d):
    d=d.copy()
    n=d.interactions.replace(0,np.nan)
    d['rate']=d.invalid/n
    d['strict_rate']=d.strict/n
    d['invalid_per400']=400*d.invalid/d.steps
    d['interactions_per400']=400*d.interactions/d.steps
    d['time_ratio']=d.invalid/d.steps
    d['old_rate']=d.suspected/d.steps
    d['all_no_effect_rate']=(d.invalid+d.contested+d.waiting+d.unresolved)/n
    return d


def pool(df,keys):
    return rates(df.groupby(keys,as_index=False,dropna=False)[COUNTS].sum())


def desc(label,z,n=None):
    a=z[COUNTS].sum()
    return dict(group=label,N=len(z) if n is None else n,distribution_units=len(z),nonmissing=z.rate.count(),
                **a.to_dict(),rate=a.invalid/a.interactions if a.interactions else np.nan,
                invalid_per400=400*a.invalid/a.steps,interactions_per400=400*a.interactions/a.steps,
                time_ratio=a.invalid/a.steps,mean=z.rate.mean(),**dict(zip(QN,z.rate.quantile(QUANT))))


def proxy_data(h):
    h=h.copy()
    h['tasks']=h.prep+h.plate+h.serve
    h['throughput']=400*h.tasks/h.steps
    group=h.groupby(['layout','seat'])
    h['expected']=0.
    for role in ['prep','plate','serve']:
        exposure=role+'_steps'
        h['expected']+=h[exposure]*(group[role].transform('sum')/group[exposure].transform('sum').replace(0,np.nan)).fillna(0)
    h['role_efficiency']=h.tasks/h.expected.replace(0,np.nan)
    for source in ['throughput','role_efficiency']:
        h[source+'_rank']=group[source].rank(pct=True)
    # random0 has a separate helper role without placement/plate/serve opportunities.
    ref=h[h.layout!='random0']
    pairs=[]
    for layout,z in h.groupby('layout'):
        other=ref[ref.layout!=layout].groupby('actor')
        z=z.copy()
        for key,score in [('skill','throughput_rank'),('role_skill','role_efficiency_rank')]:
            z[key]=z.actor.map(other[score].mean())
            z[key+'_maps']=z.actor.map(other[score].count()).fillna(0).astype(int)
            z.loc[z[key+'_maps']<2,key]=np.nan
        z['skill_group']=split(z.skill,'median')
        pairs.append(z)
    return pd.concat(pairs,ignore_index=True)


def split(v,method):
    if method=='median':
        lo=hi=v.median()
        high=v>hi
    else:
        lo,hi=v.quantile([1/3,2/3])
        high=v>=hi
    return pd.Series(np.select([v<=lo,high],['Low','High'],default='excluded'),index=v.index)


def spearman(x,y):
    a,b=rankdata(x,axis=1),rankdata(y,axis=1)
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.divide((a*b).sum(1),den,out=np.full(len(a),np.nan),where=den>0)


def compare(z,proxy='skill',method='median',outcome='rate',sample='all'):
    z=z.copy()
    z['label']=split(z[proxy],method)
    v=z.dropna(subset=[proxy,outcome]).reset_index(drop=True)
    # Same bootstrap draws for the group contrast and continuous association.
    # Complete dyad blocks include dummy rows where one actor is missing.
    full=z.sort_values(['dyad','seat'])
    assert (full.groupby('dyad').size()==2).all()
    x,y=full[proxy].to_numpy(),full[outcome].to_numpy()
    ok=np.isfinite(x)&np.isfinite(y)
    n=len(full)//2
    ids=np.random.default_rng(SEED).integers(n,size=(DRAWS,n))
    idx=(ids[:,:,None]*2+np.arange(2)).reshape(DRAWS,-1)
    idx=np.vstack([np.arange(2*n),idx])
    count=ok[idx].sum(1)
    rho=np.full(len(count),np.nan)
    for size in np.unique(count):
        if size<2:
            continue
        sub=idx[count==size]
        use=sub[ok[sub]].reshape(len(sub),size)
        rho[count==size]=spearman(x[use],y[use])
    row=dict(layout=z.layout.iloc[0],proxy=proxy,split=method,outcome=outcome,sample=sample,
             n=len(v),pairs=v.dyad.nunique(),rho=rho[0],rho_lo=np.nanquantile(rho[1:],.025),
             rho_hi=np.nanquantile(rho[1:],.975),rho_draws=np.isfinite(rho[1:]).sum())
    means=[]
    for label in ['Low','High']:
        m=(full.label.to_numpy()==label)&ok
        size=m[idx].sum(1)
        total=np.where(m,y,0)[idx].sum(1)
        avg=np.divide(total,size,out=np.full(len(idx),np.nan),where=size>0)
        means.append(avg)
        row.update({label+'_n':size[0],label+'_mean':avg[0],label+'_median':np.median(y[m]),
                    label+'_cut':(x[m].max() if label=='Low' else x[m].min())})
    delta=means[0]-means[1]
    row.update(low_minus_high=delta[0],diff_lo=np.nanquantile(delta[1:],.025),
               diff_hi=np.nanquantile(delta[1:],.975),diff_draws=np.isfinite(delta[1:]).sum())
    return row


def human():
    raw=w[w.group=='Human']
    h=proxy_data(pool(raw,['layout','dyad','actor','seat','trial']))
    write('human_player_metrics',h)
    he=i[i.group=='Human']
    types=he.groupby(['layout','actor','kind','invalid']).size().rename('count').reset_index()
    types=types.merge(h[['layout','actor','interactions','invalid']].rename(columns={'invalid':'total_invalid'}))
    types['share_of_invalid']=types['count'].where(types.invalid)/types.total_invalid.replace(0,np.nan)
    write('human_invalid_interaction_types',types)
    rows=[]
    for layout,z in h.groupby('layout'):
        if not z.skill.notna().any():
            continue
        for proxy in ['skill','role_skill']:
            for method in ['median','outer_thirds']:
                rows.append(compare(z,proxy,method))
    z=h[h.layout==MAIN]
    for outcome in ['strict_rate','all_no_effect_rate','invalid_per400']:
        rows.append(compare(z,outcome=outcome))
    rows.append(compare(z[z.groupby('dyad').rate.transform('count')==2],sample='both_interact'))
    first=pool(raw[(raw.layout==MAIN)&(raw.window==0)],['actor']).merge(z[['actor','dyad','layout','seat','skill']])
    rows.append(compare(first,sample='opening_400'))
    rows.append(compare(z[z.groupby('dyad').skill_maps.transform('min')>=3],sample='three_maps'))
    write('human_skill_group_comparison',rows)
    return z


def checkpoint():
    m=read('r_checkpoint_metadata')
    r=w[(w.group=='R')&(w.layout==MAIN)].merge(m[['partner','family','sha256','benchmark_tag']],left_on='actor',right_on='partner')
    u=pool(r,['actor','family','sha256','benchmark_tag'])
    write('r_partner_metrics',u)
    write('r_partner_strata',pool(r,['actor','family','anchor','seat']))
    unique=pool(r.drop_duplicates(['sha256','seed','seat','anchor']),['sha256','family'])
    write('r_unique_metrics',unique)
    stage=u.pivot(index='family',columns='benchmark_tag',values='rate')
    stage['difference']=stage['final']-stage.mid
    stage['same_weight']=u.groupby('family').sha256.nunique()==1
    write('r_stage_pairs',stage.reset_index())
    rows=[]
    for label,s in [('all',stage),('distinct',stage[~stage.same_weight])]:
        dif=s.difference.to_numpy()
        draws=np.random.default_rng(SEED).choice(dif,(DRAWS,len(s))).mean(1)
        rows.append(dict(sample=label,families=len(s),final_minus_mid=dif.mean(),
                         lo=np.quantile(draws,.025),hi=np.quantile(draws,.975),
                         increased=(dif>0).sum(),decreased=(dif<0).sum()))
    write('r_stage_comparison',rows)
    return u,unique


def b_check():
    z=w[w.group.isin(['B','Base'])]
    rows=[]
    for (run,actor),sub in z.groupby(['run','actor']):
        t=sub[['eligible','onsets','repeats','pauses','cycles','cycle_steps']].sum()
        rows.append(desc(actor,sub,1)|dict(run=run,dose=sub.dose.iloc[0],seeds=sub.seed.nunique(),
                        observed_trigger=t.onsets/t.eligible,**t.to_dict(),mean_reward=sub.reward.mean(),
                        mean_collisions=sub.collisions.mean(),zero_invalid=(sub.invalid==0).sum()))
    write('b_manipulation_validation',rows)
    b=z[(z.run=='coverage_refined')&(z.group=='B')]
    return b,z[(z.run=='confirm')&(z.group=='B')]


def masks(h):
    c=read('context_windows')
    c=c[c.layout==MAIN].copy()
    c['sample']=np.select([c.group=='Human',c.group=='R',c.group=='R no mask',
                            (c.group=='B')&(c.run=='coverage_refined'),(c.group=='B')&(c.run=='confirm')],
                           ['Human','R','unmasked','B','B_confirm'],default='ignore')
    c=c[c['sample']!='ignore']
    c=pd.concat([c,c[c.group=='Human'].merge(h[['actor','skill_group']]).assign(sample=lambda x:x.skill_group)])
    keys=['context','tile','item','mask_allowed']
    counts=['steps','active','interactions','invalid','waiting','contested','effective']
    g=c.groupby(keys+['sample'])[counts].sum().unstack(fill_value=0)
    g.columns=[s+'_'+k for k,s in g.columns]
    g=g.reset_index()
    g['human_allowed']=True
    g['R_unavailable']=g.R_steps*(~g.mask_allowed)
    g['R_available_not_selected']=g.R_steps*g.mask_allowed-g.R_interactions
    assert (g.R_available_not_selected>=0).all()
    for name in ['Human','R','B','B_confirm','Low','High','unmasked']:
        for denominator in ['steps','active','interactions']:
            g[name+'_invalid_per_'+denominator]=g[name+'_invalid']/g[name+'_'+denominator].replace(0,np.nan)
    g['shared']=g.mask_allowed&(g.Human_steps>0)&(g.R_steps>0)
    g['standardized']=g.shared&(g.Human_active>=100)&(g.R_active>=100)
    write('action_mask_coverage',g)
    rows=[]
    for name in ['Human','R','Low','High','B','B_confirm','unmasked']:
        for scope,mask in [('actual',g.Human_steps>=0),('allowed',g.mask_allowed),('common',g.shared),('min100',g.standardized)]:
            sub=g[mask]
            a=sub[[name+'_'+k for k in counts]].sum()
            a.index=counts
            avg=np.average(sub[name+'_invalid_per_active'],weights=sub.Human_active)
            rows.append(dict(group=name,scope=scope,cells=len(sub),**a.to_dict(),
                             rate=a.invalid/a.interactions if a.interactions else np.nan,
                             invalid_per_active=a.invalid/a.active if a.active else np.nan,
                             human_weighted_per_active=avg if scope=='min100' else np.nan))
    write('comparable_opportunities',rows)


def coverage(h,u,unique,b,bc):
    sections=[desc('Human '+g+' Skill',h[h.skill_group==g]) for g in ['Low','High']]
    sections.extend([desc('Human All',h),dict(group='R Early',N=0),
                     desc('R Mid',u[u.benchmark_tag=='mid']),desc('R Final',u[u.benchmark_tag=='final']),
                     desc('R All',u,19),desc('R Unique',unique),desc('S3-B',b,2),desc('B Confirm',bc,1)])
    for layout in ['random3',MAIN]:
        if layout=='random3':
            for group in ['R','Human']:
                sections.append(desc(group+' random3',pool(w[(w.layout==layout)&(w.group==group)],['actor'])))
        else:
            for group in ['R','R no mask']:
                sections.append(desc(group+' ablation subset',pool(w[(w.layout==layout)&(w.group==group)&(w.seed<61502)],['actor']),19))
    write('human_r_b_comparison',sections)
    prior=pd.read_csv('experiments/s3/results/research/coverage_summary/coverage_by_policy.csv',dtype={'identity':str})
    old=pd.concat([h.assign(group='Human'),u.assign(group='R')])[['group','actor','steps','suspected','old_rate']]
    old=old.merge(prior[['identity','steps','suspected','suspected_rate']],left_on='actor',right_on='identity',suffixes=('','_archived'))
    assert len(old)==56 and (old.steps==old.steps_archived).all() and (old.suspected==old.suspected_archived).all()
    write('prior_metric_audit',old.sort_values(['group','old_rate']))
    rows=[]
    for label,hr in [('All',h),('Low',h[h.skill_group=='Low']),('High',h[h.skill_group=='High'])]:
        x=hr.rate.dropna()
        y=unique.rate.dropna()
        for width in [.025,.05,.1]:
            edges=np.arange(0,1.0001,width)
            hx,hy=[np.histogram(a,edges)[0]/len(a) for a in (x,y)]
            rows.append(dict(human=label,bin_width=width,human_n=len(x),r_n=len(y),
                             overlap=np.minimum(hx,hy).sum(),below_R=(x<y.min()).sum(),above_R=(x>y.max()).sum(),
                             inside_R=x.between(y.min(),y.max()).sum(),inside_R_IQR=x.between(*y.quantile([.25,.75])).sum()))
    write('distribution_overlap',rows)
    ik=i[i.layout==MAIN]
    groups={'Human':ik[ik.group=='Human'],'R':ik[ik.group=='R'],
            'S3-B':ik[(ik.run=='coverage_refined')&(ik.group=='B')],'B Confirm':ik[(ik.run=='confirm')&(ik.group=='B')]}
    for group in ['Low','High']:
        groups[group]=groups['Human'][groups['Human'].actor.isin(h.loc[h.skill_group==group,'actor'])]
    for tag in ['mid','final']:
        groups[tag]=groups['R'][groups['R'].actor.isin(u.loc[u.benchmark_tag==tag,'actor'])]
    rows=[]
    for name,z in groups.items():
        for kind in sorted(ik.kind.unique()):
            n=(z.kind==kind).sum()
            valid=bool(ik.loc[ik.kind==kind,'invalid'].iloc[0])
            rows.append(dict(group=name,kind=kind,invalid=valid,count=n,interactions=len(z),rate=n/len(z),
                             share_of_invalid=n/z.invalid.sum() if valid and z.invalid.sum() else np.nan))
    write('type_comparison',rows)


if __name__=='__main__':
    w=rates(read('windows'))
    i=read('interactions')
    assert w.unresolved.sum()==0 and (w.effective+w.invalid+w.waiting+w.contested==w.interactions).all()
    assert len(i)==w.interactions.sum() and i.invalid.sum()==w.invalid.sum()
    h=human()
    u,unique=checkpoint()
    b,bc=b_check()
    masks(h)
    coverage(h,u,unique,b,bc)
    write('window_metrics',w)
    print('Player, checkpoint, coverage and B tables checked')
