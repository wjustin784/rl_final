"""Summarize recorded S3B actions with pair-cluster and matched family uncertainty."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from s3b import D, ROOT, KEY, RULES, ARMS, LAYOUTS, plan, record, digest, timestamp
from s2_validate import atomic_csv,human_halves,median_distance

def ratio(a,b):
    return a/b if b else np.nan


def main():
    for key,h in json.loads((D/'protocol.json').read_text())['hashes'].items():
        assert digest(ROOT/key)==h
    assert digest(D/'validation.csv')==json.loads((D/'result.json').read_text())['sha256']
    assert digest(D/'human_local.csv')==json.loads((D/'human.json').read_text())['hash']
    df=pd.read_csv(D/'validation.csv')
    human=pd.read_csv(D/'human_local.csv').assign(arm='Human')
    assert len(df)==4320 and not df.duplicated(KEY).any()
    assert set(df[KEY+['seed']].itertuples(index=False,name=None))==set(plan('validation'))
    assert set(df.ego_seed)=={3,4} and df.seed.nunique()==1440
    assert df.groupby('seed').arm.nunique().eq(3).all()
    assert df.groupby(['layout','arm','checkpoint']).size().eq(240).all()
    df['cluster']=df.member.str.split('_').str[0]
    df['unit']=df.seed
    human['unit']=human.cluster
    groups=['Human',*ARMS]
    data=pd.concat([human,df],ignore_index=True)
    data['IIR']=data.invalid/data.interacts.replace(0,np.nan)
    assert (data.invalid==data[['bad_'+k for k in ('O','D','P','S','X','floor')]].sum(axis=1)).all()
    assert (data.interacts==data[['i_'+k for k in ('O','D','P','S','X','floor')]].sum(axis=1)).all()
    assert data.non_interact_changes.eq(0).all()
    summary,details,tests,rules,shifts,ckpts=[],[],[],[],[],[]
    for l in [*LAYOUTS,'all']:
        d=data if l=='all' else data[data.layout==l]
        rng=np.random.default_rng(20261215)
        b=rng.multinomial(5,[.2]*5,size=5000)
        mats={k:rng.multinomial(10,[.1]*10,size=5000) for k in LAYOUTS}
        def draws(a):
            if a.arm.iloc[0]=='Human':
                return b@a.groupby('cluster')[['invalid','interacts']].sum().sort_index().values
            return sum(mats[k]@g.groupby('cluster')[['invalid','interacts']].sum().sort_index().values for k,g in a.groupby('layout'))
        raw,boot={},{}
        for name in groups:
            g=d[d.arm==name]
            z=g.sum(numeric_only=True)
            raw[name]=z.invalid/z.interacts
            sample=draws(g)
            boot[name]=sample[:,0]/sample[:,1]
            lo,hi=np.quantile(boot[name],[.025,.975])
            summary.append(dict(layout=l,arm=name,n=len(g),invalid=int(z.invalid),interacts=int(z.interacts),IIR=raw[name],
                        low=lo,high=hi,mean_IIR=g.IIR.mean(),defined=g.IIR.count(),recovery=int(z.corrected),eligible=int(z.eligible),
                        recovery_rate=ratio(z.corrected,z.eligible),slips=int(z.slips),invalid_slips=int(z.bad_slips),
                        nonpot_invalid=int(z.invalid-z.bad_P),nonpot_interacts=int(z.interacts-z.i_P),
                        nonpot_rate=ratio(z.invalid-z.bad_P,z.interacts-z.i_P)))
            for k in ['O','D','P','S','X','floor']:
                details.append(dict(layout=l,arm=name,terrain=k,interacts=int(z['i_'+k]),invalid=int(z['bad_'+k]),
                                rate=ratio(z['bad_'+k],z['i_'+k]),share=ratio(z['bad_'+k],z.invalid)))
            for k in RULES:
                r={x:int(z[k+'_'+x]) for x in ['opps','errors','repeat_opps','repeat_errors','attempts']}
                rules.append(dict(layout=l,arm=name,rule=k,**r,event_rate=ratio(r['errors'],r['opps']),
                                  repeat_rate=ratio(r['repeat_errors'],r['repeat_opps'])))
            if name=='Human':
                if l!='all':
                    ceiling=np.percentile([wasserstein_distance(x,y) for x,y in human_halves(g,'IIR',l,500,'ceiling')],95)
                continue
            if l!='all':
                distance=median_distance(human.assign(IIR=human.invalid/human.interacts.replace(0,np.nan)),l,'IIR',g.IIR)
                tests.append(dict(layout=l,arm=name,ceiling=ceiling,distance=distance,ratio=distance/ceiling,within=distance<=ceiling))
            for checkpoint,block in [('both',g),*list(g.groupby('checkpoint'))]:
                ckpts.append(dict(layout=l,arm=name,checkpoint=checkpoint,n=len(block),
                                invalid=block.invalid.sum(),interacts=block.interacts.sum(),IIR=block.invalid.sum()/block.interacts.sum(),
                                mean_soups=block.soups.mean(),zero_soup=block.soups.eq(0).mean(),
                                SI=block.SI.mean(),n_SI=block.SI.count(),SR=block.SR.mean(),n_SR=block.SR.count(),idle=block.idle.mean()))
        for a,bname in [('Human','R'),('S3B','R'),('Unmask','R'),('S3B','Human'),('Unmask','Human')]:
            low,high=np.quantile(boot[a]-boot[bname],[.025,.975])
            shifts.append(dict(layout=l,contrast=a+' minus '+bname,delta=raw[a]-raw[bname],low=low,high=high))
    for name,rows in [('summary',summary),('terrain',details),('noise_ceiling',tests),('rules',rules),('contrasts',shifts),('checkpoints',ckpts)]:
        atomic_csv(pd.DataFrame(rows),D/(name+'.csv'))
    print(pd.DataFrame(summary).query("layout=='all'").round(5).to_string(index=False))
    print(pd.DataFrame(tests).round(3).to_string(index=False))
    record(D/'analysis.json',dict(bootstrap=5000,seed=20261215,code=digest(ROOT/'s3b_results.py'),n=len(df)))


if __name__=='__main__':
    main()
