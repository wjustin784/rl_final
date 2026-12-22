from audit import *
import numpy as np
for stage in ['validation','pilot']:
    f=P/'results'/stage
    d=pd.read_csv(f/'episode_metrics.csv')
    s,n=seeds[stage]
    weights=np.vstack([np.ones(n),np.random.default_rng(s+999).multinomial(n,[1/n]*n,10000)])
    rows=[]
    for agent in ['pooled']+list(d.agent.unique()):
        q=d if agent=='pooled' else d[d.agent==agent]
        for t in 'AB':
            for a,b in [('P1','P2'),('P1','P0'),('P2','P0'),('P3','P0')]:
                def rate(k):
                    z=q[q.condition==k].groupby('seed').sum(numeric_only=True)
                    den=weights@z[t+'opp']
                    return np.divide(weights@z[t+'direct'],den,out=np.full(len(den),np.nan),where=den>0)
                v=100*(rate(a)-rate(b))
                rows.append([agent,t,a+'-'+b,v[0],*np.nanpercentile(v[1:],[2.5,97.5]),np.isfinite(v[1:]).sum()])
    pd.DataFrame(rows,columns='agent task contrast pp low high boot_n'.split()).to_csv(f/'rate_contrasts.csv',index=False)
