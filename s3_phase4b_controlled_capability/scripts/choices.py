from audit import *
import numpy as np
out=P/'results/pilot'
d=pd.read_csv(out/'decisions.csv.gz')
w=np.vstack([np.ones(10),np.random.default_rng(83999).multinomial(10,[.1]*10,10000)])
rows=[]
for r,f in d.groupby('agent'):
    y=np.zeros((10,4,f.ctx.nunique(),3))
    ix=f.seed-83000,f.condition.str[1].astype(int),pd.factorize(f.ctx)[0],f.result.map({'A':0,'B':1,'none':2})
    np.add.at(y,ix,1)
    a=(w@y.reshape(10,-1)).reshape(-1,*y.shape[1:])
    n=a.sum(3)
    m=n.min(1)
    p=((a/n.clip(min=1)[:,:,:,None])*m[:,None,:,None]).sum(2)/m.sum(1)[:,None,None]
    for i,t in enumerate(['A','B','none']):
        for j,k in enumerate(['P0','P1','P2','P3','P1-P2']):
            z=p[:,j,i] if j<4 else p[:,1,i]-p[:,2,i]
            rows.append([r,k,t,m[0].sum(),z[0],*np.percentile(z[1:],[2.5,97.5])])
pd.DataFrame(rows,columns='agent condition metric weight mean low high'.split()).to_csv(out/'choice_ci.csv',index=False)
