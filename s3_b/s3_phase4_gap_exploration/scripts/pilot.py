import pandas as pd, numpy as np, itertools as it
from collections import Counter
inv=pd.read_csv('manifests/checkpoint_inventory.csv').set_index('policy_id')
pol=sorted(inv.query("role=='E6 candidate' and primary").index)
assert len(pol)==19
refs=['fcp1','script']
target=('bias1_final','bias2_final')
tasks=['onion','plate','soup']
rng=np.random.default_rng(420)
def compare(a,b,minimum=50):
    n=sum(a.values()); m=sum(b.values())
    if not n*m:return (np.nan,np.nan,0,0,False)
    x=Counter();y=Counter()
    for d,t in [(a,x),(b,y)]:
        for (k,v),j in d.items(): t[k]+=j
    w=x&y
    h=sum(w.values())
    u=sum(j*v for (_,v),j in a.items())/n-sum(j*v for (_,v),j in b.items())/m
    c=sum(j*(a[k,1]/x[k]-b[k,1]/y[k]) for k,j in w.items())/h if h else np.nan
    return u,c,h,h/max(n,m),h>=minimum and h/max(n,m)>=.25
a=Counter({('x',1):60}); b=Counter({('x',0):60})
assert compare(a,b)[:2]==(1,1) and compare(b,b)[:2]==(0,0)
rows=[]
for stage in ['E6','E7']:
    d=pd.read_csv('data/'+stage+'.csv.gz')
    print(stage,len(d),d.seed.min(),d.seed.max(),d.end.value_counts().to_dict())
    d=d[d.start<=387].copy()
    d['ok']=((d.end=='complete')&(d.duration<=12)).astype(int)
    print('eligible',len(d))
    d['key']=list(zip(*(d[c].astype(str) for c in 'player_index start_xy start_dir pot_top pot_right other_cargo'.split())))
    for split in (['all',0,1] if stage=='E6' else ['all']):
        f=d if split=='all' else d[(d.seed%2==split)&(d.task=='onion')]
        g={k:Counter(zip(t.key,t.ok)) for k,t in f.groupby(['policy_id','partner_id','task'])}
        for i,j in it.combinations(pol if stage=='E6' else target,2):
            for r,t in it.product(sorted(f.partner_id.unique()),sorted(f.task.unique())):
                rows.append([i,j,r,t,split,*compare(g.get((i,r,t),{}),g.get((j,r,t),{}),50 if split=='all' else 20)])
z=pd.DataFrame(rows,columns='A B ref task split U C matched coverage pass_n'.split())
z.to_csv('results/pairs.csv',index=False)
print(z[z.A.eq(target[0])&z.B.eq(target[1])&z.task.eq('onion')].to_string(index=False))
p=z[(z.split=='all')&z.ref.isin(refs)].pivot(index=['A','B'],columns=['ref','task'])
def same(a,b):return (a*b>0).mean()
for t in tasks:
    f=p[p.pass_n.xs(t,axis=1,level=1).all(axis=1)]
    print(t,len(f))
    for m in ['U','C']:
        a,b=[f[m,r,t].to_numpy() for r in refs]
        print(m,same(a,b),np.mean(a*b*rng.choice([-1,1],(1000,len(a)))>0) if len(a) else None)
for r in refs:
    h=z[(z.ref==r)&(z.split!='all')&z.pass_n].pivot(index=['A','B'],columns='split',values='C').dropna()
    print('repeat',r,len(h),same(h[0],h[1]))
out=[]
for (i,j),v in p.iterrows():
    if inv.loc[i,'lineage']==inv.loc[j,'lineage']:continue
    for m in ['C','U']:
        x=v[m].unstack().astype(float).reindex(index=refs,columns=tasks).to_numpy()
        out.append([i,j,m,v.pass_n.all(),(abs(x.mean(axis=1))<=.05).all(),(x>=.15).all(axis=0).any() and (x<=-.15).all(axis=0).any()])
o=pd.DataFrame(out,columns='A B metric support balance crossover'.split())
o.to_csv('results/profiles.csv',index=False)
print(o.groupby(['metric','support','balance','crossover']).size())
