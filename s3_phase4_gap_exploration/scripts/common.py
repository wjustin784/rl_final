import pandas as pd,numpy as np
d=pd.concat([pd.read_csv('data/'+s+'.csv.gz') for s in ('E6','E7')],ignore_index=True)
p=['bias1_final','bias2_final']
refs=['fcp1','script','fcp2','sp1']
d=d[d.policy_id.isin(p)&(d.task=='onion')&(d.start<=387)].copy()
d['cell']=d.groupby('player_index start_xy start_dir pot_top pot_right other_cargo'.split()).ngroup()
x=d.groupby(['partner_id','policy_id','cell']).size().unstack(fill_value=0)
assert len(x)==8
w=x.min()
w=w[w>0]
print('8-way common cells, weight',len(w),w.sum())
out=[]
for t in [8,10,12,16,20,400]:
    f=d.assign(ok=(d.end=='complete')&(d.duration<=t))
    v=f.groupby(['partner_id','policy_id','cell']).ok.mean().unstack()[w.index]@w/w.sum()
    for r in refs:out.append([r,t,w.sum(),*v[r].loc[p],100*(v[r,p[0]]-v[r,p[1]])])
o=pd.DataFrame(out,columns='ref horizon weight p1 p2 pp'.split())
print(o.pivot(index='horizon',columns='ref',values='pp').round(2))
o.to_csv('results/common.csv',index=False)
