import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rng=np.random.default_rng(421)
rows=[]
for stage,refs in [('E6',['fcp1','script']),('E7',['fcp2','sp1'])]:
    d=pd.read_csv('data/'+stage+'.csv.gz')
    d=d[d.start<=387].copy()
    assert (d.duration==d.stop-d.start).all()
    assert d.groupby('task').origin.nunique().max()==1
    d['cell']=d.groupby('player_index start_xy start_dir pot_top pot_right other_cargo'.split()).ngroup()
    assert d.cell.notna().all()
    d['fast']=((d.end=='complete')&(d.duration<=12)).astype(int)
    d['direct']=(d.end=='complete').astype(int)
    d['exit']=(d.end=='counter_exit').astype(int)
    draws=np.vstack([np.ones(25),rng.multinomial(25,[.04]*25,2000)])
    for a,b,t in [('bias1_final','bias2_final','onion')]+([('bias10_final','bias7_mid',t) for t in ['onion','plate','soup']] if stage=='E6' else []):
        for r in refs:
            f=d[(d.task==t)&d.policy_id.isin([a,b])&(d.partner_id==r)]
            x=[]
            for p in [a,b]:
                q=f[f.policy_id==p]
                v=np.zeros((25,f.cell.max()+1,4))
                np.add.at(v,(q.seed-d.seed.min(),q.cell),np.c_[np.ones(len(q)),q[['fast','direct','exit']]])
                x.append(v)
            keep=np.minimum(*[v[:,:,0].sum(0) for v in x])>0
            l,h=[(draws@v[:,keep].reshape(25,-1)).reshape(len(draws),-1,4) for v in x]
            w=np.minimum(l[:,:,0],h[:,:,0])
            def rate(v):return (w[:,:,None]*v[:,:,1:]/v[:,:,:1].clip(min=1)).sum(1)/w.sum(1)[:,None]
            u,v=rate(l),rate(h)
            for k,name in enumerate(['fast','direct','exit']):
                diff=100*(u-v)[:,k]
                rows.append([a,b,t,r,name,int(w[0].sum()),100*u[0,k],100*v[0,k],diff[0],*np.percentile(diff,[2.5,97.5])])
out=pd.DataFrame(rows,columns='A B task ref event matched A_pct B_pct pp low high'.split())
out.to_csv('results/detail.csv',index=False)
f=out[(out.A=='bias1_final')&(out.event=='fast')]
print(out.round(2).to_string(index=False))
for i in [0,1,slice(0,2)]:
    print('MAE',abs(f.pp.iloc[2:]-f.pp.iloc[i].mean()).mean())
fig,ax=plt.subplots(figsize=(9,4.6))
fig.subplots_adjust(left=.21,bottom=.29,top=.78,right=.96)
ax.axvline(0,color='#778899',lw=1)
for y,(_,r) in enumerate(f.iterrows()):
    ax.errorbar(r.pp,y,xerr=[[r.pp-r.low],[r.high-r.pp]],fmt='o',capsize=5,color=['#206484','#206484','#b35523','#b35523'][y])
    ax.text(r.high+1,y,f'{r.pp:+.1f}',va='center')
ax.set(yticks=range(4),yticklabels=[f'{r.ref}   n={r.matched}' for _,r in f.iterrows()],xlim=(-36,32),ylim=(3.6,-.6),xlabel='Direct onion completion within 12 steps   |   bias1_final minus bias2_final (pp)')
fig.text(.045,.91,'Within-reference matching gives SP1 the opposite sign',fontsize=15,weight='bold')
fig.text(.045,.84,'Coordination Ring   /   400 steps   /   original mask   /   25 seeds × both seats per policy and partner')
fig.text(.045,.07,'n = common attempt weight per side. 95% paired seed bootstrap CI (2,000 draws).\nSource   results/detail.csv   •   exploratory reuse of E6 and E7',fontsize=9)
fig.savefig('figures/transfer.png',dpi=180)
