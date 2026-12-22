from calibrate import *
from experiments.s3.research.routes import eta_to_task
G=('XXXPX','X   P','D X X','O   X','XOSXX')
def extract(stage):
    out=P/'results'/stage
    attempts=[];dec=[];opp=[];eps=[]
    for f in sorted((P/'data'/stage).glob('*.gz')):
        (_,r,k,pr,seed,e),rows,end=read(f)
        p=1-e
        meta=dict(agent=r,condition=k,seat=e,seed=seed)
        waiting={};carrying={};pending={};start=len(attempts)
        nxt=0
        for t,(s,m,q,x,a,u,v,w) in enumerate(rows):
            h=rows[t+1][0] if t<399 else end
            lvl=levels(s)
            z=opportunity(s,p)
            if z:
                opp.append(meta|dict(step=t,task=z,ctx=str((e,lvl,face(s['players'][p]),held(s['players'][e]))),proposal=q==5,supp=q!=x[p],success=v[p]==z))
            if stage!='calibration' and nxt<=t<=380 and 4 in lvl and min(lvl)<3 and not held(s['players'][e]):
                l=[eta_to_task(G,s,e,j) for j in ('prep','plate')]
                if all(j is not None and j<=15 for j in l):
                    result,delay=next(((rows[j][6][e],j-t+1) for j in range(t,t+20) if rows[j][6][e] in ['A','B']),('none',np.nan))
                    dec.append(meta|dict(step=t,ctx=str((e,lvl.index(4),l[0]<=l[1])),etaA=l[0],etaB=l[1],result=result,latency=delay))
                    nxt=t+20
            for i in [0,1]:
                ev=v[i]
                if not ev:continue
                pos=face(s['players'][i])
                if ev=='take':
                    item=held(h['players'][i])
                    if pos in waiting:
                        prev=waiting.pop(pos)
                        assert prev['item']==item
                        if prev['giver']!=i:
                            prev.update(uptake=t,status='unknown_handoff')
                            pending[i]=prev
                        else:prev.update(status='self_retake')
                    rec=meta|dict(giver=i,actor='ego' if i==e else 'partner',item=item,start=t,status='right_censored',put=None,uptake=None,verified=None,stop=None)
                    attempts.append(rec);carrying[i]=rec
                else:
                    rec=carrying.pop(i)
                    rec.update(stop=t)
                    prev=pending.pop(i,None)
                    if ev=='put':
                        assert pos not in waiting
                        rec.update(put=t,status='unknown_handoff')
                        waiting[pos]=rec
                    else:
                        assert ev==dict(onion='A',dish='B',soup='D')[rec['item']]
                        rec.update(status='direct')
                        if prev:prev.update(status='verified',verified=t)
                        if ev=='B':
                            rec=meta|dict(giver=i,actor='ego' if i==e else 'partner',item='soup',start=t,status='right_censored',put=None,uptake=None,verified=None,stop=None)
                            attempts.append(rec);carrying[i]=rec
        group=attempts[start:]
        eps.append(meta|{role+'_'+name:sum(rec['actor']==role and rec[key]!=None for rec in group) for role in ('ego','partner') for name,key in [('put','put'),('uptake','uptake'),('verified','verified')]})
    for name,rows in [('attempts',attempts),('handoffs',eps),('opportunities',opp),('decisions',dec)]:
        if rows:pd.DataFrame(rows).to_csv(out/(name+'.csv.gz'),index=False)
    for name,rows in [('task',opp),('choice',dec)]:
        if not rows:continue
        z=pd.DataFrame(rows)
        if name=='choice':
            for t in ('A','B','none'):z[t]=(z.result==t).astype(int)
        res=[]
        for key,f in z.groupby(['agent','task'] if name=='task' else 'agent'):
            g=f.groupby(['condition','ctx'])
            n=g.size().unstack(fill_value=0).reindex(['P0','P1','P2','P3'],fill_value=0)
            weights=n.min()
            for k in n.index:
                v=dict(agent=key[0] if name=='task' else key,task=key[1] if name=='task' else 'choice',condition=k,raw=n.loc[k].sum(),common=weights.sum())
                for col in (['success','proposal','supp'] if name=='task' else ['A','B','none','latency']):
                    y=g[col].mean().unstack().reindex(n.index).loc[k]
                    den=weights[y.notna()].sum()
                    v[col]=(weights*y).sum()/den if den else np.nan
                    v[col+'_raw']=f[f.condition==k][col].mean()
                res.append(v)
        pd.DataFrame(res).to_csv(out/(name+'_common.csv'),index=False)
if __name__=='__main__':
    for s in sys.argv[1:]:extract(s)
