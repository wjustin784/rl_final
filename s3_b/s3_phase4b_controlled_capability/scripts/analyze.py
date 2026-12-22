from validate_partners import *
def stats(stage):
    out=P/'results'/stage
    d=pd.read_csv(out/'episode_metrics.csv').merge(pd.read_csv(out/'handoffs.csv.gz'),validate='1:1')
    a,n=seeds[stage]
    w=np.random.default_rng(a+999).multinomial(n,[1/n]*n,10000)/n
    rows=[];diff=[];cache={}
    def summary(label,m,y):
        y=np.array(y);b=w@y
        q=np.percentile(y,[25,50,75])
        return dict(agent=label,metric=m,seeds=n,mean=y.mean(),median=q[1],q25=q[0],q75=q[2],iqr=q[2]-q[0],low=np.percentile(b,2.5),high=np.percentile(b,97.5))
    def contrast(label,m,name,y):
        row=summary(label,m,y)
        row.update(contrast=name,abs_difference=abs(y.mean()),dz=y.mean()/y.std(ddof=1) if y.std() else np.nan)
        diff.append(row)
        return row
    for (r,k),t in d.groupby(['agent','condition']):
        f=t.groupby('seed').mean(numeric_only=True)
        assert list(f.index)==list(range(a,a+n)) and len(t)==n*2
        cache[r,k]=f
        for m in f.columns.difference(['seat']):
            rows.append(summary(r,m,f[m])|dict(condition=k,zero_returns=int((t.reward==0).sum()),episodes=len(t)))
        for m,u,v in [('rate','cost',None)]+[(z+l,z+i,z+j) for z in 'AB' for l,i,j in [('success','direct','opp'),('supp_rate','supp','proposal'),('duration','time','direct'),('by12','timed','eligible12'),('completion','direct','attempt')]]:
            numer=f[u] if v else f.cost
            denom=f[v] if v else f.Aproposal+f.Bproposal
            with np.errstate(invalid='ignore',divide='ignore'):
                y=(w@numer)/(w@denom)
            if not denom.sum():continue
            q=(numer/denom.replace(0,np.nan)).quantile([.25,.5,.75]).values
            rows.append(dict(agent=r,condition=k,metric=m,seeds=n,episodes=2*n,mean=numer.sum()/denom.sum(),median=q[1],q25=q[0],q75=q[2],iqr=q[2]-q[0],low=np.nanpercentile(y,2.5),high=np.nanpercentile(y,97.5),denominator=2*denom.sum()))
    pd.DataFrame(rows).to_csv(out/'stats.csv',index=False)
    if stage=='calibration':return
    agents=egos if stage!='validation' else refs
    changes={};qual=False;exposed=True;dev={}
    for r in agents:
        f=[cache[r,'P'+str(i)] for i in range(4)]
        c=np.array([z.cost.mean() for z in f[1:]])
        dev[r]=max(abs(c/c.mean()-1))
        exposed &= bool(c.min()>=1 and f[1].Aopp.sum()*2>=20 and f[2].Bopp.sum()*2>=20)
        for i,j in [(0,1),(0,2),(0,3),(2,1),(3,1),(3,2)]:
            name=f'D{j}' if i==0 else f'D{j}-D{i}'
            contrast(r,'reward',name,f[i].reward-f[j].reward)
            for m in ['EA','EB','ED','PA','PB','PD','teamA','teamB','teamD','cost','partner_verified','ego_verified']:
                val=contrast(r,m,f'P{j}-P{i}',f[j][m]-f[i][m])
                if (i,j,m) in [(0,1,'EA'),(0,2,'EB')]:
                    other='teamB' if j==1 else 'teamA'
                    delta=f[j].mean()-f[0].mean()
                    qual |= bool(val['low']>0 and f[j][m].mean()>f[3-j][m].mean() and delta['P'+m[1]]<0 and min(delta['team'+m[1]],delta[other],delta.reward)>=0)
        changes[r]=f[2].reward-f[1].reward
    interaction=contrast('interaction','reward','D1-D2',changes[agents[0]]-changes[agents[1]])
    z=pd.DataFrame(diff)
    z.to_csv(out/'differences.csv',index=False)
    print(z[z.metric=='reward'][['agent','contrast','mean','low','high','dz']].round(3).to_string(index=False))
    if stage=='pilot':
        passed=exposed and max(dev.values())<=.2 and (qual or interaction['low']*interaction['high']>0)
        res=dict(exposure=exposed,relative_cost_deviation=dev,compensation_signal=qual)
        res['pass']=bool(passed)
        print(res)
        (out/'gate.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':
    for stage in sys.argv[1:]:stats(stage)
