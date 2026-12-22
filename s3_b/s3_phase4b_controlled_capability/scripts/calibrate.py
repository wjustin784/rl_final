from audit import *
from capability_wrapper import *
import orjson,gzip,sys,itertools,numpy as np
def read(f):return orjson.loads(gzip.decompress(f.read_bytes()))
def measure(f):
    (stage,r,k,pr,seed,e),rows,end=read(f)
    p=1-e
    c=dict(agent=r,condition=k,seed=seed,seat=e,pA=pr[0],pB=pr[1],reward=0,cost=0,max_run=0)
    for a in 'AB':
        for x in ['opp','proposal','supp','lost','attempt','direct','time','timed','eligible12']:c[a+x]=0
    for i in 'EP':
        for a in 'ABD':c[i+a]=0
    run=0
    hist={}
    assert len(rows)==400
    for t,(s,m,q,x,a,u,v,w) in enumerate(rows):
        h=rows[t+1][0] if t<399 else end
        assert s['timestep']==t and execute(s,p,q,m[p],pr,u)==(x[p],a) and m[e][x[e]]
        assert [event(s,h,j) for j in [0,1]]==v and w==20*v.count('D')
        c['reward']+=w
        changed=q!=x[p]
        run=run+1 if changed else 0
        c['max_run']=max(run,c['max_run'])
        c['cost']+=changed
        op=opportunity(s,p)
        if op:c[op+'opp']+=1
        if a:
            c[a+'proposal']+=1;c[a+'supp']+=changed
            c[a+'lost']+=not changed and v[p]!=a
        for j,prefix in [(p,'P'),(e,'E')]:
            if v[j] in ['A','B','D']:c[prefix+v[j]]+=1
        if v[p] in ('A','B'):
            b=v[p]
            assert b in hist and b==a
            dt=t-hist.pop(b)
            c[b+'direct']+=1;c[b+'time']+=dt
            c[b+'timed']+=dt<=12 and t-dt<=387
        if v[p]=='take' and held(h['players'][p]) in ('onion','dish'):
            b='A' if held(h['players'][p])=='onion' else 'B'
            hist[b]=t;c[b+'attempt']+=1;c[b+'eligible12']+=t<=387
        if v[p]=='put':hist.clear()
    c['units']=c['PA']/3+c['PB']
    for a in 'ABD':c['team'+a]=c['P'+a]+c['E'+a]
    return c
def summarize(d):
    g=d.groupby(['agent','condition'])
    z=g.mean(numeric_only=True)
    z['episodes']=g.size()
    for a in 'AB':
        for n,x,y in [('supp_rate','supp','proposal'),('success','direct','opp'),('duration','time','direct'),('completion','direct','attempt'),('by12','timed','eligible12')]:
            z[a+n]=z[a+x]/z[a+y].replace(0,np.nan)
    z['prep_share']=z.PA/(z.PA+z.PB)
    z['units_drop']=z.groupby(level=0).units.transform(lambda v:v.loc[(v.name,'P0')])-z.units
    return z
def process(stage):
    out=P/'results'/stage;out.mkdir(exist_ok=True)
    d=pd.DataFrame([measure(f) for f in sorted((P/'data'/stage).glob('*.gz'))])
    assert len(d)==seeds[stage][1]*4*(15 if stage=='calibration' else 4)
    assert not d.duplicated(['seed','seat','condition','agent']).any()
    d.to_csv(out/'episode_metrics.csv',index=False)
    summarize(d).to_csv(out/'by_agent.csv')
    z=summarize(d.assign(agent='all')).droplevel(0)
    z.to_csv(out/'intervention_grid.csv')
    print(z[['pA','pB','cost','Asupp','Bsupp','Asuccess','Bsuccess','reward']].round(3))
    return out,d,z
if __name__=='__main__':
    out,d,z=process('calibration')
    combos=[]
    for a,b,m in itertools.product(*[[k for k in grid if k.startswith(l)] for l in 'ABM']):
        if grid[m][0]>=grid[a][0] or grid[m][1]>=grid[b][1]:continue
        s=z.loc[[a,b,m]]
        dev=max(abs(s.cost/s.cost.mean()-1))
        ok=min(s.cost)>=2 and dev<=.2 and min(s.reward)>0 and min(s.loc[m,['Asupp','Bsupp']])*20>=5
        combos.append(dict(a=a,b=b,m=m,dev=dev,cost=s.cost.mean(),ok=ok))
    f=pd.DataFrame(combos).sort_values(['ok','dev','cost'],ascending=[False,True,False])
    f.to_csv(out/'triples.csv',index=False)
    best=f.iloc[0]
    print(best)
    assert best.ok
    (out/'selected_parameters.json').write_text(json.dumps(dict(base=base,grid={f'P{i}':grid[k] for i,k in enumerate(['P0',best.a,best.b,best.m])}),indent=2))
