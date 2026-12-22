from calibrate import *
for stage in ('validation','pilot'):
    out=P/'results'/stage
    d=pd.read_csv(out/'attempts.csv.gz')
    d['uncompleted_direct']=d.status.ne('direct') & d.status.ne('right_censored')
    d['counter_placement']=d.put.notna()
    d['teammate_uptake']=d.uptake.notna()
    d['verified_handoff']=d.verified.notna()
    d['unknown']=d.status.eq('unknown_handoff')
    d['right_censored']=d.status.eq('right_censored')
    d['direct']=d.status.eq('direct')
    d.groupby(['agent','condition','actor','item'])[['direct','counter_placement','teammate_uptake','verified_handoff','unknown','uncompleted_direct','right_censored']].sum().to_csv(out/'chains.csv')
    rows=[]
    for path in sorted((P/'data'/stage).glob('*.gz')):
        (_,r,k,pr,seed,e),seq,end=read(path)
        p=1-e
        seen=False
        for t,(s,m,q,x,a,u,v,w) in enumerate(seq):
            op=opportunity(s,p)
            if op and not seen and t<=395:
                seen=True
                future=next(((j-t+1,seq[j][6][p]) for j in range(t,t+5) if seq[j][6][p]),(6,''))
                rows.append([r,k,seed,e,t,op,int(v[p]==op),int(future[1]==op),min(6,future[0]) if future[1]==op else 6])
            if v[p]:seen=False
    a=pd.DataFrame(rows,columns='agent condition seed seat step task immediate within5 capped'.split())
    a.to_csv(out/'first_opportunity.csv',index=False)
    g=a.groupby(['condition','task']).agg(n=('seed','size'),now=('immediate','mean'),within5=('within5','mean'),capped=('capped','mean'))
    print(stage,g.round(3))
    g.to_csv(out/'recovery.csv')
