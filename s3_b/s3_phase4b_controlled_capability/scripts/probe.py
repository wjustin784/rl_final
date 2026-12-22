from calibrate import *
from roll import environment,harness
grid=json.loads((P/'results/calibration/selected_parameters.json').read_text())['grid']
env=environment()
mdp=env.base_env.mdp
env.reset()
State=type(env.base_env.state)
out=[]
for f in sorted((P/'data/validation').glob('*_P0_*.gz')):
    (_,r,k,pr,seed,e),rows,end=read(f)
    p=1-e
    for t,(s,m,q,x,a,u,v,w) in enumerate(rows):
        op=opportunity(s,p)
        if not op:continue
        for l,probs in grid.items():
            b,_=execute(s,p,q,m[p],probs,u)
            y=x.copy();y[p]=b
            h,info=mdp.get_state_transition(State.from_dict(s),[harness.Action.INDEX_TO_ACTION[i] for i in y])
            ev=event(s,h.to_dict(),p)
            if l=='P0':
                assert ev==v[p] and sum(info['sparse_reward_by_agent'])==w
                assert orjson.loads(orjson.dumps(h.to_dict()))==(rows[t+1][0] if t<399 else end)
            out.append([r,seed,e,t,l,op,int(q==5),int(q!=b),int(ev==op)])
d=pd.DataFrame(out,columns='agent seed seat step condition task proposal suppress success'.split())
d.to_csv(P/'results/validation/probes.csv',index=False)
print(d.groupby(['task','condition']).agg(n=('step','size'),proposed=('proposal','sum'),suppressed=('suppress','sum'),completed=('success','sum')))
