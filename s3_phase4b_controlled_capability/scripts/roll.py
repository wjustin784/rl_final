from audit import *
from capability_wrapper import *
import numpy as np,torch,orjson,gzip,sys,itertools
from experiments import harness
from experiments.s3.evaluate import network_action,ACTION_INDEX
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
@lru_cache(None)
def net(pid):
    r=inv.loc[pid]
    return harness.load_policy(str(Path(r.config).resolve()),str(Path(r.actor).resolve()))
@lru_cache(None)
def environment():return harness.make_env('random1')
def episode(job,raw=False):
    stage,who,cond,pr,seed,e=job
    file=P/'data'/stage/f'{who}_{cond}_{seed}_{e}.gz'
    if not raw and file.exists():return
    env=environment()
    p=1-e
    env.seed(seed)
    obs,_,mask=env.reset()
    assert env.agent_idx==0
    nets=[net(who),net(base)]
    streams=[]
    for j,m in enumerate(nets):
        m.reset(1,2);m.register_control_agent(0,[e,p][j])
        streams.append(torch.Generator().manual_seed(seed*10+e*3+j).get_state())
    u=np.random.default_rng(seed*10+e*3+2).random(400)
    rows=[]
    for t in range(400):
        s=env.base_env.state.to_dict()
        a=[0,0]
        for j,i in enumerate([e,p]):
            torch.set_rng_state(streams[j])
            a[i]=ACTION_INDEX[network_action(nets[j],obs,mask,i)]
            streams[j]=torch.get_rng_state()
            assert mask[i][a[i]]
        proposed=a[p]
        task=opportunity(s,p) if proposed==5 else ''
        if not raw:a[p],task=execute(s,p,proposed,mask[p],pr,u[t])
        masks=np.asarray(mask).tolist()
        obs,_,_,done,info,mask=env.step([[k] for k in a])
        h=env.base_env.state.to_dict()
        events=[event(s,h,i) for i in range(2)]
        for i,k in enumerate(events):
            for q,z in zip('ABD',['PLACEMENT_IN_POT','SOUP_PICKUP','delivery']):
                assert (q==k)==bool(info['shaped_info_by_agent'][i][z]),(q,k,s,h)
        reward=int(sum(info['sparse_r_by_agent']))
        assert reward==20*events.count('D')
        rows.append([s,masks,proposed,a,task,u[t],events,reward])
    assert done[0] and sum(r[-1] for r in rows)==info['episode']['ep_sparse_r']
    data=orjson.dumps([job,rows,h],option=orjson.OPT_SERIALIZE_NUMPY)
    if stage=='test':return orjson.loads(data)
    tmp=file.with_suffix('.tmp')
    tmp.write_bytes(gzip.compress(data,2))
    tmp.replace(file)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage!='calibration':
        grid=json.loads((P/'results/calibration/selected_parameters.json').read_text())['grid']
        if stage in ['pilot','confirmatory']:assert json.loads((P/'results/validation/gate.json').read_text())['pass']
        if stage=='confirmatory':assert json.loads((P/'results/pilot/gate.json').read_text())['pass']
    a,n=seeds[stage]
    jobs=[(stage,r,k,v,s,i) for r in (refs if stage in ['calibration','validation'] else egos) for s in range(a,a+n) for i in range(2) for k,v in grid.items()]
    with ProcessPoolExecutor(6) as pool:
        for j,_ in enumerate(pool.map(episode,jobs)):
            if j%10==9:print(j+1,flush=True)
