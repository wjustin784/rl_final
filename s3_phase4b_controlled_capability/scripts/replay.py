from roll import *
from calibrate import read
def verify(f):
    (stage,who,k,pr,seed,e),rows,end=read(f)
    env=environment()
    env.seed(seed)
    env.reset()
    mdp=env.base_env.mdp
    u=np.random.default_rng(seed*10+e*3+2).random(400)
    probs=grid if stage=='calibration' else json.loads((P/'results/calibration/selected_parameters.json').read_text())['grid']
    assert pr==probs[k]
    for t,(s,m,q,x,a,b,v,w) in enumerate(rows):
        state=env.base_env.state
        assert orjson.loads(orjson.dumps(state.to_dict()))==s
        assert np.array_equal(m,env._get_available_actions()) and b==u[t]
        assert execute(s,1-e,q,m[1-e],pr,b)==(x[1-e],a)
        nxt,info=mdp.get_state_transition(state,[harness.Action.INDEX_TO_ACTION[i] for i in x])
        assert sum(info['sparse_reward_by_agent'])==w
        env.base_env.state=nxt
    assert orjson.loads(orjson.dumps(nxt.to_dict()))==end
    return len(rows)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for stage in ['calibration','validation','pilot']:
            print(stage,sum(pool.map(verify,sorted((P/'data'/stage).glob('*.gz')))),flush=True)
