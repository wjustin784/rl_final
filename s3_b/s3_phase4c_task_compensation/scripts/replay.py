"""Replay all primitive actions through the native MDP without checkpoints."""
import json
import sys
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import orjson
from common import ROOT, CFG, OUT, read, H
from mechanics import Constraint, event
from experiments import harness


@lru_cache(None)
def cached_env():
    return harness.make_env(CFG['layout'])


def canonical(state):
    return orjson.loads(orjson.dumps(state.to_dict(),option=orjson.OPT_SERIALIZE_NUMPY))


def verify(path):
    env = cached_env()
    env.reset()
    mdp = env.base_env.mdp
    meta,rows,end = read(path)
    if isinstance(meta,list):
        stage,seed,r,e,c,a,d,prob = meta
    else:
        seed,e,c = meta['seed'],meta['seat'],meta['condition']
        a = meta['task'] if c!='C0' else ''
        d = meta['duration']
        prob = 0
        source = read(ROOT/'data/source'/meta['source'])[1]
        assert rows[0][0]==source[meta['step']][0] and len(rows)==H
        env.base_env.state = type(env.base_env.state).from_dict(rows[0][0])
    p = 1-e
    rule = Constraint(a,d,prob)
    draws = np.random.default_rng(seed*10+e*3+2).random(CFG['length'])
    for s,m,q,x,v,w in rows:
        state = env.base_env.state
        assert canonical(state)==s and np.array_equal(m,env._get_available_actions())
        assert all(m[i][x[i]] for i in (0,1))
        assert rule.execute(s,p,q,m[p],draws[s['timestep']])==x[p]
        nxt,info = mdp.get_state_transition(state,[harness.Action.INDEX_TO_ACTION[i] for i in x])
        assert sum(info['sparse_reward_by_agent'])==w
        assert [event(s,nxt.to_dict(),i) for i in range(2)]==v
        rule.observe(s,v)
        env.base_env.state = nxt
    assert canonical(nxt)==end
    return len(rows)


if __name__=='__main__':
    records = {}
    with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as pool:
        for stage in sys.argv[1:]:
            paths = sorted((ROOT/'data'/stage).glob('*.gz'))
            assert paths
            records[stage] = dict(files=len(paths),steps=sum(pool.map(verify,paths)))
            print(stage,records[stage],flush=True)
    (OUT/'replay.json').write_text(json.dumps(records,indent=2)+'\n')
