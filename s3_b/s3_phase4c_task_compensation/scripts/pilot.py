"""Replay source observations, then fork simulation + both policy streams."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
import random
import numpy as np
import orjson

from common import ROOT, OUT, CFG, H, read, save
from mechanics import Constraint
from run import initialize, propose, advance
from replay import canonical


def snapshot(env,policies):
    b = env.base_env
    return (b.state,b.t,deepcopy(b.game_stats),env.step_count,deepcopy(env.history_sa),
            [(deepcopy(pol._rnn_states),rng.clone()) for pol,rng in policies.values()],
            random.getstate(),np.random.get_state())


def restore(env,policies,saved):
    b = env.base_env
    b.state,b.t,b.game_stats,env.step_count,env.history_sa,states,py,npstate = deepcopy(saved)
    for pair,(memory,rng) in zip(policies.values(),states):
        pair[0]._rnn_states,pair[1] = memory,rng
    random.setstate(py)
    np.random.set_state(npstate)


def continuation(env,obs,mask,policies,p,task,d):
    rows = []
    rule = Constraint(task,d)
    for _ in range(H):
        obs,mask,row,_ = advance(env,obs,mask,policies,p,rule,0.)
        rows.append(row)
    return rows,env.base_env.state.to_dict()


def branch(args):
    source,agent,cases = args
    (_,seed,ref,e,*_),seq,end = read(ROOT/'data/source'/source)
    p = 1-e
    env,obs,mask,policies = initialize(seed,e,agent)
    at = {c['step']:c for c in cases}
    checked = False
    for t,(s,m,q,x,v,w) in enumerate(seq):
        assert canonical(env.base_env.state)==s and np.array_equal(mask,m)
        if t in at and (agent!=ref or not checked):
            case = at[t]
            saved = snapshot(env,policies)
            for cond,d in [('C0',0),('C1' if case['task']=='A' else 'C2',case['duration'])]:
                rows,final = continuation(env,obs,mask,policies,p,case['task'],d)
                assert rows[0][2]==q
                restore(env,policies,saved)
                if agent==ref:
                    actual = orjson.loads(orjson.dumps([rows,final],option=orjson.OPT_SERIALIZE_NUMPY))
                    assert actual==[seq[t:t+H],seq[t+H][0] if t+H<len(seq) else end]
                    checked = True
                    break
                meta = case|dict(agent=agent,condition=cond,duration=d)
                save(ROOT/'data/pilot'/f"{case['id']}_{agent}_{cond}.gz",[meta,rows,final])
        a = propose(policies[e],obs,mask,e)
        assert agent!=ref or a==x[e]
        assert propose(policies[p],obs,mask,p)==q==x[p]
        obs,_,_,_,_,mask = env.step([[i] for i in x])
    assert canonical(env.base_env.state)==end
    return int(checked)


if __name__=='__main__':
    gate = json.loads((OUT/'gate1.json').read_text())
    groups = defaultdict(list)
    for c in json.loads((ROOT/'manifests/scenarios.json').read_text()):
        g = gate.get(c['task'])
        if g and g['passed']:
            groups[c['source']].append(c|dict(duration=g['duration']))
    jobs = [(k,r,cases) for k,cases in groups.items() for r in ['fcp1']+CFG['egos']]
    assert jobs
    with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as pool:
        checks = sum(pool.map(branch,jobs))
    assert checks==len(groups)
    (OUT/'fork_checks.json').write_text(json.dumps(dict(prefixes=len(jobs),native_forks=checks))+'\n')
