import csv
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from common import CFG, ROOT, conditions, save, seeds
from mechanics import Constraint, event
from experiments import harness
from experiments.s3.evaluate import network_action, ACTION_INDEX

with open(ROOT/'manifests/checkpoint_inventory.csv') as f:
    inventory = {row['policy_id']:row for row in csv.DictReader(f)}


@lru_cache(None)
def net(name):
    row = inventory[name]
    paths = []
    for k, h in [('config','config_sha256'),('actor','sha256')]:
        path = Path(row[k]).resolve()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row[h]
        paths.append(str(path))
    return harness.load_policy(*paths)


@lru_cache(None)
def environment():
    return harness.make_env(CFG['layout'])


def initialize(seed, seat, agent):
    env = environment()
    env.seed(seed)
    obs, _, mask = env.reset()
    assert env.agent_idx == 0 and env.use_available_actions
    policies = {}
    for j, (i,name) in enumerate([(seat,agent),(1-seat,CFG['partner'])]):
        policy = net(name)
        policy.reset(1,2)
        policy.register_control_agent(0,i)
        policies[i] = [policy,torch.Generator().manual_seed(seed*10+seat*3+j).get_state()]
    return env, obs, mask, policies


def propose(pair, obs, mask, i):
    torch.set_rng_state(pair[1])
    action = ACTION_INDEX[network_action(pair[0],obs,mask,i)]
    pair[1] = torch.get_rng_state()
    assert mask[i][action]
    return action


def advance(env, obs, mask, policies, p, rule, u):
    s = env.base_env.state.to_dict()
    actions = [propose(policies[i],obs,mask,i) for i in range(2)]
    q = actions[p]
    actions[p] = rule.execute(s,p,q,mask[p],u)
    masks = np.asarray(mask).tolist()
    obs,_,_,done,info,mask = env.step([[k] for k in actions])
    h = env.base_env.state.to_dict()
    events = [event(s,h,i) for i in range(2)]
    for i,ev in enumerate(events):
        for k,n in zip('ABD',['PLACEMENT_IN_POT','SOUP_PICKUP','delivery']):
            assert (k == ev) == bool(info['shaped_info_by_agent'][i][n])
    reward = int(sum(info['sparse_r_by_agent']))
    assert reward == 20*events.count('D')
    rule.observe(s,events)
    return obs,mask,[s,masks,q,actions,events,reward],done[0]


def episode(job):
    stage, seed, agent, seat, cond, task, duration, prob = job
    path = ROOT/'data'/stage/f'{seed}_{agent}_{seat}_{cond}.gz'
    if path.exists():
        return
    env,obs,mask,policies = initialize(seed,seat,agent)
    rule = Constraint(task,duration,prob)
    rows = []
    for u in np.random.default_rng(seed*10+seat*3+2).random(CFG['length']):
        obs,mask,row,done = advance(env,obs,mask,policies,1-seat,rule,u)
        rows.append(row)
    assert done
    save(path,[job,rows,env.base_env.state.to_dict()])


def jobs(stage):
    return [(stage,s,r,e,*k) for s in seeds(stage) for r in CFG['references']
            for e in range(2) for k in conditions(stage)]


if __name__ == '__main__':
    stage = sys.argv[1]
    assert stage in ('development','validation')
    work = jobs(stage)
    with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as pool:
        for i,_ in enumerate(pool.map(episode,work),1):
            if i%12==0 or i==len(work):
                print(stage, i,len(work), flush=True)
