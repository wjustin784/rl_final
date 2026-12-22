"""Native JaxAHT policies and environment. Match common.run_episodes input and key handling."""
from pathlib import Path
import hashlib,json,os
import yaml
import numpy as np
import jax
import jax.numpy as jnp
from envs import make_env
from envs.log_wrapper import LogWrapper
from evaluation.heldout_core import load_heldout_set
from common.run_episodes import run_single_episode
from common.save_load_utils import load_checkpoints
from jaxmarl.environments.overcooked.common import OBJECT_TO_INDEX,DIR_TO_VEC

P=Path('s3_phase2_existing_partners')
repo=P/'external/jax-aht'
cfg=yaml.safe_load((repo/'evaluation/configs/global_heldout_settings.yaml').read_text())
task=yaml.safe_load((repo/'evaluation/configs/task/overcooked-v1/coord_ring.yaml').read_text())
settings=cfg['global_heldout_settings']
spec=cfg['heldout_set'][task['TASK_NAME']]
env=LogWrapper(make_env(task['ENV_NAME'],task['ENV_KWARGS']))
native=env._env.env
N=settings['NUM_EVAL_EPISODES']
T=task['ROLLOUT_LENGTH']
root=jax.random.PRNGKey(settings['EVAL_SEED'])
_,init,_,rollout=jax.random.split(root,4)
keys=jax.random.split(rollout,N+1)[1:]

def record(s):
    return dict(pos=s.agent_pos,dir=s.agent_dir,dir_idx=s.agent_dir_idx,inv=s.agent_inv,
                maze=s.maze_map,time=s.time,terminal=s.terminal)

def make_runner(left,right,mode0,mode1):
    def run(key,a,b):
        k,reset=jax.random.split(key)
        obs,s=env.reset(reset)
        h=tuple(policy.init_hstate(1,aux_info={'agent_id':i}) for i,policy in enumerate((left,right)))
        def step(carry,t):
            rng,s,obs,h,prev,rews=carry
            mask=env.get_avail_actions(s)
            rng,k0,k1,ks=jax.random.split(rng,4)
            acts={};hs=[]
            for i,(policy,param,mode,kr) in enumerate(((left,a,mode0,k0),(right,b,mode1,k1))):
                name=env.agents[i]
                aux=(prev[0].reshape(1,1,-1),prev.reshape(1,1,-1),rews[0].reshape(1,1,1)) if i==0 else None
                act,hnew=policy.get_action(params=param,obs=obs[name].reshape(1,1,-1),done=jnp.zeros((1,1),bool),
                        avail_actions=mask[name].astype(jnp.float32),hstate=h[i],rng=kr,aux_obs=aux,env_state=s,test_mode=mode)
                acts[name]=act.squeeze()
                hs.append(hnew)
            nextobs,nxt,reward,done,info=env.step(ks,s,acts)
            # Log the physical state before auto-reset on the final transition.
            old=s.env_state.env_state
            actual=jax.lax.cond(done['__all__'],lambda _:native.step_env(jax.random.split(ks)[0],old,acts)[1],
                                lambda _:nxt.env_state.env_state,None)
            av=jnp.stack([mask[n] for n in env.agents])
            aa=jnp.stack([acts[n] for n in env.agents])
            rr=jnp.stack([reward[n] for n in env.agents])
            return (rng,nxt,nextobs,tuple(hs),jax.nn.one_hot(aa,6),rr),dict(**record(actual),actions=aa,mask=av,
                    sparse=info['base_reward'],shaped=info['shaped_reward'],done=done['__all__'],reward=rr)
        carry=(k,s,obs,h,jnp.zeros((2,6)),jnp.zeros(2))
        _,seq=jax.lax.scan(step,carry,None,length=T)
        for field,x in record(s.env_state.env_state).items():
            seq[field]=jnp.concatenate([jnp.asarray(x)[None],seq[field]])
        return seq
    return jax.jit(jax.vmap(run,in_axes=(0,None,None)))

def digest(params):
    d=hashlib.sha256()
    for path,v in jax.tree_util.tree_flatten_with_path(params)[0]:
        a=np.asarray(v)
        d.update(str((jax.tree_util.keystr(path),a.shape,a.dtype.str)).encode()+a.tobytes())
    return d.hexdigest()

def main():
    assert len((P/'manifests/jax_files.csv').read_text().splitlines())>1
    print('layouts',native.layout,'actions',native.action_set)
    shapes={}
    for name,v in spec.items():
        if 'idx_list' in v:
            v['custom_loader']={'name':'partial_load'}
            tree=load_checkpoints(v['path'],v['ckpt_key'],v['custom_loader'])
            sh=jax.tree.leaves(tree)[0].shape
            print(name,sh,v['idx_list'])
            shapes[name]=sh
            del tree
    # BC's saved CUDA sharding needs the same CPU placement as the other trained networks.
    from agents.overcooked.bc_agent import BCPolicy
    from common.save_load_utils import _load_partial
    from unittest.mock import patch
    def cpu_params(bc):
        return _load_partial(str(bc.model_base_dir/str(bc.run_id)), 'params')
    with patch.object(BCPolicy,'_load_params',cpu_params):
        agents=load_heldout_set(spec,env,task['TASK_NAME'],task['ENV_KWARGS'],init)
    assert len(agents)==18
    rows=[]
    for i,(name,(policy,param,mode,_)) in enumerate(agents.items()):
        base=name.split(' (')[0]
        c=spec[base]
        index=None if 'idx_list' not in c else c['idx_list'][sum(r['base']==base for r in rows)]
        shape=shapes.get(base,[])
        outside=index is not None and any(a>=b for a,b in zip(np.atleast_1d(index),shape))
        if base=='human_proxy': param=policy.bc.params
        rows.append(dict(policy_id=f'J{i:02}',name=name,base=base,index=index,shape=shape,
                         in_bounds=not outside,mode=bool(mode),params_sha256=digest(param) if param is not None else None))
        print(rows[-1])
    meta=dict(entries=rows,actions=native.action_set.tolist(),directions=DIR_TO_VEC.tolist(),objects=OBJECT_TO_INDEX,
              obs=env.observation_space('agent_1').shape,task=task,seed=settings['EVAL_SEED'],episodes=N,
              layout={k:np.asarray(native.layout[k]).tolist() for k in ['wall_idx','agent_idx','pot_idx','goal_idx','onion_pile_idx','plate_pile_idx']})
    (P/'manifests/jax_loaded.json').write_text(json.dumps(meta,indent=2))
    runners={}
    out=P/'data/raw/j'
    out.mkdir(exist_ok=True)
    if os.getenv('S3_VERIFY_UPSTREAM')=='1':
        checks=[]
        for ref in ['ippo_mlp (1)','independent_agent_0']:
            lp,a,m0,_=agents[ref]
            refid=rows[list(agents).index(ref)]['policy_id']
            for row,(rp,b,m1,_) in zip(rows,agents.values()):
                stem=row['policy_id']+'__'+refid
                with np.load(out/(stem+'.npz')) as z:
                    k=(id(lp),id(rp),m0,m1)
                    if k not in runners:
                        def evaluate(key,a,b,lp=lp,rp=rp,m0=m0,m1=m1):
                            ans=run_single_episode(key,env,a,lp,b,rp,T,m0,m1)
                            return ans['base_return'],ans['returned_episode_returns']
                        runners[k]=jax.jit(jax.vmap(evaluate,in_axes=(0,None,None)))
                    base,total=runners[k](keys,a,b)
                    diff=float(np.max(np.abs(np.asarray(total)-z['reward'].sum(1))))
                    assert np.allclose(base,z['sparse'].sum(1)) and diff<.002,(stem,diff)
                    checks.append(dict(pair=stem,episodes=N,base_equal=True,max_total_error=diff))
                    print(checks[-1])
        (P/'manifests/upstream_checks.json').write_text(json.dumps(checks,indent=2))
        return
    for ref in ['ippo_mlp (1)','independent_agent_0']:
        lp,a,m0,_=agents[ref]
        refid=rows[list(agents).index(ref)]['policy_id']
        for row,(rp,b,m1,_) in zip(rows,agents.values()):
            dest=out/(row['policy_id']+'__'+refid+'.npz')
            if dest.exists():continue
            k=(id(lp),id(rp),m0,m1)
            if k not in runners:
                runners[k]=make_runner(lp,rp,m0,m1)
            x=jax.device_get(runners[k](keys,a,b))
            assert x['done'][:,-1].all() and not x['done'][:,:-1].any() and (x['time']==np.arange(401)).all()
            assert (x['mask']==1).all() and (x['actions']>=0).all() and (x['actions']<6).all()
            assert np.allclose(x['reward'],x['sparse']+x['shaped'])
            if row['policy_id']=='J00' and refid=='J00':
                check=jax.jit(lambda key:run_single_episode(key,env,a,lp,b,rp,T,m0,m1))(keys[0])
                assert np.allclose(check['base_return'],x['sparse'][0].sum(0))
                assert np.allclose(check['returned_episode_returns'],x['reward'][0].sum(0),atol=.001)
            temp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(temp,**x,keys=np.asarray(keys))
            temp.rename(dest)
            print(dest,x['sparse'][:,:,0].sum(1).mean())
if __name__=='__main__': main()
