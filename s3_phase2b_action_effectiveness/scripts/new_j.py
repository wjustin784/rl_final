import native_j as j
from native_j import jax,np,json,Path
from agents.overcooked.bc_agent import BCPolicy
from common.save_load_utils import _load_partial
from unittest.mock import patch
import sys
p=Path('s3_phase2b_action_effectiveness')
assert json.loads((p/'manifests/gate1.json').read_text())['pass']
spec={k:v for k,v in j.spec.items() if k in ['ippo_mlp','independent_agent_0','human_proxy']}
for v in spec.values():
    if 'idx_list' in v:v['custom_loader']={'name':'partial_load'}
for i in range(1,5):spec['bc'+str(i)]=dict(spec['human_proxy'],run_id=i)
def cpu_params(bc):
    return _load_partial(str(bc.model_base_dir/str(bc.run_id)), 'params')
with patch.object(BCPolicy,'_load_params',cpu_params):
    agents=j.load_heldout_set(spec,j.env,j.task['TASK_NAME'],j.task['ENV_KWARGS'],j.init)
print(list(agents))
dig={k:j.digest(v[0].bc.params) for k,v in agents.items() if hasattr(v[0],'bc')}
print(dig)
assert len(set(dig.values()))==5
f=p/'manifests/bc.json'
if sys.argv[1]=='audit':
    f.write_text(json.dumps(dig,indent=2));sys.exit()
assert json.loads(f.read_text())==dig
for stage in ['pilot','formal']:
    keys=jax.random.split(jax.random.PRNGKey(88810),10) if stage=='pilot' else j.keys
    out=p/'data/raw/b3_raw_trajectories'/('BC_'+stage)
    out.mkdir(parents=True,exist_ok=True)
    checks=[]
    for i in range(1,5):
        rp,b,m1,_=agents['bc'+str(i)]
        for ref,refid in [('ippo_mlp (1)','J00'),('independent_agent_0','J06')]:
            lp,a,m0,_=agents[ref]
            dest=out/f'BC{i}__{refid}.npz'
            if not dest.exists():
                x=jax.device_get(j.make_runner(lp,rp,m0,m1)(keys,a,b))
                tmp=dest.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**x,keys=np.asarray(keys));tmp.rename(dest)
            with np.load(dest) as z:x=dict(z)
            assert np.array_equal(keys,x['keys']) and x['done'][:,-1].all() and not x['done'][:,:-1].any() and (x['time']==np.arange(401)).all()
            assert (x['mask']==1).all() and (x['actions']>=0).all() and (x['actions']<6).all()
            assert np.allclose(x['reward'],x['sparse']+x['shaped'])
            changed=x['inv'][:,1:]!=x['inv'][:,:-1]
            assert (x['actions'][changed]==5).all() and np.abs(np.diff(x['pos'].astype(int),axis=1)).sum(-1).max()<=1
            if stage=='pilot':
                check=jax.jit(lambda key:j.run_single_episode(key,j.env,a,lp,b,rp,j.T,m0,m1))(keys[0])
                assert np.allclose(check['base_return'],x['sparse'][0].sum(0))
                assert np.allclose(check['returned_episode_returns'],x['reward'][0].sum(0),atol=.001)
            checks.append(dict(policy_id=f'BC{i}',reference=refid,episodes=len(keys),effective=int(changed[:,:,1].sum()),checks='pass'))
            print(stage,checks[-1])
    (p/f'manifests/BC_{stage}.json').write_text(json.dumps(checks,indent=2))
