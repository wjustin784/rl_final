from shared import *
import subprocess,sys
from experiments.s3.research.effects import traces
from experiments.s3.human import action_pair
from experiments.s3.metrics import held
from s3_b_reanalysis.scripts.extract import context
from types import SimpleNamespace
assert json.loads((M/'gate1.json').read_text())['pass']
grid=('XXXPX','X   P','D X X','O   X','XOSXX')
for stage in ['pilot','formal']:
    path=P/f'data/raw/b3_raw_trajectories/SP_{stage}'
    cfg=M/f'sp_{stage}.json'
    c=json.loads(cfg.read_text())
    if not (path/'episodes.csv').exists():
        subprocess.run([sys.executable,'-m','experiments.s3.research.run','--config',cfg,'--out',path,'--workers','4']+(['--resume'] if (path/'provenance.json').exists() else []),check=True)
    seen=set();rows=[]
    for r,t in traces(path,pd.read_csv(path/'episodes.csv')):
        key=(r.partner,r.ego,r.seat,r.seed)
        assert key not in seen and len(t)==400 and sum(x['sparse_reward'] for x in t)==r.reward
        seen.add(key);i=1-r.seat;v=0
        for k,x in enumerate(t):
            assert not x['partner_manipulation'] and x['intended_joint_action']==x['executed_joint_action']
            assert k==0 or x['state']==t[k-1]['next_state']
            hit=action_pair(x['executed_joint_action'])[i]=='interact'
            if hit:assert context(grid,SimpleNamespace(state=x['state']),i)[1]
            if held(x['state']['players'][i])!=held(x['next_state']['players'][i]):
                assert hit;v+=1
        rows.append(dict(policy_id=r.partner,reference=r.ego,effective=v,episodes=1))
    assert seen=={(a,b,i,s) for a in c['partners'] for b in c['egos'] for i in [0,1] for s in range(c['seed_start'],c['seed_start']+c['seed_count'])}
    a=pd.DataFrame(rows).groupby(['policy_id','reference']).sum().reset_index().assign(checks='pass')
    save(M/f'SP_{stage}_checks.csv',a)
    print(stage,a,flush=True)
