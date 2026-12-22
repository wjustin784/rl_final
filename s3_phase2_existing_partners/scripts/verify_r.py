import sys, json, gzip, hashlib
from pathlib import Path
import pandas as pd
from experiments.s3.research.effects import traces
from experiments.s3.research.run import reference
from experiments.s3.human import action_pair
from s3_b_reanalysis.scripts.extract import context
from types import SimpleNamespace
p=Path('s3_phase2_existing_partners')
grid=('XXXPX','X   P','D X X','O   X','XOSXX')
policies,_=reference('random1')
seen=set()
start=None
stage=sys.argv[1]
for path in [Path('experiments/s3/results/research/coverage'),p/'data/raw/r_pilot']+([p/'data/raw/r_expansion'] if stage=='expansion' else []):
    data=pd.read_csv(path/'episodes.csv').query('group=="R"')
    prov=json.loads((path/'provenance.json').read_text())['identity']
    assert all(prov['config']['partners'][k]==spec for k,spec in policies.items())
    for fn,digest in prov['artifacts'].items():
        assert hashlib.sha256((Path('experiments/external/policy_pool')/fn.split('policy_pool/')[-1]).read_bytes()).hexdigest()==digest
    for r,t in traces(path,data):
        key=(r.partner,r.ego,r.seat,r.seed)
        assert key not in seen and len(t)==400
        seen.add(key)
        start=start or t[0]['state']
        assert t[0]['state']==start and sum(x['sparse_reward'] for x in t)==r.reward
        for k,x in enumerate(t):
            assert not x['partner_manipulation'] and x['intended_joint_action']==x['executed_joint_action']
            assert k==0 or x['state']==t[k-1]['next_state']
            if action_pair(x['executed_joint_action'])[1-r.seat]=='interact':
                assert context(grid,SimpleNamespace(state=x['state']),1-r.seat)[1]
n=5 if stage=='pilot' else 25
assert seen=={(a,b,i,s) for a in policies for b in ('script','fcp1') for i in [0,1] for s in range(61500,61500+n)}
print('verified',len(seen),'native episodes')
(p/f'manifests/r_{stage}_checks.json').write_text(json.dumps(dict(total=len(seen),per_pair=n*2,initial=start,mask_violations=0),indent=2))
