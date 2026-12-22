"""Run the verified native runner only after a confirmed pass; check smoke before evaluation."""
from gate import verify,P
import sys,subprocess,json,yaml,hashlib
from pathlib import Path
from itertools import product
from types import SimpleNamespace
import pandas as pd
from experiments.s3.research.effects import traces
from experiments.s3.human import action_pair
from s3_b_reanalysis.scripts.extract import context
from s3_phase2_existing_partners.scripts.extract import GRID,A,mask
design=yaml.safe_load((P/'configs/e7_ego_evaluation.yaml').read_text())
ck=pd.read_csv(P/'manifests/checkpoint_inventory.csv').set_index('policy_id')
def model(pid):
    v=ck.loc[pid]
    assert hashlib.sha256(Path(v.actor).read_bytes()).hexdigest()==v.sha256
    assert hashlib.sha256(Path(v.config).read_bytes()).hexdigest()==v.config_sha256
    return dict(actor=str(Path(v.actor).resolve()),config=str(Path(v.config).resolve()))
chosen=verify()
egos={k:model(k) for k in design['egos']}
assert all(ck.loc[k,'role']=='reserved Ego' for k in egos)
partners={k:model(k)|dict(group='R',family=ck.loc[k,'lineage']) for pair in chosen for k in [pair['lower_B'],pair['higher_B']]}
prior=pd.read_csv(P/'manifests/seed_inventory.csv')
used=set(prior[prior.scope!='reserved only'].seed)
expected_start=json.loads(Path('s3_phase2_existing_partners/manifests/r_expansion_checks.json').read_text())['initial']
for stage in ['smoke','evaluation']:
    start,end=design[stage+'_seeds']
    seeds=range(start,end+1)
    assert not set(seeds)&used
    used.update(seeds)
    cfg=dict(layout=design['layout'],seed_start=start,seed_count=len(seeds),chunk_seeds=5,seats=design['seats'],egos=egos,partners=partners)
    file=P/f'manifests/native_{stage}.json'
    file.write_text(json.dumps(cfg,indent=2))
    dest=P/'data/raw'/stage
    if not (dest/'episodes.csv').exists():
        cmd=[sys.executable,'-m','experiments.s3.research.run','--config',str(file),'--out',str(dest),'--workers',str(design['workers'])]
        if (dest/'provenance.json').exists():cmd.append('--resume')
        subprocess.run(cmd,check=True)
    df=pd.read_csv(dest/'episodes.csv')
    assert (df.ego_steps==400).all() and not df[['safe_fallbacks','actions_changed','introduced_errors']].any().any()
    seen=set()
    for r,seq in traces(dest,df):
        k=r.ego,r.partner,r.seat,r.seed
        assert k not in seen and seq[0]['state']==expected_start and len(seq)==400
        seen.add(k)
        assert sum(v['sparse_reward'] for v in seq)==r.reward
        for j,v in enumerate(seq):
            assert v['intended_joint_action']==v['executed_joint_action'] and not v['partner_manipulation']
            assert not j or seq[j-1]['next_state']==v['state']
            for i,a in enumerate(action_pair(v['executed_joint_action'])):
                ok=context(GRID,SimpleNamespace(state=v['state']),i)[1]
                assert mask(v['state']['players'][i],ok)[A.index(a)]
    assert seen==set(product(egos,partners,design['seats'],seeds))
    out=dict(verified=len(seen),seeds=list(seeds),stage=stage,initial_match=True,native_mask_violations=0,action_changes=0,
             invalid_transitions=0,steps=400*len(seen),episodes_sha256=hashlib.sha256((dest/'episodes.csv').read_bytes()).hexdigest())
    (P/f'manifests/{stage}_checks.json').write_text(json.dumps(out,indent=2))
    print(out,flush=True)
