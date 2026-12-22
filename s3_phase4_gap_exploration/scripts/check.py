from pathlib import Path
import pandas as pd, numpy as np,hashlib,sys,gzip
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for s,name in [('E6','attempts'),('E7','formal_attempts')]:
    f=Path('data/'+s+'.csv.gz')
    v=gzip.open(f).read()
    print(s,len(v),hashlib.sha256(v).hexdigest())
    if '--upstream' in sys.argv:
        assert v==Path('../s3_phase3_ego_diagnostic/data/processed/'+name+'.csv').read_bytes()
    x=pd.read_csv(f)
    assert not x.duplicated(['episode_id','start']).any()
    assert x.seed.nunique()==25 and set(x.player_index)=={0,1}
if '--upstream' in sys.argv:
    for r in pd.read_csv('manifests/checkpoint_inventory.csv').itertuples():
        for file,h in [(r.source if r.policy_id=='script' else r.actor,r.sha256),(r.config,r.config_sha256)]:
            if pd.isna(file):continue
            f=Path('..')/file
            print(r.policy_id,file,'OK' if f.exists() and sha(f)==h else 'check')
p=pd.read_csv('results/pairs.csv')
o=pd.read_csv('results/profiles.csv')
assert len(p)==171*(6+4)+6 and len(o)==324
assert not (o.support&o.balance&o.crossover).any()
f=p.query('split=="all" and task=="onion" and ref in ["fcp1","script"] and pass_n').pivot(index=['A','B'],columns='ref',values=['C','U']).dropna()
assert len(f)==72 and ((f.C.fcp1*f.C.script)>0).sum()==71 and ((f.U.fcp1*f.U.script)>0).sum()==70
for r in pd.read_csv('results/detail.csv').query('event=="fast"').itertuples():
    q=p[(p.A==r.A)&(p.B==r.B)&(p.ref==r.ref)&(p.task==r.task)&(p.split=='all')].iloc[0]
    assert np.isclose(r.pp,100*q.C) and r.matched==q.matched
assert pd.read_csv('results/literature_evidence_matrix.csv').shape==(21,13)
print('checks passed')
ep=pd.read_csv('manifests/episodes.csv')
assert len(ep)==ep.episode_id.nunique()==2100 and (ep.steps==400).all()
assert (ep.groupby(['policy_id','partner_id','player_index']).seed.nunique()==25).all()
for stage in ['E6','E7']:
    d=pd.read_csv('data/'+stage+'.csv.gz')
    assert len(d.merge(ep,on=['episode_id','policy_id','partner_id','seed','player_index']))==len(d)
print(ep[ep.stage=='E7'].groupby(['policy_id','partner_id']).team_sparse.mean())
