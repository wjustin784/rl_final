"""Validate source material and pin independent Ego candidates before screening."""
import sys,hashlib,subprocess,json,zlib,os
from pathlib import Path
import pandas as pd,yaml
P=Path(__file__).resolve().parents[1]
os.chdir(P.parent)
Q=Path('s3_phase2_existing_partners')
P=Path(P.name)
M=P/'manifests'
import shutil
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
for f in [Q/'manifests/files.sha256',Q/'manifests/local_inputs.sha256',M/'design.sha256']:
    subprocess.run(['sha256sum','--check','--quiet',f],check=True)
pool=Path('experiments/external/policy_pool')
repo=Path('experiments/external/ZSC-Eval')
commit=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
assert commit=='f940869afc42b688332a385892d8dbb57a190f95'
revision='a39b45a326c6fb9c4aee79550903a7de702c6974'
root='https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/resolve/'+revision+'/'
spec=yaml.safe_load((pool/'random1/hsp/s1/hsp/benchmarks-s20.yml').read_text())
spec.pop("agent_name",None)
old=pd.read_csv(Q/'manifests/partner_inventory.csv',keep_default_na=False).query("source=='R'")
assert len(spec)==20 and old.primary.sum()==19
rows=[]
def record(pid,role,path,cfg,lineage,source,keep,**kw):
    rows.append(dict(policy_id=pid,role=role,actor=str(path),sha256=digest(path),config=str(cfg),config_sha256=digest(cfg),
                     lineage=lineage,source=source,revision=revision,environment_commit=commit,primary=keep,**kw))
for r in old.itertuples():
    if r.policy_id=='script':continue
    f=Path(r.model_file)
    assert digest(f)==r.sha256
    if r.policy_id in spec:
        v=spec[r.policy_id]
        assert f==pool/v['model_path']['actor'] and Path(r.config_file)==pool/v['policy_config_path']
        cfg=r.config_file
    else:
        assert r.policy_id=='fcp1'
        cfg=pool/'random1/policy_config/rnn_policy_config.pkl'
    record(r.policy_id,'E6 candidate' if r.policy_id in spec else 'E6 reference',f,cfg,r.parent_lineage,root+str(f.relative_to(pool)),r.primary)
assert len({r['sha256'] for r in rows if r['primary']})==19
assert old.set_index('policy_id').loc['bias10_mid','sha256']==old.set_index('policy_id').loc['bias10_final','sha256']
rows.append(dict(policy_id='script',role='E6 reference',actor='bot_p0.5',source='experiments/harness.py',sha256=digest('experiments/harness.py'),lineage='script',primary=False))
prior=pd.read_csv('experiments/results/pilot_v1.csv')
for pid,rel,typ in [('sp1','random1/fcp/s1/sp/sp1_final_actor.pt','mlp'),('fcp2','random1/fcp/s2/fcp-S2-s36/2.pt','rnn')]:
    entry=next(a for a in json.loads((M/(Path(rel).parent.name+'.json')).read_text()) if a['path']==rel)
    target=P/'external'/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        subprocess.run(['curl','--max-time','90','--retry','3','-fsSL',root+rel,'-o',target],check=True)
    b=target.read_bytes()
    assert len(b)==entry['size'] and hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==entry['oid']
    d=prior.query('layout=="random1" and pool=="R"')
    d=d[(d.ego_method==pid[:-1])&(d.ego_seed==int(pid[-1]))]
    assert not d.empty and digest(target) not in [r['sha256'] for r in rows]
    record(pid,'reserved Ego',target,pool/f'random1/policy_config/{typ}_policy_config.pkl',pid,root+rel,False,
           git_blob=entry['oid'],prior_R_n=len(d),prior_R_mean=d.reward.mean())
pd.DataFrame(rows).to_csv(M/'checkpoint_inventory.csv',index=False)
seeds=[];exps=[]
def add(path,x,kind,scope='episode'):
    values=sorted(set(int(a) for a in x.dropna()))
    exps.append(dict(file=str(path),source=kind,rows=len(x),seed_count=len(values),unit=scope,sha256=digest(path)))
    seeds.extend(dict(file=str(path),seed=v,scope=scope) for v in values)
for f in sorted(Path('experiments/s3/results').rglob('*.csv')):
    if 'chunks' in f.parts or not f.stat().st_size:continue
    if 'seed' not in f.open().readline().strip().split(','):continue
    v=pd.to_numeric(pd.read_csv(f,usecols=['seed']).seed,errors='coerce')
    if v.notna().any():add(f,v,'S3 archive','derived table (includes human trial IDs or bootstrap seed)' if f.name in ['exposures.csv','comparable_windows.csv','human_vs_r_block_bootstrap.csv','prep_openings.csv','reachable_error_groups.csv'] else 'episode')
for f in sorted(Path('experiments/results').glob('*_v1.csv')):
    ids='layout ego_method ego_seed pool partner_id ego_pos'.split()
    keys=pd.read_csv(f,usecols=ids,dtype=str)[ids].drop_duplicates()
    add(f,keys.apply(lambda x:zlib.crc32('|'.join(x).encode())%(2**31),axis=1),'project pilot','job RNG per experiments/run.py')
for name in ['R','J','H']:
    path=Q/f'data/raw/{name}_sources.csv'
    x=pd.read_csv(path)
    add(path,x.seed,'Phase 2 '+name,{'H':'unlogged','R':'episode','J':'root, 64 keys'}[name])
    if name=='R':
        assert len(x)==2000 and x.episode_id.nunique()==2000 and len(set(x.initial))==1
        assert x.steps.eq(400).all() and all(Path(t).is_file() for t in x.origin.unique())
        for stage in ['r_pilot','r_expansion']:
            meta=json.loads((Q/'data/raw'/stage/'provenance.json').read_text())['identity']
            for key,h in meta['artifacts'].items():assert digest(pool/key.split('policy_pool/')[-1])==h
for f in sorted((Q/'reports').glob('*.md'))+list((Q/'scripts').glob('*.py'))+[Path('s3_b_reanalysis/results/b_matched_wait_reassessment.csv'),Path('s3_b_reanalysis/scripts/extract.py'),repo/'zsceval/envs/overcooked/Overcooked_Env.py',Path('experiments/s3/research/run.py'),Path('experiments/s3/evaluate.py'),Path('experiments/pools.py')]:
    assert f.read_text().strip()
    exps.append(dict(file=str(f),source='audit',sha256=digest(f)))
for s,name in [(21645,'Phase 2 bootstrap'),(37201,'E6 bootstrap'),(37202,'E7 bootstrap reserved'),(37203,'E8 reserved')]:
    seeds.append(dict(file=name,seed=s,scope='statistical'))
prior_seeds=set(a['seed'] for a in seeds)
e7=yaml.safe_load((P/'configs/e7_ego_evaluation.yaml').read_text())
for k in ['smoke_seeds','evaluation_seeds']:
    a,b=e7[k]
    assert not set(range(a,b+1))&prior_seeds
    seeds.extend(dict(file=k,seed=t,scope='reserved only') for t in range(a,b+1))
pd.DataFrame(seeds).to_csv(M/'seed_inventory.csv',index=False)
pd.DataFrame(exps).to_csv(M/'experiment_inventory.csv',index=False)
print('verified',len(rows),'entries,',len(prior_seeds),'distinct archived or statistical seeds')
# Keep an isolated copy of only the archived R traces and extracted R inputs.
backup=P/'data/raw/e6'
original=Q/'data/raw'
for f in [Path(v) for v in sorted(pd.read_csv(original/'R_sources.csv').origin.unique())]+list(original.glob('R_*.csv')):
    to=backup/f
    to.parent.mkdir(exist_ok=True,parents=True)
    if not to.exists():shutil.copy2(f,to)
    assert digest(to)==digest(f)
