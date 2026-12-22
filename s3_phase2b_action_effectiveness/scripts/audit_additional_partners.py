from shared import *
import subprocess,torch
assert json.loads((M/'gate1.json').read_text())['pass']
cfg=config(3);sp={};rows=[]
root=P/'external';root.mkdir(exist_ok=True)
old=pd.read_csv(Q/'manifests/partner_inventory.csv')
bc=json.loads((M/'bc.json').read_text())
assert bc['human_proxy']==metadata().loc['J17','weight']
files=pd.read_csv(Q/'manifests/jax_files.csv')
def entry(pid,src,method,family,role,path,sha,param,repo,ver,mask,obs):
    rows.append(dict(policy_id=pid,source=src,method=method,lineage=family,role=role,path=path,sha256=sha,params_sha256=param,repository=repo,environment=ver,mask=mask,observation=obs,actions='N S E W STAY INTERACT',constraints='none',actual_training_step='Unknown',availability='Available',verification='verified',in_R_J=False))
for i in cfg['bc_runs']:
    pref=f'overcooked-v1/coord_ring/human_proxy/models/{i}/'
    chunk=files[files.path.str.startswith(pref)].sort_values('path')
    assert len(chunk) and all(digest(Q/'external/eval_teammates'/r.path)==r.sha256 for r in chunk.itertuples())
    save(M/f'BC{i}_files.csv',chunk)
    assert bc[f'bc{i}'] not in set(metadata().weight)
    entry(f'BC{i}','BC','BC run','human_proxy','extra proxy run',pref,digest(M/f'BC{i}_files.csv'),bc[f'bc{i}'],'https://huggingface.co/datasets/jaxaht/eval-teammates/tree/b7e2517bb7201ac948f27febbf25c7f1c07f401a','JaxAHT-v1 87a9e44b9b4c24167905b462f7bf0e3fc554346b','all',650)
def params(f):
    a=torch.load(f,map_location='cpu',weights_only=False)
    return hashlib.sha256(b''.join(k.encode()+v.numpy().tobytes() for k,v in sorted(a.items()))).hexdigest()
prior={params(f) for f in old.query("source=='R'").model_file.dropna()}
for obj in json.loads((T/'manifests/sp.json').read_text()):
    name=Path(obj['path']).name
    if name not in [f'sp{i}_{stage}_actor.pt' for i in cfg['sp_families'] for stage in cfg['stages']]:continue
    f=root/name;pid=name.split('_actor')[0];family=pid.split('_')[0]
    url='https://huggingface.co/Leoxxxxh/ZSC-Eval-policy_pool/resolve/a39b45a326c6fb9c4aee79550903a7de702c6974/'+obj['path']
    if not f.exists():subprocess.run(['curl','-fsSL','--retry','3',url,'-o',f],check=True)
    assert hashlib.sha1(f'blob {obj["size"]}\0'.encode()+f.read_bytes()).hexdigest()==obj['oid']
    assert params(f) not in prior
    entry(pid,'SP','self play',family,'ZSC FCP S1 training',f,digest(f),params(f),url,'ZSC-old f940869afc42b688332a385892d8dbb57a190f95','native','5x5x20')
    sp[pid]=dict(actor=str(f.resolve()),config='random1/policy_config/mlp_policy_config.pkl',group='R',family=family)
assert len(sp)==6 and len({r['params_sha256'] for r in rows})==10
save(M/'duplicate_checkpoint_audit.csv',rows)
for src,note,reason in [('FCP','Unverified','Original held-out weights not verified'),('PASD','Unavailable','anonymous repository HTTP 410'),('UPD','Unverified','no confirmed unique weights or rules'),('ROTATE','Overlap','9 config entries already in J')]:
    rows.append(dict(source=src,availability=note,verification=reason,role='evaluation'))
save(M/'additional_partner_inventory.csv',rows)
save(M/'partner_selection_rationale.csv',[dict(source=r['source'],policy_id=r.get('policy_id'),reason={'BC':'unmasked timing and retries, same J environment','SP':'alternative lineage within masked environment'}.get(r['source'],r['verification'])) for r in rows])
for stage,n in [('pilot',5),('formal',25)]:
    c=json.loads((Q/'manifests/r_pilot.json').read_text())
    c.update(official_reference=False,partners=sp,seed_start=cfg['sp_'+stage],seed_count=n)
    (M/f'sp_{stage}.json').write_text(json.dumps(c,indent=2))
