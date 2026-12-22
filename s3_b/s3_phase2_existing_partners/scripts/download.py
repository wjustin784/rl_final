from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,json,hashlib,yaml,csv
p=Path('s3_phase2_existing_partners')
repo=p/'external/jax-aht'
assert subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()=='87a9e44b9b4c24167905b462f7bf0e3fc554346b'
config=yaml.safe_load((repo/'evaluation/configs/global_heldout_settings.yaml').read_text())['heldout_set']['overcooked-v1/coord_ring']
assert {n:len(v.get('idx_list',[0])) for n,v in config.items()}=={'ippo_mlp':3,'brdiv-conf1':2,'brdiv-conf2':1,'lbrdiv-conf':3,'comedi':5,'independent_agent_0':1,'onion_agent_0':1,'plate_agent_0':1,'human_proxy':1}
roots=[v['path'].split('/',1)[1].rstrip('/') for v in config.values() if 'path' in v]
rev=json.loads((p/'manifests/hf_dataset.json').read_text())['sha']
tree=json.loads((p/'manifests/hf_tree.json').read_text())
def fetch(x):
    name=x['path']
    assert '..' not in name and name.startswith('overcooked-v1/coord_ring/')
    path=p/'external/eval_teammates'/name
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        tmp=path.with_suffix(path.suffix+'.partial')
        subprocess.run(['curl','--retry','4','--retry-all-errors','--max-time','240','-fsSL','-o',tmp,'https://huggingface.co/datasets/jaxaht/eval-teammates/resolve/'+rev+'/'+name],check=True)
        tmp.rename(path)
    b=path.read_bytes()
    sha=hashlib.sha256(b).hexdigest()
    assert len(b)==x['size']
    if 'lfs' in x: assert x['lfs']['oid']==sha
    else: assert hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()==x['oid']
    return [name,len(b),sha]
files=[x for x in tree if x['type']=='file' and any(x['path'].startswith(r+'/') or x['path']==str(Path(r).parent/'.hydra/config.yaml') for r in roots)]
assert all(any(x['path'].startswith(r+'/') for x in files) for r in roots)
with ThreadPoolExecutor(6) as ex:
    rows=list(ex.map(fetch,files))
with open(p/'manifests/jax_files.csv','w') as f:
    csv.writer(f).writerows([['path','bytes','sha256']]+rows)
print('verified files',len(rows))
