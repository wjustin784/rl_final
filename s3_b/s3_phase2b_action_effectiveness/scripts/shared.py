from pathlib import Path
import pandas as pd,numpy as np,json,hashlib,yaml
P=Path('s3_phase2b_action_effectiveness')
Q=Path('s3_phase2_existing_partners')
T=Path('s3_phase3_ego_diagnostic')
M=P/'manifests'
D=P/'data/processed'
O=P/'results'
B1,B2,B3,B4=[O/f'b{i}' for i in range(1,5)]
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,rows):pd.DataFrame(rows).to_csv(f,index=False)
def config(n):return yaml.safe_load(next((P/'configs').glob(f'b{n}_*.yaml')).read_text())
def read(n):return pd.read_csv(Q/'results'/(n+'.csv'))
def metadata():
    x=read('partner_metrics')
    return x[x.primary].set_index('policy_id')
def ratio(n,d):return n/d if d else np.nan
def ci(x):
    return np.nanquantile(x,[.025,.975]) if np.isfinite(x).sum()>=2400 else [np.nan]*2
def draws(n):return np.random.default_rng(21645).integers(n,size=(3000,n))
