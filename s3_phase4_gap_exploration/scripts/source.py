"""Optional rebuild from the sibling archives."""
import pandas as pd,gzip
from pathlib import Path
e=pd.read_csv('../s3_phase2_existing_partners/results/episode_metrics.csv')
e=e[(e.source=='R')&(e.primary==True)].copy()
f=pd.read_csv('../s3_phase3_ego_diagnostic/data/processed/R_episodes.csv')
f=f[f.policy_id.str.startswith('bias')].copy()
assert len(e)==1900 and len(f)==200
cols='episode_id seed policy_id partner_id player_index steps team_sparse'.split()
for label,d,name in [('E6',e,'attempts'),('E7',f,'formal_attempts')]:
    Path('data/'+label+'.csv.gz').write_bytes(gzip.compress(Path('../s3_phase3_ego_diagnostic/data/processed/'+name+'.csv').read_bytes(),mtime=0))
pd.concat([e[cols].assign(stage='E6'),f[cols].assign(stage='E7')]).astype({'seed':int}).to_csv('manifests/episodes.csv',index=False)
