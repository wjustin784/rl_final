from pathlib import Path
from experiments import harness
import pandas as pd
dest=Path('s3_phase3_ego_diagnostic/manifests')
items=pd.read_csv(dest/'checkpoint_inventory.csv')
for v in items[items.role=='reserved Ego'].itertuples():
    net=harness.load_policy(str(Path(v.config).resolve()),str(Path(v.actor).resolve()))
    print(v.policy_id,type(net),v.sha256)
