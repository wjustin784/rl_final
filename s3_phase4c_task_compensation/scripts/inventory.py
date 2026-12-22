import csv
import hashlib
import sys
from pathlib import Path
from common import ROOT, CFG, seeds

folder = ROOT/'manifests'
with (folder/'checkpoint_inventory.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['policy_id']!='script']
for row in rows:
    for name,digest in [('config','config_sha256'),('actor','sha256')]:
        assert hashlib.sha256(Path(row[name]).read_bytes()).hexdigest()==row[digest]

with (ROOT.parent/'s3_phase4b_controlled_capability/manifests/seed_inventory.csv').open() as f:
    prior = {int(r['seed']) for r in csv.DictReader(f)}
with (folder/'seeds.csv').open('w') as f:
    out = csv.writer(f)
    out.writerow(['stage','seed','ego_seat','ego_torch','partner_torch','step_numpy'])
    for stage in CFG['seeds']:
        assert not prior.intersection(seeds(stage))
        prior.update(seeds(stage))
        for seed in seeds(stage):
            for e in range(2):
                out.writerow([stage,seed,e,*[seed*10+e*3+i for i in range(3)]])
print(len(rows),'verified checkpoints',sys.version)
