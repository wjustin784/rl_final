"""Validate links, counts and source pointers. Make a portable archive without dependencies or models."""
import hashlib,json,re,zipfile
from pathlib import Path
import pandas as pd
p=Path('s3_phase2_existing_partners')
m=p/'manifests'
r=p/'results'
d=p/'data/raw'
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def write_checks(path,files):
    path.write_text(''.join(f'{digest(f)}  {f}\n' for f in sorted(files)))
assert len(list((p/'reports').glob('*.md')))==9 and len(list((p/'figures').glob('*.png')))==7
for f in [p/'README.md',*(p/'reports').glob('*.md')]:
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        assert link.startswith('https://') or (f.parent/link).exists(),link
checks=json.loads((m/'export_checks.json').read_text())
for s,n in zip('HRJ',[43142,1600000,1843200]):
    assert checks[s]['rows']==n and checks[s]['sha256']==digest(p/'data/common_trajectories'/(s+'.jsonl.gz'))
assert checks['J']['matched_resets'] and checks['J']['J01_equals_J02']
up=json.loads((m/'upstream_checks.json').read_text())
assert len(up)==36 and all(v['episodes']==64 and v['base_equal'] and v['max_total_error']==0 for v in up)
units=pd.read_csv(r/'partner_metrics.csv')
assert units.groupby('source').primary.sum().to_dict()=={'H':36,'J':17,'R':19}
assert len(pd.read_csv(r/'subtask_metrics.csv'))==len(units)*3
assert len(pd.read_csv(r/'invalid_interaction_events.csv'))==units.invalid.sum()==99379
assert pd.read_csv(r/'checkpoint_comparisons.csv').lineage.nunique()==10
assert len(pd.read_csv(m/'partner_inventory.csv'))==76
inputs={Path('experiments/external/human_data/2019_hh_trials_all.pickle'),Path('experiments/harness.py'),
        Path('s3_b_reanalysis/scripts/extract.py'),Path('s3_b_reanalysis/results/r_checkpoint_metadata.csv'),
        Path('s3_b_reanalysis/results/b_matched_wait_reassessment.csv')}
inputs.update(Path('experiments/s3').rglob('*.py'))
inputs.update(Path(f) for f in pd.read_csv(d/'R_sources.csv').origin.unique() if not f.startswith(str(p)))
assert len([f for f in inputs if f.name.endswith('.gz')])>0
write_checks(m/'local_inputs.sha256',inputs)
out=m/'files.sha256'
files=[f for f in p.rglob('*') if 'external' not in f.parts and '__pycache__' not in f.parts and f.is_file() and f!=out]
write_checks(out,files)
dest=p.with_suffix('.zip')
with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in sorted(files+[out]):z.write(f)
with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)+1
    print(len(files)+1,'files verified',dest,dest.stat().st_size,digest(dest))
