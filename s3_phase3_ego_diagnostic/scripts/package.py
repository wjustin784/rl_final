from pathlib import Path
import re,zipfile,hashlib,shutil,subprocess,os
P=Path(__file__).resolve().parents[1]
os.chdir(P.parent)
P=Path(P.name)
Q=Path('s3_phase2_existing_partners')
for m in [Q/'manifests/files.sha256',Q/'manifests/local_inputs.sha256',P/'manifests/design.sha256']:
    subprocess.run(['sha256sum','--quiet','--check',m],check=True)
for f in [P/'README.md',P/'PLAN.md',*(P/'reports').glob('*.md')]:
    for url in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        assert url.startswith('https://') or (f.parent/url).exists(),(f,url)
assert len(list((P/'figures').glob('*.png')))==12
assert len(list((P/'reports').glob('*.md')))==7
assert len(list((P/'data/raw/e6').rglob('trace.jsonl.gz')))==480
for f in [*Path('experiments').glob('*.py'),*Path('experiments/s3').glob('*.py'),*Path('experiments/s3/research').glob('*.py'),
          Path('s3_b_reanalysis/scripts/extract.py'),Q/'scripts/extract.py',Q/'scripts/analyze.py',Q/'env.sh',
          Q/'manifests/s3_environment.txt',Q/'manifests/benchmarks-s20.yml',Q/'manifests/r_checkpoint_metadata.csv']:
    to=P/'upstream_source'/f
    to.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(f,to)
hashes=P/'manifests/files.sha256'
files=sorted(f for f in P.rglob('*') if f.is_file() and 'external' not in f.parts and '__pycache__' not in f.parts and f!=hashes)
assert all(f.suffix not in {'.pt','.pkl'} for f in files)
hashes.write_text(''.join(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f}\n' for f in files))
target=P.with_suffix('.zip')
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for f in files+[hashes]:z.write(f)
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for line in hashes.read_text().splitlines():
        digest,file=line.split('  ',1)
        assert hashlib.sha256(z.read(file)).hexdigest()==digest
    print('Verified ZIP',len(z.namelist()),target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
