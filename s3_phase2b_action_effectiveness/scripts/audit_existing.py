from shared import *
import subprocess
for p in [Q,T]:subprocess.run(['sha256sum','-c','--quiet',p/'manifests/files.sha256'],check=True)
files=[*Q.glob('reports/*.md'),*T.glob('reports/*.md'),*Q.glob('scripts/*.py'),*T.glob('scripts/*.py'),*Q.glob('data/common_trajectories/*.gz'),*Q.glob('data/raw/*csv'),*Q.glob('results/*.csv'),Q/'manifests/partner_inventory.csv',*T.glob('manifests/*inventory.csv'),T/'results/e8/feature_definitions.json',T/'manifests/output_checks.json']
save(M/'inputs.csv',[dict(path=f,bytes=f.stat().st_size,sha256=digest(f)) for f in sorted(files)])
p=read('partner_metrics')
h=p[p.source=='H']
e=read('invalid_interaction_events')
x=e[e.source=='H']
actual=[len(h),h.lineage.nunique(),len(x),h.interactions.sum(),(~x.zsc_allowed).sum(),sum(p.source=='R'),sum(p.primary&(p.source=='R')),sum(p.source=='J'),sum(p.primary&(p.source=='J'))]
expected=[36,18,207,2477,192,20,19,18,17]
frame=pd.DataFrame(dict(item='players dyads H_V H_I blocked_H_V R_all R_primary J_all J_primary'.split(),expected=expected,actual=actual))
frame['consistent']=frame.actual==frame.expected
save(M/'sanity.csv',frame)
print(frame.to_string(index=False))
assert frame.consistent.all()
assert e.groupby('policy_id').size().sum()==read('invalid_runs').length.sum()==read('invalid_types').iloc[:,1:].sum().sum()
assert json.loads((T/'manifests/output_checks.json').read_text())['heldout_seeds']==25
