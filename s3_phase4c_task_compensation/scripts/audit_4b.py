"""First suppressed attempt per uninterrupted carry in old validation."""
from pathlib import Path
import csv, gzip, json

ROOT = Path(__file__).resolve().parents[1]
rows = []
for file in sorted((ROOT.parent/'s3_phase4b_controlled_capability/data/validation').glob('*.gz')):
    with gzip.open(file) as f:
        (_, agent, k, pr, seed, e), seq, _ = json.load(f)
    if k not in ('P1', 'P2'):
        continue
    p = 1-e
    seen = False
    for t,(s,m,q,x,a,u,v,w) in enumerate(seq):
        if not seen and q != x[p]:
            seen = True
            assert a == ('A' if k=='P1' else 'B')
            retry = False
            status = 'censored'
            for j in range(t+1,len(seq)):
                retry |= seq[j][4]==a
                ev = seq[j][6][p]
                if ev:
                    assert ev in (a,'put')
                    status = ev
                    break
            rows.append(dict(agent=agent, seed=seed, seat=e, task=a, step=t, retry=int(retry),
                             end=status, within5=int(status==a and j-t<5), lag=j-t))
        if v[p]:
            seen = False
with open(ROOT/'results/phase4b_audit.csv','w') as f:
    out = csv.DictWriter(f,fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
for a in 'AB':
    g = [r for r in rows if r['task']==a]
    print(a,len(g),{m:sum(r[m] for r in g) for m in ('retry','within5')},
          {m:sum(r['end']==m for r in g) for m in (a,'put','censored')})
