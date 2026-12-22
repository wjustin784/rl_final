import json
import os
from concurrent.futures import ProcessPoolExecutor
from common import ROOT, OUT, CFG, seeds, read
from mechanics import opportunity, face, levels, POTS
from run import episode, environment
from scenarios import eligible, certify


def source(job):
    episode(job)
    stage,seed,agent,e,*_ = job
    path = ROOT/'data/source'/f'{seed}_{agent}_{e}_C0.gz'
    meta,rows,_ = read(path)
    assert tuple(meta)==job
    env = environment()
    env.reset()
    selected = set()
    batch = dict.fromkeys(POTS,0)
    cases = []
    for t,(s,m,q,x,v,w) in enumerate(rows):
        task = opportunity(s,1-e)
        if task:
            pos = face(s['players'][1-e])
            key = (pos,batch[pos],levels(s)[POTS.index(pos)])
            if key not in selected:
                case = eligible(s,e)
                if case:
                    certify(env,s,e,task,pos,case['route'])
                    certify(env,s,e,case['alt'],case['dest'],case['alternative'])
                    selected.add(key)
                    cases.append(case|dict(source=path.name,seed=seed,seat=e,step=t,
                                           batch=batch[pos],id=f'{seed}_{e}_{t}'))
        for i,ev in enumerate(v):
            if ev=='B':
                batch[face(s['players'][i])] += 1
    return cases


if __name__=='__main__':
    gate = json.loads((OUT/'gate1.json').read_text())
    assert any(g['passed'] for g in gate.values())
    jobs = [('source',s,'fcp1',e,'C0','',0,0) for s in seeds('pilot') for e in range(2)]
    with ProcessPoolExecutor(int(os.getenv('WORKERS',6))) as pool:
        cases = [c for part in pool.map(source,jobs) for c in part]
    assert len(set(c['id'] for c in cases))==len(cases)
    (ROOT/'manifests/scenarios.json').write_text(json.dumps(cases,sort_keys=True)+'\n')
    for a in 'AB':
        print(a,sum(c['task']==a for c in cases))
