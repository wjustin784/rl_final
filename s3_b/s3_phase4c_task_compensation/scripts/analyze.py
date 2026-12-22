import json
import sys
import numpy as np
import pandas as pd
from common import CFG, OUT, ROOT, H, conditions, read, seeds
from metrics import count, instances, outcome, acquisitions


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,default=lambda x:x.item())+'\n')


def extract(stage):
    eps, ops = [], []
    expected = {(s,r,e,c,a,d,b) for s in seeds(stage) for r in CFG['references']
                for e in range(2) for c,a,d,b in conditions(stage)}
    for file in sorted((ROOT/'data'/stage).glob('*.gz')):
        (st,s,r,e,c,a,d,b), rows, end = read(file)
        assert st==stage and len(rows)==CFG['length']
        expected.remove((s,r,e,c,a,d,b))
        key = dict(seed=s,agent=r,seat=e,condition=c)
        eps.append(key|count(rows,e)|acquisitions(rows,end,1-e))
        for t,task,pos,batch,slot in instances(rows,1-e):
            if t+H<=len(rows):
                ops.append(key|dict(step=t,task=task,pot=str(pos),batch=batch,level=slot)|
                           outcome(rows[t:t+H],e,task,pos))
    assert not expected
    ep, op = pd.DataFrame(eps),pd.DataFrame(ops)
    folder = OUT/stage
    folder.mkdir(exist_ok=True)
    ep.to_csv(folder/'episodes.csv',index=False)
    op.to_csv(folder/'opportunities.csv',index=False)
    return ep,op


def weights(stage):
    n = len(seeds(stage))
    return np.random.default_rng(CFG['bootstrap_seed']).multinomial(n,[1/n]*n,CFG['bootstrap'])


def interval(draw):
    return np.nanpercentile(draw,[2.5,97.5])


def analyze(stage):
    ep,op = extract(stage)
    w = weights(stage)
    results = []
    for task,other in [('A','B'),('B','A')]:
        for group,frame in [('all',ep)]+list(ep.groupby('agent'))+list(ep.groupby('seat')):
            controls = frame[frame.condition=='C0']
            for c,f in frame.groupby('condition'):
                if c!='C0' and c[0]!=task:
                    continue
                subset = op[(op.task==task)&(op.condition==c)]
                if group in CFG['references']:
                    subset = subset[subset.agent==group]
                if group in (0,1):
                    subset = subset[subset.seat==group]
                target = 'P'+task
                x = controls.groupby('seed')[target].sum().to_numpy()
                y = f.groupby('seed')[target].sum().to_numpy()
                with np.errstate(divide='ignore',invalid='ignore'):
                    lo,hi = interval(1-(w@y)/(w@x))
                row = dict(task=task,group=group,condition=c,n=len(f),
                           target=f[target].mean(),other=f['P'+other].mean(),
                           loss=1-y.sum()/x.sum(),low=lo,high=hi,
                           retain=f['P'+other].sum()/controls['P'+other].sum(),
                           reward=f.reward.mean(),blocked=f.blocked.mean(),moves=f.moves.mean(),
                           direct=f[task+'direct'].sum()/f[task+'takes'].sum(),windows=len(subset),
                           successes=subset.partner.sum(),
                           success_time=subset[subset.partner==1].partner_time.mean())
                results.append(row|subset.loc[:,'partner':'retries'].mean().to_dict())
    table = pd.DataFrame(results)
    table.to_csv(OUT/stage/'summary.csv',index=False)
    pooled = table[table.group=='all']
    print(pooled.round(3).to_string(index=False))
    if stage=='development':
        frozen = {}
        for a in 'AB':
            valid = pooled[(pooled.task==a)&(pooled.retain>=CFG['min_retention'])]
            eligible = [(float(valid[valid.condition==a+str(d)].loss.iloc[0]),-d) for d in CFG['durations']
                        if a+str(d) in set(valid.condition)]
            if eligible:
                frozen[a] = -max(eligible)[1]
        dump(OUT/'selection.json',frozen)
    else:
        gate = {}
        for a,d in json.loads((OUT/'selection.json').read_text()).items():
            cond = a+str(d)
            byref = table[(table.condition==cond)&table.group.isin(CFG['references'])]
            base = pooled[(pooled.task==a)&(pooled.condition=='C0')].iloc[0]
            r = pooled[pooled.condition==cond].iloc[0]
            tests = dict(meaningful=r.loss>=CFG['min_loss'],uncertainty=r.low>0,
                         references=(byref.loss>0).all(),deadline=base.by_deadline-r.by_deadline>=CFG['min_delay'],
                         retained=r.retain>=CFG['min_retention'],active=((byref.moves>0)&(byref.reward>0)).all())
            gate[a] = dict(duration=d,tests=tests,passed=all(tests.values()))
        print(gate)
        dump(OUT/'gate1.json',gate)


if __name__=='__main__':
    analyze(sys.argv[1])
