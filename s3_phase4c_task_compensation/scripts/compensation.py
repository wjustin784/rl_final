"""Paired, scenario-weighted contrasts. Preserve all dependence within seed."""
import json
import numpy as np
import pandas as pd
from common import CFG, OUT, ROOT, H, read, seeds
from analyze import weights, interval, dump
from metrics import count, outcome
from mechanics import face, held, opportunity

DEST = OUT/'pilot'


def alternative(rows,e,alt,dest):
    # First completion at the other pot, or first transfer of the initial soup.
    for s,m,q,x,v,w in rows:
        if alt=='D' and v[e]:
            return int(v[e]=='D')
        for i,ev in enumerate(v):
            if ev==alt and face(s['players'][i])==dest:
                return int(i==e)
    return 0


def extract():
    gate = json.loads((OUT/'gate1.json').read_text())
    cases = json.loads((ROOT/'manifests/scenarios.json').read_text())
    out = []
    for c in cases:
        task = c['task']
        rule = gate.get(task)
        if not rule or not rule['passed']:
            continue
        e = c['seat']
        p = 1-e
        pos = tuple(c['pot'])
        start = None
        for agent in CFG['egos']:
            for cond in ('C0','C1' if task=='A' else 'C2'):
                file = ROOT/'data/pilot'/f"{c['id']}_{agent}_{cond}.gz"
                meta,rows,end = read(file)
                d = rule['duration'] if cond!='C0' else 0
                assert meta==c|dict(agent=agent,condition=cond,duration=d)
                if start is None:
                    start = rows[0][:3]
                assert start==rows[0][:3]
                if cond=='C0':
                    baseline = rows
                else:
                    for row,control in zip(rows,baseline):
                        assert row[:3]==control[:3] and row[3][e]==control[3][e]
                        if row[3][p]!=row[2]:
                            break
                        assert row==control
                stats = count(rows,e)|outcome(rows,e,task,pos)
                stats['other'] = sum(stats['T'+k] for k in 'ABD')-stats['team']
                stats['alt_done'] = alternative(rows,e,c['alt'],tuple(c['dest']))
                stats['exposed'] = int(stats['blocked']>0)
                stats['initial_block'] = int(rows[0][2]!=rows[0][3][p])
                stats['initial_item'] = held(start[0]['players'][e]) or 'empty'
                stats['access_held'] = int(all(tuple(r[0]['players'][p]['position'])==(3,1)
                                               for r in rows[:rule['duration']+1]))
                stats['focal_block'] = int(any(r[2]!=r[3][p] and face(r[0]['players'][p])==pos
                                               for r in rows[:stats['team_time']]))
                key = {k:v for k,v in meta.items() if k not in ('route','alternative')}
                out.append(key|stats|dict(eta=len(c['route'][0]),alt_eta=len(c['alternative'][0])))
    assert len(out)==len(list((ROOT/'data/pilot').glob('*.gz')))
    df = pd.DataFrame(out)
    df.to_csv(DEST/'scenarios.csv',index=False)
    df.groupby(['task','agent','condition','seat']).mean(numeric_only=True).to_csv(DEST/'by_seat.csv')
    df.groupby(['task','agent','condition','seed','seat']).mean(numeric_only=True).to_csv(DEST/'by_source.csv')
    return df


def contrasts(df):
    contrasts = []
    gates = {}
    w = weights('pilot')
    keys = ['seed','id']
    metrics = ('partner ego team unresolved partner_time ego_time team_time by_deadline '
               'drop transfer handoff switch attempts retries alt_done other reward blocked '
               'exposed focal_block initial_block access_held PA PB PD EA EB ED TA TB TD').split()
    for task,sub in df.groupby('task'):
        for subset,frame in [('all',sub),('different',sub[sub.alt!=task])]:
            if frame.empty:
                continue
            delta = {}
            for agent,group in frame.groupby('agent'):
                c0 = group[group.condition=='C0'].set_index(keys)[metrics].sort_index()
                c1 = group[group.condition!='C0'].set_index(keys)[metrics].sort_index()
                assert c0.index.equals(c1.index) and c0.index.is_unique
                delta[agent] = c1-c0
                n = c0.groupby(level=0).size().reindex(seeds('pilot'),fill_value=0)
                den = w@n.values
                def total(data):
                    return w@data.groupby(level=0).sum().reindex(seeds('pilot'),fill_value=0).values
                def record(name,metric,base,value,estimate,draw):
                    low,high = interval(draw)
                    row = dict(task=task,subset=subset,agent=name,metric=metric,n=len(c0),
                               clusters=int((n>0).sum()),baseline=base,treated=value,
                               change=estimate,low=low,high=high)
                    contrasts.append(row)
                    return row
                changes = {}
                draws = total(delta[agent])/den[:,None]
                for i,m in enumerate(metrics):
                    changes[m] = record(agent,m,c0[m].mean(),c1[m].mean(),delta[agent][m].mean(),draws[:,i])
                rel = record(agent,'other_relative',c0.other.mean(),c1.other.mean(),
                             c1.other.sum()/c0.other.sum()-1,total(c1.other)/total(c0.other)-1)
                if subset=='all':
                    deficit,offset,team = (changes[k] for k in ('partner','ego','team'))
                    tests = dict(deficit=deficit['change']<=-CFG['takeover'] and deficit['high']<0,
                                 takeover=offset['change']>=CFG['takeover'] and offset['low']>0,
                                 team=team['low']>=-CFG['team_margin'],other=rel['low']>=-CFG['other_margin'])
                    gates[task+'_'+agent] = dict(tests=tests,passed=all(tests.values()))
            assert delta['sp1'].index.equals(delta['fcp2'].index)
            for m in ['ego','team','reward','other']:
                diff = delta['sp1'][m]-delta['fcp2'][m]
                record('sp1-fcp2',m,delta['fcp2'][m].mean(),delta['sp1'][m].mean(),diff.mean(),total(diff)/den)
    pd.DataFrame(contrasts).to_csv(DEST/'contrasts.csv',index=False)
    dump(OUT/'gate2.json',gates)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    contrasts(extract())
