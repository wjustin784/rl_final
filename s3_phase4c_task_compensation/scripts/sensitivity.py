"""Secondary paired checks for clock occupancy and conditional completion rates."""
import pandas as pd
from analyze import interval, weights
from common import OUT, ROOT, read, seeds
from mechanics import face


def occupancy():
    records = []
    for path in sorted((ROOT/'data/pilot').glob('*.gz')):
        meta,rows,_ = read(path)
        if meta['condition']=='C0':
            continue
        p = 1-meta['seat']
        for t,(s,m,q,x,v,w) in enumerate(rows):
            at_pot = face(s['players'][p])==tuple(meta['pot'])
            if at_pot and q!=x[p]:
                stop = t+meta['duration']
                if stop<len(rows):
                    records.append(dict(task=meta['task'],agent=meta['agent'],id=meta['id'],start=t,
                                        held=all(r[0]['players'][p]['position']==[3,1]
                                                 for r in rows[t:stop+1])))
                break
            if any(ev==meta['task'] and face(s['players'][i])==tuple(meta['pot']) for i,ev in enumerate(v)):
                break
    pd.DataFrame(records).groupby(['task','agent']).held.agg(['size','sum','mean']).to_csv(OUT/'pilot/occupancy.csv')


def windows():
    folder = OUT/'validation'
    df = pd.read_csv(folder/'opportunities.csv')
    w = weights('validation')
    def estimate(frame,col):
        g = frame.groupby('seed')[col].agg(['sum','size']).reindex(seeds('validation'),fill_value=0)
        return frame[col].mean(), (w@g['sum'].values)/(w@g['size'].values)
    records = []
    for a,sub in df.groupby('task'):
        for metric in ['by_deadline','partner','partner_time','drop','team']:
            ctrl,ctrl_draw = estimate(sub[sub.condition=='C0'],metric)
            for k,f in sub[sub.condition.str.startswith(a)].groupby('condition'):
                val,draw = estimate(f,metric)
                low,high = interval(draw-ctrl_draw)
                records.append(dict(task=a,condition=k,metric=metric,change=val-ctrl,low=low,high=high))
    pd.DataFrame(records).to_csv(folder/'windows_ci.csv',index=False)


if __name__=='__main__':
    occupancy()
    windows()
