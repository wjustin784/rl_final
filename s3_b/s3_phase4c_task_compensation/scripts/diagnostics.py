"""Descriptive checks after the prespecified gates. Never filter the primary pairs."""
import pandas as pd
from common import OUT, ROOT, read


def reference():
    rows = []
    for path in sorted((ROOT/'data/validation').glob('*.gz')):
        (_,seed,ref,e,k,*_),seq,end = read(path)
        p = 1-e
        positions = [r[0]['players'][p]['position'] for r in seq]+[end['players'][p]['position']]
        rows.append(dict(seed=seed,agent=ref,seat=e,condition=k,
                         moved=sum(x!=y for x,y in zip(positions,positions[1:])),
                         active=sum(r[4][p]!='' for r in seq)))
    folder = OUT/'validation'
    df = pd.read_csv(folder/'episodes.csv').merge(pd.DataFrame(rows),validate='one_to_one')
    assert (df.moved>0).all()
    df.groupby(['agent','condition'])[['moved','active','PA','PB','PD','TA','TB','TD','reward']].mean().to_csv(folder/'activity.csv')
    total = df.drop(columns=["seed","seat"]).groupby('condition').sum(numeric_only=True)
    for a in 'AB':
        total[a+'fraction'] = total[a+'direct']/total[a+'takes']
    total.to_csv(folder/'totals.csv')


def paired():
    folder = OUT/'pilot'
    df = pd.read_csv(folder/'scenarios.csv')
    assert (df.partner+df.ego+df.unresolved==1).all()
    df['winner'] = df[['partner','ego','unresolved']].idxmax(axis=1)
    index = ['task','agent','seed','id']
    c0 = df[df.condition=='C0'].set_index(index)
    c1 = df[df.condition!='C0'].set_index(index)
    paired = c0.join(c1,lsuffix='_0',rsuffix='_1',validate='one_to_one')
    assert (paired.team_1-paired.team_0==paired.ego_1-paired.ego_0+paired.partner_1-paired.partner_0).all()
    paired.groupby(['task','agent','winner_0','winner_1']).size().rename('n').to_csv(folder/'fates.csv')
    df['ego_success_time'] = df.ego_time.where(df.ego==1)
    df['team_success_time'] = df.team_time.where(df.team==1)
    summary = df.groupby(['task','agent','condition'])
    summary[['ego','partner','unresolved','team','access_held','focal_block','exposed','drop','switch','handoff']].sum().to_csv(folder/'counts.csv')
    summary[['ego_success_time','team_success_time','eta','alt_eta','blocked','retries']].mean().to_csv(folder/'times.csv')


if __name__=='__main__':
    reference()
    paired()
