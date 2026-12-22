"""Selected contrast, seed block intervals, and matched onion distributions for E6 and E7."""
import numpy as np,pandas as pd
from gate import verify,P
from match_partners import cfg,quant,divide
O=P/'results'
lo,hi=[verify()[0][k] for k in ['lower_B','higher_B']]
def summarize(stage,attempts,episodes,seed):
    output=[];summary=[];matched=[]
    for mate,x in episodes.groupby('mate'):
        x=x.sort_values(['pid','seed'])
        labels=sorted(x.seed.unique())
        assert len(labels)==25
        rng=np.random.default_rng(seed)
        draws=rng.multinomial(25,[1/25]*25,size=3000)
        common=x.groupby(['pid','seed'])[['I','V','full_pot','full_opps']].sum()
        z=attempts[(attempts.mate==mate)&(attempts.task=='onion')&attempts.policy_id.isin([lo,hi])].copy()
        for flag in ['start','complete']:
            sub=z if flag=='start' else z[z.end=='complete']
            keys=['player_index','origin','start_xy','start_dir','pot_top','pot_right','other_cargo']+(['dest'] if flag=='complete' else [])
            count=sub.groupby(keys+['policy_id']).size().unstack().reindex(columns=[lo,hi]).fillna(0)
            a=sub.join(count.min(axis=1).rename('count'),on=keys)
            z['w_'+flag]=a['count']/a.groupby(keys+['policy_id']).start.transform('size')
        z['w_complete']=z.w_complete.fillna(0)
        matched.append(z[z.w_start>0])
        dif={}
        for pid in [lo,hi]:
            g=z[z.policy_id==pid]
            def collect(k,v):
                v=np.asarray(v)
                if k not in dif:dif[k]=[]
                dif[k].append(v)
                low,high=np.nanquantile(v[1:],[.025,.975])
                output.append(dict(stage=stage,mate=mate,policy_id=pid,metric=k,estimate=v[0],lo=low,hi=high))
            w=np.vstack((np.ones(25),draws))
            I,V,full,opps=(w@common.loc[pid].values).T
            collect('B',V/I)
            collect('full_given_exposure',full/np.where(opps>0,opps,np.nan))
            def aggregate(a):
                return w@pd.Series(np.asarray(a),index=g.seed).groupby(level=0).sum().reindex(labels,fill_value=0).values
            collect('V_attempt',aggregate(g.w_start*g.invalid_steps)/aggregate(g.w_start))
            collect('completion',aggregate(g.w_start*g.end.eq('complete'))/aggregate(g.w_start*g.end.ne('right_censored')))
            for m in ['duration','path_efficiency']:
                v=g[(g.w_complete>0)&g[m].notna()]
                mat=v.pivot_table(index='seed',columns=m,values='w_complete',aggfunc='sum').reindex(labels).fillna(0)
                collect(m,[quant(mat.columns.to_numpy(),j) for j in w@mat.values])
            x1=x[x.pid==pid]
            for v in x1.itertuples():
                summary.append(dict(stage=stage,mate=mate,policy_id=pid,seed=v.seed,seat=v.seat,I=v.I,V=v.V,B=divide(v.V,v.I)))
        for k,(l,h) in dif.items():
            d=h-l;ci=np.nanquantile(d[1:],[.025,.975])
            output.append(dict(stage=stage,mate=mate,policy_id='high_minus_low',metric=k,estimate=d[0],lo=ci[0],hi=ci[1]))
    for name,t in [('selected_intervals',pd.DataFrame(output)),('selected_onion',pd.concat(matched)),('selected_episodes',pd.DataFrame(summary))]:
        t.to_csv(O/stage/(name+'.csv'),index=False)
def e6():
    et=pd.read_csv(P/'data/processed/attempts.csv').rename(columns={'partner_id':'mate'})
    raw=str(P/'data/raw/e6/s3_phase2_existing_partners/data/raw/R_')
    x=pd.read_csv(raw+'episodes.csv').rename(columns={'partner_id':'mate','policy_id':'pid','player_index':'seat','invalid':'V','interactions':'I'})
    x=x[x.pid.isin([lo,hi])].copy()
    o=pd.read_csv(raw+'opportunities.csv').query("context=='full_pot'").set_index('episode_id')
    x['full_pot']=x.episode_id.map(o.invalid).fillna(0)
    x['full_opps']=x.episode_id.map(o.steps).fillna(0)
    summarize('e6',et,x,37201)
def e7():
    x=pd.read_csv(O/'e7/episode_metrics.csv').rename(columns={'partner':'pid','ego':'mate'})
    x['seat']=1-x.seat
    summarize('e7',pd.read_csv(P/'data/processed/formal_attempts.csv').rename(columns={'ego':'mate'}),x,37202)
if __name__=='__main__':
    import sys
    {'e6':e6,'e7':e7}[sys.argv[1]]()
