"""Check B's exact temporal pattern, task mix, and sensitivity to duplicated slots."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import read,write,pool,desc,MAIN,SEED,DRAWS
from experiments.s3.human import action_pair
from experiments.s3.metrics import STAY

w=read('windows')
w=w[w.layout==MAIN].copy()
events=read('interactions')
o=events[(events.layout==MAIN)&(events.kind=='onion_at_onion')]
h=read('human_player_metrics')
h=h[h.layout==MAIN]
hum=pd.read_csv('experiments/data/hh2019.csv.gz').query("layout_name==@MAIN")
lookup={(x.trial_id,x.cur_gameloop):action_pair(x.joint_action) for x in hum.itertuples()}
rows=[]
for group in ['Human','B','B Confirm']:
    if group=='Human':
        z=o[o.group=='Human']
        base=w[w.group=='Human']
        keys=['actor','trial','seat','window']
    else:
        run='confirm' if group=='B Confirm' else 'coverage_refined'
        z=o[(o.group=='B')&(o.run==run)]
        base=w[(w.group=='B')&(w.run==run)]
        keys=['actor','seed','anchor','seat','window']
    for x in base.itertuples():
        part=z
        for key in keys:
            part=part[part[key]==getattr(x,key)]
        hits=set(part.step)
        start=int(x.start_step) if group=='Human' else 0
        pairs=[t for t in hits if t+1 in hits]
        eligible=[t for t in pairs if t+8<start+400]
        if group=='Human':
            pulse=sum(all(lookup[x.trial,t+j][x.seat]==STAY for j in range(2,9)) for t in eligible)
        else:
            # Delay.step was replayed and checked at every recorded step.
            assert len(pairs)==x.repeats
            pulse=len(eligible)
        rows.append(dict(group=group,**{key:getattr(x,key) for key in keys},onion=len(hits),
                         adjacent_pairs=len(pairs),full_followup=len(eligible),two_plus_seven=pulse,
                         interactions=x.interactions,invalid=x.invalid,consecutive=x.consecutive))
pulse=pd.DataFrame(rows)
write('pulse_windows',pulse)
print(pulse.groupby('group').sum(numeric_only=True).iloc[:,3:].to_string())
per=pulse[pulse.group=='Human'].groupby('actor').onion.sum().reset_index()
h=h.merge(per)
h['onion_rate']=h.onion/h.interactions.replace(0,np.nan)
h['other_rate']=(h.invalid-h.onion)/h.interactions.replace(0,np.nan)
from analysis import compare
write('human_b_specificity',[compare(h,outcome=k) for k in ['onion_rate','other_rate']])
write('human_onion_rates',h[['actor','dyad','skill_group','interactions','onion','onion_rate','other_rate']])
# Second estimand: match exposure length by reporting individual windows, including zeros.
windows=pulse.copy()
windows['rate']=windows.invalid/windows.interactions.replace(0,np.nan)
windows['onion_rate']=windows.onion/windows.interactions.replace(0,np.nan)
summary=[]
for name,sub in windows.groupby('group'):
    for metric in ['rate','onion_rate']:
        summary.append(dict(group=name,metric=metric,windows=len(sub),n=sub[metric].count(),
                            with_onion=(sub.onion>0).sum(),zero=(sub[metric]==0).sum(),
                            **sub[metric].describe(percentiles=[.1,.25,.5,.75,.9]).to_dict()))
write('calibration_400',summary)
r=w[w.group=='R'].merge(read('r_checkpoint_metadata')[['partner','sha256','benchmark_tag']],left_on='actor',right_on='partner')
key=['sha256','seed','seat','anchor']
assert (r.groupby(key)[['steps','interactions','invalid','reward']].nunique()<=1).all().all()
unique=r.drop_duplicates(key)
write('r_deduplicated', [desc('retained 304',pool(unique,['sha256']))])
write('r_by_anchor_seat',[desc(f'{a} seat {s} {tag}',pool(z,['actor'])) for (a,s,tag),z in r.groupby(['anchor','seat','benchmark_tag'])])
c=read('context_windows')
rc=c[(c.group=='R')&(c.layout==MAIN)].merge(read('r_checkpoint_metadata')[['partner','family','benchmark_tag']],left_on='actor',right_on='partner')
z=rc.groupby(['family','benchmark_tag','context','item','tile','mask_allowed'],as_index=False)[['steps','active','interactions','invalid']].sum()
z['invalid_per_active']=z.invalid/z.active.replace(0,np.nan)
write('r_task_opportunities',z)
# Sensitivity to clustering and skew with a fixed estimated proxy and split.
rows=[]
for pair in h.dyad.unique():
    z=h[h.dyad!=pair].dropna(subset=['rate'])
    v=z.groupby('skill_group').rate.mean()
    rows.append(dict(omitted=pair,low_minus_high=v.Low-v.High,rho=z.skill.corr(z.rate,method='spearman')))
write('leave_pair_out',rows)
print(pd.DataFrame(rows).describe())
# Within-dyad direction among complete pairs. Do not treat different layouts as new pairs.
pairs=[]
for pair,g in h.groupby('dyad'):
    lo,hi=g.sort_values('skill').to_dict('records')
    pairs.append(dict(dyad=pair,lower=lo['actor'],higher=hi['actor'],proxy_gap=hi['skill']-lo['skill'],
                      low_minus_high=lo['rate']-hi['rate'] if hi['skill']>lo['skill'] else np.nan))
write('within_dyad',pairs)
v=pd.DataFrame(pairs).low_minus_high.dropna().to_numpy()
draws=np.random.default_rng(SEED).choice(v,(DRAWS,len(v))).mean(1)
write('within_dyad_summary',[dict(n=len(v),positive=(v>0).sum(),negative=(v<0).sum(),tied=(v==0).sum(),
                                 mean=v.mean(),lo=np.quantile(draws,.025),hi=np.quantile(draws,.975))])
