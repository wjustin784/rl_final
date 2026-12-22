"""Check native event chronology, prediction folds, selected weights and gate behavior."""
from pathlib import Path
import pandas as pd,numpy as np,orjson,gzip,json,hashlib,subprocess,tempfile,sys,shutil
from gate import P,verify
O=P/'results'
read=lambda n:pd.read_csv(O/n)
pair=verify()[0]
z=read('e6/candidate_pair_summary.csv').query("variant=='primary'")
assert len(z)==513 and len(z.query("status=='Pass'"))==2
assert len(read('e6/all_candidate_pairs.csv'))==171
q=read('e6/reference_sensitivity.csv').query("variant=='primary'")
assert len(q)==1026
y=read('e6/context_matched_events.csv')
a=y.groupby(['left','right','task','reference','side'])[['attempt_weight','completed_weight']].sum().reset_index()
c=a.merge(q,on=['left','right','task','reference'],validate='m:1')
assert np.allclose(c.attempt_weight,c.matched_attempts) and np.allclose(c.completed_weight,c.matched_events)
assert c.completed_weight.sum()==q.matched_events.sum()*2
for s in ['e6','e7']:
    d=read(s+'/selected_intervals.csv')
    assert d.estimate.notna().all()
f=read('e8/feature_dataset.csv')
pred=read('e8/heldout_predictions.csv')
assert pred.groupby('seed').fold.nunique().eq(1).all()
assert len(pred)==3*len(f)+f.y_primary.count()
assert pred[['p_A','p_AB']].notna().all().all()
assert not pred.duplicated(['episode_id','t','h','target']).any()
ep=read('e7/episode_metrics.csv')
assert len(ep)==200 and ep.groupby('seed').size().eq(8).all() and ep.seed.min()==73200
assert np.allclose(ep.team_return,ep.deliveries*20)
# Independently read realized state changes, excluding future information from feature checks.
bn=read('e7/bottleneck_events.csv')
data=[];checks=0;history=0
features={k:g for k,g in f.groupby('episode_id')}
events={k:g for k,g in bn.groupby('episode_id')}
rows=0
with gzip.open(P/'data/common_trajectories/R.jsonl.gz','rb') as stream:
    for _ in range(200):
        seq=[[orjson.loads(stream.readline()) for j in range(400)] for i in range(2)]
        eid=seq[0][0]['episode_id']
        idx=1-int(eid.split('__')[-1])
        b=seq[idx]
        foot=[]
        for i,side in enumerate(seq):
            for j,x in enumerate(side):
                assert x['episode_id']==eid and x['player_index']==i and x['timestep']==j
                if j:assert side[j-1]['state_after']==x['state_before']
                before=x['held_object_before'];after=x['held_object_after']
                m={(None,'onion'):'pickup_onion',('dish','soup'):'soup_pickup',('onion',None):'placement',('soup',None):'delivery'}.get((before,after))
                if not m:continue
                pt=tuple(np.add(x['position_before'],x['orientation_before']))
                if m in ['placement','soup_pickup'] and pt in [(3,0),(4,1)] or m=='delivery' and pt==(2,4):
                    assert x['task_event']==m
                    foot.append((j,i,m,str(list(map(int,pt)))))
        for w in features[eid].itertuples():
            hist=b[w.t-w.h:w.t]
            assert w.I==sum(v['action']==5 for v in hist) and w.V==sum(v['invalid_interaction'] for v in hist)
            assert (w.I==0)==pd.isna(w.V_ratio)
            assert w.elapsed<=w.h and w.t+w.h<=400
            fut=[v for v in foot if w.t<=v[0]<w.t+w.h]
            if pd.notna(w.y_primary):assert w.y_primary==any(v[2]==w.task for v in fut)
            assert w.y_team_delivery==any(v[2]=='delivery' for v in fut)
            assert w.y_team_progress==bool(fut) and w.y_ego_progress==any(v[1]!=idx for v in fut)
            history+=1
        if eid in events:
            for v in events[eid].itertuples():
                for h in [10,20,40]:
                    end=min(400,v.start+h)
                    pickup=min([j for j,i,m,k in foot if v.start<=j<end and m=='soup_pickup' and k==v.pot],default=401)
                    same=min([j for j,i,m,k in foot if pickup<j<end and m=='placement' and k==v.pot],default=401)
                    either=min([j for j,i,m,k in foot if pickup<j<end and m=='placement'],default=401)
                    if h==20:
                        assert (same<401)==(v.restored==1)
                        assert (pickup<401)==pd.notna(v.pickup_latency)
                        checks+=1
                    data.append(dict(ego=v.ego,partner=v.partner,h=h,complete_window=end-v.start==h,pickup=pickup<401,same_pot=same<401,any_pot=either<401))
        rows+=800
    assert not stream.readline()
assert checks==116 and history==len(f)
s=pd.DataFrame(data).groupby(['ego','partner','h','complete_window']).agg(n=('pickup','size'),picked=('pickup','sum'),same_pot=('same_pot','sum'),any_pot=('any_pot','sum'))
s.to_csv(O/'e7/bottleneck_sensitivity.csv')
with tempfile.TemporaryDirectory() as d:
    root=Path(d)/P
    (root/'manifests').mkdir(parents=True)
    for k in ['Conditional','Inconclusive','Fail']:
        (root/'manifests/selected_partners.json').write_text(json.dumps(dict(gate_1=k,selected=[],proceed=False)))
        assert subprocess.run([sys.executable,(P/'scripts/gate.py').resolve()],cwd=d).returncode==3
checks=dict(pairs=171,pair_tasks=513,matched_rows=len(y),seat_transitions=rows,verified_onsets=checks,verified_windows=history,
            oof_rows=len(pred),heldout_seeds=int(pred.seed.nunique()),negative_gate_tests=3)
(P/'manifests/output_checks.json').write_text(json.dumps(checks,indent=2))
print(checks)
