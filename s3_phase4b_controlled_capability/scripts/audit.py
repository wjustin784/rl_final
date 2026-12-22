from pathlib import Path
import pandas as pd,hashlib,json
P=Path(__file__).resolve().parents[1]
inv=pd.read_csv(P/'manifests/checkpoint_inventory.csv').set_index('policy_id')
base='bias10_final'
refs=['fcp1','bias4_final']
egos=['sp1','fcp2']
seeds=dict(calibration=(81000,5),validation=(82000,10),pilot=(83000,10),confirmatory=(84000,25))
grid={'P0':[0,0],**{f'A{a}':[a,0] for a in [.12,.2,.3,.4,.6]},**{f'B{a}':[0,a] for a in [.2,.4,.5,.6]},**{f'M{i}':v for i,v in enumerate([[.06,.12],[.1,.2],[.15,.25],[.2,.3],[.25,.4]])}}
if __name__=='__main__':
    for r in inv.itertuples():
        if r.Index=='script':continue
        for f,h in [(r.actor,r.sha256),(r.config,r.config_sha256)]:
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    df=pd.read_csv('s3_phase4_gap_exploration/manifests/seed_inventory.csv')
    rows=[('wrapper_test',80007)]+[('E7',s) for s in range(73200,73225)]+[('smoke',s) for s in range(73100,73105)]
    for k,(a,n) in seeds.items():
        rows.extend((k,s) for s in range(a,a+n))
        (P/'configs'/f'{k}.yaml').write_text(json.dumps(dict(seed=a,n=n,agents=refs if k in ['calibration','validation'] else egos,grid=grid if k=='calibration' else 'selected_parameters.json'),indent=2))
    assert not set(range(81000,84025))&set(df.seed)
    pd.concat([df,pd.DataFrame(rows,columns=['scope','seed']).assign(file='phase3/4b')]).to_csv(P/'manifests/seed_inventory.csv',index=False)
    print('checkpoints, seeds OK')
