from shared import *
import inspect,sys
from s3_phase2_existing_partners.scripts import extract as ext
from analyze_post_invalid import extract
from analyze_joint_coverage import profiles
from post_tables import summarize
root=P/'data/raw/b3_raw_trajectories'
ext.P=P;ext.RAW=D
(P/'data/common_trajectories').mkdir(exist_ok=True)
inv=pd.read_csv(M/'additional_partner_inventory.csv').dropna(subset=['policy_id']).set_index('policy_id')
def convert(code,src):
    # Reuse the exact Phase 2 readers with only input directory and file count changed.
    fn=code.lower()+'_games'
    s=inspect.getsource(getattr(ext,fn))
    if code=='J':s=s.replace("RAW/'j'","new_folder").replace('==36','==8')
    else:
        a=s.index('for path in ');b=s.index('        df=',a)
        s=s[:a]+'for path in [new_folder]:\n'+s[b:]
    scope=vars(ext).copy();scope['new_folder']=root/(src+'_formal')
    exec(s,scope)
    setattr(ext,fn,scope[fn])
    ext.process(code)
    extract(src,P/f'data/common_trajectories/{code}.jsonl.gz',set(inv.index))
def collect():
    old=lambda k:pd.concat([pd.read_csv(D/f'{i}_{k}.csv') for i in 'RJ'],ignore_index=True)
    ep=old('episodes').drop(columns='source').join(inv[['source','lineage']],on='policy_id')
    assert len(ep)==1112 and ep.episode_id.is_unique
    checks=pd.concat([pd.read_json(M/'BC_pilot.json'),pd.read_csv(M/'SP_pilot_checks.csv')])
    assert len(checks)==20 and (checks.episodes==10).all()
    save(B3/'b3_pilot_validation.csv',checks)
    save(B3/'b3_episode_metrics.csv',ep)
    z=ep.groupby('policy_id');m=z[['steps','interactions','invalid']].sum()
    m['episodes']=z.size();m['invalid_rate']=m.invalid/m.interactions;m['invalid_per100']=100*m.invalid/m.steps
    m['interval']=old('events').groupby('policy_id').gap.median()
    r=old('runs').groupby('policy_id').length
    m['run_length']=r.median();m['longest_run']=r.max()
    m=m.join(inv[['source','lineage']]);m['group']=m.source
    e=pd.concat([pd.read_csv(D/f'events_{i}.csv',low_memory=False) for i in ['BC','SP']]).drop(columns='source').join(m[['source','lineage','group']],on='policy_id')
    summarize(e,B3)
    x=profiles(m,['BC','SP'],e,B3)
    save(B3/'reference.csv',ep.groupby(['policy_id','partner_id'])[['interactions','invalid','steps','stay']].sum().reset_index())
    print(x[['invalid_rate','interval','repeat']])
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='collect':collect()
        else:convert(*a.split('_'))
