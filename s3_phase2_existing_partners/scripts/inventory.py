from pathlib import Path
import pandas as pd
import hashlib,json,yaml,subprocess
import numpy as np
P=Path('s3_phase2_existing_partners')
M=P/'manifests'
D=P/'data/raw'
J=P/'external/jax-aht'
R=Path('experiments/external/ZSC-Eval')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def commit(d):return subprocess.check_output(['git','-C',d,'rev-parse','HEAD'],text=True).strip()
def read(f):return json.loads((M/(f+'.json')).read_text())
j=read('jax_loaded')
task=j['task']['TASK_NAME']
spec=yaml.safe_load((J/'evaluation/configs/global_heldout_settings.yaml').read_text())['heldout_set'][task]
rot=yaml.safe_load((M/'rotate.yaml').read_text())['heldout_set'][task]
files=pd.read_csv(M/'jax_files.csv')
hf=read('hf_dataset')['sha']
assert commit(J)=='87a9e44b9b4c24167905b462f7bf0e3fc554346b'
assert commit(R)=='f940869afc42b688332a385892d8dbb57a190f95'
rc,jc=read('compat_R'),read('compat_J')
assert rc['countdown']==jc['countdown']==list(range(19,-1,-1))
assert rc['environment']['layout']==jc['environment']['layout']
assert rc['environment']['actions']==jc['environment']['actions']
diff={k:[key for key in a if a[key]!=jc['cases'][k][key]] for k,a in rc['cases'].items()}
assert all(v==['mask'] for v in diff.values())
native=dict(H=dict(layout=rc['environment']['layout'],observation='Unknown browser rendering',horizon='observed variable',shaping='Unknown',mask='Unknown',sparse_delivery=5),
            R=rc['environment']|dict(sparse_delivery=20),J=jc['environment']|dict(obs=j['obs'],mask='all six available',sparse_delivery=20,jaxmarl='0.0.7'))
srcs=dict(H='https://github.com/HumanCompatibleAI/overcooked_ai',R='https://github.com/sjtu-marl/ZSC-Eval',J='https://github.com/LARG/jax-aht')
version=dict(H='Unknown',R=commit(R),J=commit(J))
names=dict(H='hh2019',R='ZSC-old',J='JaxAHT-overcooked-v1')
obs=dict(H='Unknown',R='5x5x20',J='650 flat (5x5x26)')
for s,e in native.items():
    df=pd.read_csv(D/(s+'_sources.csv'))
    initial=[json.loads(v) for v in df.initial]
    e.update(id=names[s],commit=version[s],repository=srcs[s],initial_example=initial[0],episodes=len(df),
             unique_initial=len(set(df.initial)),joint_steps=int(df.steps.sum()),used_joint_steps=int(df.analyzed.sum()),
             with_objects=sum(bool(v['objects']) for v in initial),
             with_inventory=sum(any(p['held_object'] for p in v['players']) for v in initial))
native['tests']=dict(case_differences=diff,equivalence='Unverified',countdown=rc['countdown'])
(M/'environment_inventory.json').write_text(json.dumps(native,indent=2))
meta=pd.read_csv(P/'results/partner_metrics.csv').set_index('policy_id')
inventory=[]
def add(s,pid,family,lineage,mode,mask,model='N/A',digest='N/A',idx='N/A',seed='N/A',state='Verified',**kw):
    inventory.append(dict(source=s,policy_id=pid,partner_id=pid,family=family,source_repository=srcs[s],commit_sha=version[s],
        model_file=str(model),sha256=digest,training_seed=seed,checkpoint_index=idx,training_step='Unknown' if seed!='N/A' else 'N/A',
        parent_lineage=lineage,environment_id=names[s],environment_version='Carroll2019' if s=='H' else version[s],
        layout='coordination_ring',observation_space=obs[s],action_space='N S E W STAY INTERACT',masking=mask,
        inference=mode,availability='Available',verification=state,primary=bool(meta.loc[pid,'primary']) if pid in meta.index else False,**kw))
human=Path('experiments/external/human_data/2019_hh_trials_all.pickle')
h=sha(human)
assert h=='ea5a05654173406c63436d8ffc0df4e2421c2bd5b82d2429d0173920710e7e01'
for pid in meta[meta.source=='H'].index:
    add('H',pid,'Carroll 2019',pid[:-1],'observed','Unknown',state='Verified data; proficiency Unknown',data_file=str(human),data_sha256=h)
pool='Leoxxxxh/ZSC-Eval-policy_pool@a39b45a326c6fb9c4aee79550903a7de702c6974'
for v in pd.read_csv(M/'r_checkpoint_metadata.csv').itertuples():
    assert sha(v.actor)==v.sha256
    add('R',v.partner,v.algorithm,'HSP'+str(v.family),'stochastic','native enabled',v.actor,v.sha256,v.benchmark_tag,'Unknown',
        'Verified YAML and weights; chronology Unverified',export_seed_hint=int(v.family),model_source=pool,
        config_file=v.config,config_sha256=sha(v.config),selection_return='Unknown')
f='experiments/external/policy_pool/random1/fcp/s2/fcp-S2-s36/1.pt'
add('R','fcp1','FCP S2','FCP-S2-s36','stochastic','native enabled',f,sha(f),'1.pt','Unknown',model_source=pool,role='reference')
add('R','script','bot_p0.5','bot_p0.5','original scripted','no network mask',role='reference')
for e in j['entries']:
    base=e['base']; cfg=spec[base];pid=e['policy_id']
    assert e['mode']==cfg.get('test_mode',False)
    overlap=base in rot and all(cfg.get(k)==rot[base].get(k) for k in ['actor_type','path','idx_list','p_plate_on_counter','p_onion_on_counter'])
    opt=dict(rotate_config_overlap=overlap,role='target+reference' if pid in ['J00','J06'] else 'target',
             config_entry=e['name'],test_mode=e['mode'],params_sha256=e['params_sha256'] or 'N/A')
    if 'path' in cfg:
        bc=base=='human_proxy'
        root=cfg['path'].rstrip('/')+('/0' if bc else '')
        subset=files[files.path.str.startswith(root.split('/',1)[1]+'/')].sort_values('path')
        assert len(subset)>0
        digest=hashlib.sha256(''.join(f'{r.sha256}  {r.path}\n' for r in subset.itertuples()).encode()).hexdigest()
        seed='Unknown'
        if not bc:
            params=yaml.safe_load((P/'external'/Path(root).parent/'.hydra/config.yaml').read_text())
            seed=params['SEED'] if 'SEED' in params else params['algorithm']['TRAIN_SEED']
            assert e['index'] in cfg['idx_list']
        add('J',pid,base,root,'native argmax + BC unblock' if bc else 'argmax' if e['mode'] else 'sample','all available',
            P/'external'/root,digest,'0' if bc else json.dumps(e['index']),'Unknown',
            'Verified native load' if e['in_bounds'] else 'Unverified index out of bounds; duplicates J01',
            config_training_seed=seed,checkpoint_key=cfg.get('ckpt_key','params'),model_source='jaxaht/eval-teammates@'+hf,**opt)
    else:
        script=J/'agents/overcooked'/(cfg['actor_type']+'.py')
        add('J',pid,base,base,'native scripted','all available',config_file=str(script),config_sha256=sha(script),**opt)
a=pd.DataFrame(inventory)
assert a.rotate_config_overlap.eq(True).sum()==9 and len(a)==76
a.to_csv(M/'partner_inventory.csv',index=False)
print(a.groupby('source').primary.sum())
