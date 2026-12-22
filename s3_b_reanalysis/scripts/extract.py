"""Read archives only. The legacy simulator is used for single-step rule checks."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from experiments import harness
from experiments.s3.human import DEFAULT_SOURCE, read_trials, audit_mirror, sha256_file, action_pair
from experiments.s3.metrics import held, target, terrain, object_map, INTERACT, STAY
from experiments.s3.research.observations import human_frames, frame
from experiments.s3.research.routes import pot_count, OUTCOMES, STAGES
from experiments.s3.research.agents import Delay
from experiments.s3.research.effects import traces
from experiments.s3.research.run import reference
from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState, OvercookedGridworld

OUT = Path('s3_b_reanalysis/results')
OUT.mkdir(exist_ok=True)
SRC = Path('experiments/s3/results')
EXT = Path('experiments/external')
ZSC = EXT/'ZSC-Eval/zsceval'
POOL = EXT/'policy_pool'
MAIN = 'coordination_ring'
files = set()
windows, exposures, events, checks, taps = [], [], [], [], []
mask_checks = set()


def save(name, rows):
    pd.DataFrame(rows).to_csv(OUT/(name+'.csv'), index=False)


def load(path):
    files.add(path)
    return json.loads(path.read_text())


def metadata():
    conf, path = reference('random1')
    prov = load(SRC/'research/coverage/provenance.json')['identity']
    assert all(prov['config']['partners'][k] == spec for k,spec in conf.items())
    for key, digest in prov['artifacts'].items():
        source = POOL/key.split('/policy_pool/')[-1]
        files.add(source)
        assert sha256_file(source) == digest
    rows = []
    for name, spec in conf.items():
        i, tag = name[4:].split('_')
        seed = spec['family']
        mid = tag == 'mid'
        # Match explicit agent keys, never silently substitute YAML ordinal for HSP id.
        key, buddy, stem = ((name,'br_agent','br_'+i) if mid else
                          (f'hsp{seed}_final_w0',f'hsp{seed}_final_w1',f'hsp{seed}'))
        source = ZSC/f'scripts/overcooked/eval/results/random1/bias/eval-{stem}.json'
        ev = load(source)
        returns = [ev[f'{a}-{b}-eval_ep_sparse_r'] for a,b in [(key,buddy),(buddy,key)]]
        cfg = harness._policy_config(spec['config'])[0]
        rows.append(dict(partner=name,algorithm='HSP S1 '+cfg.algorithm_name,actor=POOL/spec['actor'],
                         config=POOL/spec['config'],sha256=sha256_file(POOL/spec['actor']),
                         family=seed,seed_by_export_convention=seed,verified_training_seed=None,
                         benchmark_tag=tag,selection_rule='half_return_target' if mid else 'last_version_target',
                         verified_training_step=None,early_verified=False,mask=True,
                         reference_type='BR' if mid else 'HSP paired w1',reference_key=key,
                         reference_partner=buddy,reference_reward_seat0=returns[0],reference_reward_seat1=returns[1],
                         reference_file=source))
    meta = pd.DataFrame(rows)
    meta['shared_weight'] = meta.sha256.duplicated(keep=False)
    assert len(meta)==20 and meta.sha256.nunique()==19
    return meta


def ready(obj):
    if not obj or obj['name']!='soup':
        return False
    return pot_count(obj)==3 and (obj['is_ready'] if 'is_ready' in obj else obj['state'][2]>=20)


def legacy(s):
    def convert(o):
        if not o or o['name']!='soup':
            return o
        assert all(i['name']=='onion' for i in o['_ingredients'])
        return dict(position=o['position'], name='soup', state=('onion',pot_count(o),max(0,o['_cooking_tick'])))
    return dict(players=[p|dict(held_object=convert(p['held_object'])) for p in s['players']],
                objects=[convert(o) for o in s['objects']],order_list=None,timestep=0)


def effect(s):
    # Ignore passive clock differences across serialization formats.
    return ([held(p) for p in s['players']], sorted((tuple(o['position']),o['name'],
            pot_count(o) if o['name']=='soup' else 0) for o in s['objects']))


def context(grid, f, seat):
    p = f.state['players'][seat]
    pos, item = target(p), held(p)
    t, o = terrain(grid,pos), object_map(f.state).get(pos)
    # Return type and INTERACT availability, following Overcooked_Env._get_available_actions.
    if t==' ':
        occupied = tuple(f.state['players'][1-seat]['position'])==pos
        return ('occupied_floor' if occupied else 'empty_floor'),False
    if t in 'OTD' and item:
        return ('onion_at_onion' if item=='onion' and t=='O' else 'other_full_dispenser'),False
    if t=='S' and not ready(p['held_object']):
        return 'no_completed_soup',item=='soup'
    if t=='X' and bool(item)==bool(o):
        return ('occupied_counter' if item else 'empty_counter'),False
    if t=='P':
        if item not in ('onion','tomato','dish'):
            return 'pot_incompatible',False
        if item=='dish' and not ready(o):
            return ('cooking_wait' if pot_count(o)==3 else 'dish_incomplete_pot'),True
        if item!='dish' and pot_count(o)>=3:
            return 'full_pot',True
    return 'compatible',True


def inspect(fs, grid, seat, meta, env, raw=None):
    c = Counter()
    bins = defaultdict(Counter)
    last = False
    start = None
    sim = raw is not None
    for j,f in enumerate(fs):
        p = f.state['players'][seat]
        item = held(p)
        a = f.details[seat]
        ctx, allowed = context(grid,f,seat)
        tile = 'floor' if a['tile']==' ' else a['tile']
        key = (ctx,tile,item or 'empty',allowed)
        if env and key not in mask_checks:
            env.base_env.state = OvercookedState.from_dict(f.state if sim else legacy(f.state))
            assert bool(env._get_available_actions()[seat][-1])==allowed
            mask_checks.add(key)
        act = f.actions[seat]
        hit = act==INTERACT
        old = a['interaction']
        changed = held(f.next_state['players'][seat])!=item
        assert not changed or hit
        category = ''
        if hit:
            if sim:
                state=OvercookedState.from_dict(f.state)
                env.base_env.mdp.resolve_interacts(state,f.actions)
                assert effect(state.to_dict())==effect(f.next_state)
            if env and meta['group']=='R':
                assert allowed
            if changed:
                category = 'effective'
            elif old=='contested':
                category = 'contested'
            elif ctx=='compatible' or old=='effective':
                category = 'unresolved'
            else:
                category = ctx
        invalid = hit and category not in ('effective','contested','cooking_wait','unresolved')
        strict = invalid and category not in ('empty_counter','occupied_counter','dish_incomplete_pot','full_pot')
        vals = dict(steps=1,active=act!=STAY,interactions=hit,invalid=invalid,strict=strict,
                    suspected=a['suspected'],consecutive=last and invalid,
                    contested=category=='contested',waiting=category=='cooking_wait',
                    unresolved=category=='unresolved',effective=changed,collisions=a['collision_block'])
        bins[key].update({k:int(v) for k,v in vals.items()})
        c.update(vals)
        last = invalid
        if hit:
            events.append(meta|dict(step=f.step,kind=category,context=ctx,tile=tile,item=item or 'empty',
                                    invalid=invalid,strict=strict,mask_allowed=allowed,old=old,
                                    manipulation=raw[j]['partner_manipulation'] if sim else ''))
        if item in STAGES:
            c[STAGES[item]+'_steps']+=1
        for stage, event in OUTCOMES.items():
            if f.events[seat]==event:
                assert hit and changed
                c[stage]+=1
        if item=='onion' and changed:
            if f.events[seat]==OUTCOMES['prep'] and start is not None:
                c['cycles']+=1
                c['cycle_steps']+=j-start
            start=None
        if f.events[seat]=='pickup_onion_from_O':
            start=j
    for (ctx,tile,item,allowed),v in bins.items():
        exposures.append(meta|dict(context=ctx,tile=tile,item=item,mask_allowed=allowed,**v))
    for k in ['prep','plate','serve','prep_steps','plate_steps','serve_steps','cycles','cycle_steps']:
        c[k]+=0
    return dict(c)


def humans(env, grid):
    mirror = Path('experiments/data/hh2019.csv.gz')
    files.update([DEFAULT_SOURCE,mirror])
    d = read_trials(DEFAULT_SOURCE)
    mirror_check = audit_mirror(d,mirror)
    assert not any(mirror_check['field_mismatches'].values()) and mirror_check['matching_keys']==len(d)
    assert (d.player_0_is_human & d.player_1_is_human).all()
    assert not d.isna().any().any()
    for (layout,trial),g in d.groupby(['layout_name','trial_id']):
        g = g.sort_values('cur_gameloop',kind='stable')
        geo, fs = human_frames(g)
        if layout==MAIN:
            assert geo==grid
        mdp = OvercookedGridworld([list(r) for r in geo], [p['position'] for p in fs[0].state['players']])
        ids = [g[f'player_{i}_id'].iloc[0] for i in range(2)]
        n = sum(INTERACT in f.actions for f in fs)
        # Compare the actual holdings and object transfers with the legacy rule engine.
        mismatch = 0
        for f in fs:
            if INTERACT in f.actions:
                s = OvercookedState.from_dict(legacy(f.state))
                mdp.resolve_interacts(s,f.actions)
                mismatch += effect(s.to_dict())!=effect(f.next_state)
        assert not mismatch, (trial,mismatch)
        press = sum(INTERACT in action_pair(x) and b!=1 for x,b in zip(g.joint_action,g.button_press))
        assert not press
        checks.append(dict(trial=trial,layout=layout,rows=len(g),transitions=len(fs),
                           virtual=g.cur_gameloop.duplicated().sum(),gaps=g.cur_gameloop.nunique()-1-len(fs),
                           missing_post_interacts=action_pair(g.joint_action.iloc[-1]).count(INTERACT),
                           button_mismatch=press,checked_joint_interacts=n,rule_mismatch=mismatch,
                           windows=len(fs)//400,unused_transitions=len(fs)%400))
        for w in range(len(fs)//400):
            block=fs[400*w:400*(w+1)]
            assert block[-1].step-block[0].step==399
            for seat in (0,1):
                meta=dict(group='Human',layout=layout,actor=str(ids[seat]),dyad='-'.join(map(str,sorted(ids))),
                          seat=seat,trial=trial,window=w,start_step=block[0].step)
                windows.append(meta|inspect(block,geo,seat,meta,env if layout==MAIN else None))
    save('human_data_checks',checks)
    prior=SRC/'human_2019_audited/player_map_metrics.csv'
    files.add(prior)
    full=pd.read_csv(prior).query('layout==@MAIN')
    assert full.steps.sum()==43142 and full.suspected_errors.sum()==221
    save('prior_full_trial',full[['player_id','steps','suspected_errors','suspected_error_rate','interact','invalid_interact']])


def simulation(env,grid):
    # All recovery variants, excluding smoke duplicates and unrelated treatments.
    for run in ['coverage','coverage_refined','confirm','explore_ring','unmask','random3']:
        path=SRC/('b_validation' if run in ('unmask','random3') else 'research')/run
        cfg=load(path/'config.json')
        e=pd.read_csv(path/'episodes.csv')
        files.update([path/'episodes.csv',path/'provenance.json'])
        keep=['ring_b','path_b','base','ring_base','motor_control','b_recovery','b_stress']
        e=e[e.partner.isin(keep)|e.group.isin(['R','R no mask'])]
        print(run,len(e))
        if run=='random3':
            env=harness.make_env('random3')
            grid=tuple(''.join(r) for r in env.base_env.mdp.terrain_mtx)
            assert env.base_env.mdp.soup_cooking_time==20
        for row,raw in traces(path,e):
            files.add(path/row.trace)
            spec=cfg['partners'][row.partner]
            seat=1-row.seat
            group=row.group if row.group in ('R','R no mask') else ('B' if spec.get('model')=='recovery' else 'Base')
            meta=dict(group=group,layout=MAIN if run!='random3' else 'random3',actor=row.partner,
                      run=run,anchor=row.ego,seat=seat,seed=row.seed,window=0)
            fs=[]
            c=Counter(eligible=0,onsets=0,repeats=0,pauses=0)
            delay=Delay('recovery',spec.get('dose',0),row.seed^0x8F3A7)
            assert len(raw)==400 and sum(x['sparse_reward'] for x in raw)==row.reward
            for t,x in enumerate(raw):
                assert x['ego_seat']==row.seat and (not t or x['state']==raw[t-1]['next_state'])
                f=frame(t,x['state'],x['next_state'],x['executed_joint_action'],tuple(x['events']),grid,20)
                fs.append(f)
                if group not in ['B','Base']:
                    continue
                intended=action_pair(x['intended_joint_action'])[seat]
                p=f.state['players'][seat]
                c['eligible']+=held(p)=='onion' and not delay.recovery_used and intended not in (STAY,INTERACT) and terrain(grid,target(p))=='O'
                actual,reason=delay.step(f.state,seat,grid,intended,20)
                assert (actual,reason)==(f.actions[seat],x['partner_manipulation'])
                c.update(dict(onsets=reason=='initial_tap',repeats=reason=='repeated_tap',pauses=reason=='recovery_pause'))
                if reason in ('initial_tap','repeated_tap') and run=='confirm':
                    alt=list(f.actions)
                    alt[seat]=STAY
                    new,info=env.base_env.mdp.get_state_transition(OvercookedState.from_dict(f.state),tuple(alt))
                    assert context(grid,f,seat)[0]=='onion_at_onion' and actual==INTERACT
                    taps.append(meta|dict(step=t,reason=reason,state_equal=json.loads(json.dumps(new.to_dict()))==f.next_state,
                                          reward_equal=sum(info['sparse_reward_by_agent'])==x['sparse_reward']))
            z=inspect(fs,grid,seat,meta,env,raw)
            assert (z['interactions'],z['suspected'])==(row.partner_interacts,row.partner_suspected)
            windows.append(meta|z|dict(c)|dict(dose=spec.get('dose',0),reward=row.reward,trace=str(path/row.trace)))
    env.close()
    prior=SRC/'b_validation/policy_check/replayed_episodes.csv'
    files.add(prior)
    check=pd.read_csv(prior)
    diff=pd.DataFrame(taps).groupby(['anchor','seat','seed']).size()
    assert all(diff.get((r.ego,1-r.seat,r.seed),0)==r.replaced_interactions for r in check.itertuples())
    assert len(taps)==812 and all(x['state_equal'] and x['reward_equal'] for x in taps)
    save('b_tap_replay',taps)


if __name__=='__main__':
    env=harness.make_env('random1')
    assert env.use_available_actions and harness.Action.INDEX_TO_ACTION[5]==INTERACT
    grid=tuple(''.join(r) for r in env.base_env.mdp.terrain_mtx)
    meta=metadata()
    humans(env,grid)
    simulation(env,grid)
    d=pd.DataFrame(windows)
    r=d.query("group=='R' and run=='coverage'")
    meta['mean_team_return']=meta.partner.map(r.groupby('actor').reward.mean())
    save('r_checkpoint_metadata',meta)
    save('windows',d)
    save('context_windows',exposures)
    save('interactions',events)
    files.update((SRC/'b_validation/compensation'/x for x in ['branches.csv','traces.jsonl.gz','manifest.json']))
    files.update([SRC/'research/coverage_summary/coverage_by_policy.csv',ZSC/'envs/overcooked/Overcooked_Env.py',
                  ZSC/'envs/overcooked/overcooked_ai_py/mdp/overcooked_mdp.py',ZSC/'scripts/extract_models/extract_bias_agents_models.py'])
    files.update(Path('experiments/s3').glob('**/*.py'))
    files.update(ZSC/'envs/overcooked/overcooked_ai_py/data/layouts'/f'{name}.layout' for name in ['random1','random3'])
    files.update([ZSC/'scripts/prep/gen_bias_agent_benchmark_yml.py',ZSC/'utils/bias_agent_vars.py',
                  ZSC/'scripts/overcooked/shell/train_bias_agents.sh'])
    files.update([Path('experiments/human_roles.py'),Path('experiments/harness.py')])
    save('input_sha256',[dict(path=p,sha256=sha256_file(p)) for p in sorted(files)])
    print('Windows',len(d),'INTERACT',len(events),'mask signatures checked',len(mask_checks))
