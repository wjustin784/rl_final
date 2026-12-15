"""S3B, observed action reliability on hh2019 and frozen R partners."""
import csv
import fcntl
import json
import multiprocessing as mp
import random
import zlib
from itertools import product
from pathlib import Path
from unittest.mock import patch

from s2_collect import LAYOUTS,METHODS,timestamp
from s2_refine import record,digest

ROOT=Path(__file__).resolve().parent
D=ROOT/'results/analysis/s3b_20261215'
D.mkdir(exist_ok=True)
REF=D.with_name('active_20261215')
HH=ROOT/'data/hh2019.csv.gz'
ARMS=('R','Unmask','S3B')
RATE=.01
RULES=('onion','floor','service')
KEY=['layout','member','ego','ego_seed','position','arm']
WIDTH=400
WINDOW=10


def opportunity(tile,obj):
    if tile=='O' and obj=='onion':
        return 'onion'
    if tile==' ':
        return 'floor'
    if tile=='S' and obj!='soup':
        return 'service'
    return ''


def summarize(trace):
    """Match each actual interaction with its actor's next inventory state."""
    assert len(trace)==WIDTH
    ret=dict(steps=WIDTH,interacts=0,invalid=0,eligible=0,corrected=0,
             accessible=0,slips=0,bad_slips=0,valid_slips=0,non_interact_changes=0)
    for tile in 'ODSXP ':
        name='floor' if tile==' ' else tile
        ret['i_'+name]=ret['bad_'+name]=0
    for rule in RULES:
        for k in ['opps','errors','repeat_opps','repeat_errors','attempts']:
            ret[rule+'_'+k]=0
    cases=[]
    last=None
    for t,(tile,obj,new,interact,slip) in enumerate(trace):
        kind=opportunity(tile,obj)
        if kind and last!=kind:
            cases.append([kind,False])
        last=kind
        if not interact:
            ret['non_interact_changes']+=int(new!=obj)
            continue
        name='floor' if tile==' ' else tile
        ret['interacts']+=1
        ret['i_'+name]+=1
        ret['slips']+=int(slip)
        invalid=(obj==new)
        ret['invalid']+=int(invalid)
        ret['bad_'+name]+=int(invalid)
        if slip:
            ret['bad_slips' if invalid else 'valid_slips']+=1
        if kind:
            assert invalid
            ret[kind+'_attempts']+=1
            cases[-1][1]=True
        if invalid and t+WINDOW<WIDTH:
            ret['eligible']+=1
            for nxt in trace[t+1:t+1+WINDOW]:
                if nxt[3]:
                    ret['corrected']+=int(nxt[1]!=nxt[2])
                    break
    seen=set()
    for kind,bad in cases:
        ret[kind+'_opps']+=1
        ret[kind+'_errors']+=int(bad)
        if kind in seen:
            ret[kind+'_repeat_opps']+=1
            ret[kind+'_repeat_errors']+=int(bad)
        if bad:
            seen.add(kind)
    del ret['accessible']
    assert ret['invalid']<=ret['interacts'] and ret['slips']==ret['bad_slips']+ret['valid_slips']
    return ret


def play(job):
    import harness
    from pools import ego_spec,reference_pool
    from human_likeness import seg_metrics
    l,member,m,z,pos,arm,rng=job
    idx=1-pos
    actions=harness.Action
    button=actions.ACTION_TO_INDEX[actions.INTERACT]
    stream=random.Random(zlib.crc32(f'key-slip/{rng}'.encode()))
    original=harness.make_env
    samples=[]
    def create(*args,**kwargs):
        env=original(*args,**kwargs)
        assert env.agent_idx==0 and env.use_available_actions
        get_mask=env._get_available_actions
        def mask():
            x=get_mask()
            if arm=='Unmask':
                x[idx,button]=1
            return x
        env._get_available_actions=mask
        step=env.base_env.step
        def log(joint):
            p=env.base_env.state.players[idx]
            at=harness.Action.move_in_direction(p.position,p.orientation)
            tile=env.base_env.mdp.get_terrain_type_at_pos(at)
            held=p.get_object().name if p.has_object() else ''
            replaced=arm=='S3B' and stream.random()<RATE and joint[idx]!=actions.INTERACT
            if replaced:
                joint=list(joint)
                joint[idx]=actions.INTERACT
                joint=tuple(joint)
            result=step(joint)
            after=result[0].players[idx]
            obj=after.get_object().name if after.has_object() else ''
            samples.append((tile,held,obj,joint[idx]==actions.INTERACT,replaced))
            return result
        env.base_env.step=log
        return env
    with patch.object(harness,'make_env',create):
        row,=harness.run_pair(l,ego_spec(l,m,z),reference_pool(l)[member],pos,1,
                              seed=rng,log=True,paired_seed=True)
    counts=summarize(samples)
    assert counts['non_interact_changes']==0 and counts['interacts']==row['acts_partner'].count('i')
    assert all((a=='i')==point[3] for a,point in zip(row['acts_partner'],samples))
    assert counts['i_S']-counts['bad_S']==row['partner_delivery']
    ev=json.loads(row['events'])
    acts=[None]+[[[0,0] if x=='s' else 'interact' if x=='i' else [1,0] for x in ab]
                 for ab in zip(row['acts_ego'],row['acts_partner'])]
    met=seg_metrics(ev,acts,1,401,1)
    if arm!='S3B':
        assert not counts['slips']
    if arm=='R':
        assert not any(counts[k+'_attempts'] for k in RULES)
    return dict(zip(KEY,job[:6]),seed=rng,checkpoint=member.split('_')[-1],**counts,
                soups=row['reward']/20,SR=met['SR'],SI=met['SI'],idle=met['idle'],finished_at=timestamp())


def plan(stage):
    from pools import reference_pool
    for l in LAYOUTS:
        members=sorted(reference_pool(l))
        assert len(members)==20
        cells=product(members,METHODS,(3,4),(0,1)) if stage=='validation' else [(members[0],'sp',1,0),(members[1],'fcp',2,1)]
        for member,m,z,pos in cells:
            rng=zlib.crc32(f's3b-v1/{stage}/{l}/{member}/{m}/{z}/{pos}'.encode())
            for a in ARMS:
                yield l,member,m,z,pos,a,rng


def run(stage,items,workers):
    dest=D/f'{stage}.csv'
    keys={tuple(map(str,x[:6])):x[-1] for x in items}
    def checked():
        seen=set()
        if dest.exists():
            with dest.open() as f:
                for row in csv.DictReader(f):
                    k=tuple(row[a] for a in KEY)
                    assert k not in seen and keys[k]==int(row['seed']) and row['finished_at']
                    seen.add(k)
        return seen
    done=checked()
    todo=[x for x in items if tuple(map(str,x[:6])) not in done]
    if todo:
        with dest.open('a',newline='') as f,mp.get_context('spawn').Pool(workers) as pool:
            writer=None
            for n,row in enumerate(pool.imap_unordered(play,todo,chunksize=2),len(done)+1):
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                    if not f.tell():
                        writer.writeheader()
                writer.writerow(row)
                f.flush()
                if n%300==0 or n==len(items):
                    print(timestamp(),stage,n,'/',len(items))
    assert checked()==set(keys)
    return dest


def main():
    paths=[HH,REF/'segments.csv',REF/'split.csv',ROOT/'s3b.py',ROOT/'harness.py',ROOT/'pools.py']
    record(D/'protocol.json',dict(
        primary='Invalid recorded INTERACT / all recorded INTERACT. Successful item exchange means actor inventory changes at the transition. No reconstructed or virtual interactions.',
        human='hh2019 validation only, disjoint filtered 400-step windows. Calibration, S5 train and S5 test not used for selection or evaluation.',
        arms=list(ARMS),rate=RATE,
        intervention='Fixed stress test. At each step a separate Bernoulli(0.01) draw replaces the R partner action with an actual INTERACT before transition. A planned INTERACT stays unchanged. No fit to human rates.',
        ablation='Unmask only INTERACT for the R partner. Keep all other action masks intact. No slips.',
        controls='Frozen R mid/final checkpoints. Six partner-validation ego methods, both seats, seeds 3-4. No ego ranking.',
        exploratory='Recovery proxy: next INTERACT succeeds within 10 steps, among invalid presses with 10 steps remaining. Rule opportunities: contiguous exposures to each defined condition. Repeat: subsequent opportunities in same seat and window after first observed error. No inference about intent.',
        rules=['holding onion facing onion dispenser','facing walkable floor','facing service without soup'],
        bootstrap='5000 cluster draws, by human pair across layouts, paired AI arms and both checkpoints by layout and bias family. Fixed ego panel.',
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}))
    pilot=list(plan('pilot'))
    jobs=list(plan('validation'))
    assert len(pilot)==18 and len(jobs)==4320 and len({j[-1] for j in jobs})==1440
    assert {j[-1] for j in jobs}.isdisjoint(j[-1] for j in pilot)
    run('pilot',pilot,4)
    print(timestamp(),'Pilot passed')
    path=run('validation',jobs,24)
    record(D/'result.json',dict(sha256=digest(path),n=len(jobs)))


if __name__=='__main__':
    with (D/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
