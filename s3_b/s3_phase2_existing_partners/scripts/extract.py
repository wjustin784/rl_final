"""Export physical transitions for both seats, summarize only target players."""
import gzip,sys,json,math
from pathlib import Path
from types import SimpleNamespace
from collections import Counter,defaultdict,deque
from functools import lru_cache
import numpy as np
import pandas as pd
import orjson
from experiments.s3.human import read_trials,DEFAULT_SOURCE,action_pair
from experiments.s3.research.observations import human_frames
from experiments.s3.research.routes import route
from experiments.s3.metrics import target,held,terrain,object_map,offset,INTERACT,STAY
from s3_b_reanalysis.scripts.extract import context,legacy
P=Path('s3_phase2_existing_partners')
RAW=P/'data/raw'
RES=P/'results'
GRID=('XXXPX','X   P','D X X','O   X','XOSXX')
A=((0,-1),(0,1),(1,0),(-1,0),STAY,INTERACT)
VER={'H':'Carroll2019','R':'f940869afc42b688332a385892d8dbb57a190f95','J':'87a9e44b9b4c24167905b462f7bf0e3fc554346b'}
ENV={'H':'hh2019','R':'ZSC-old','J':'JaxAHT-overcooked-v1'}
TASK={'onion':'onion','dish':'plate','soup':'soup'}
TARGET={'onion':'P','dish':'P','soup':'S'}
ORIGIN={'onion':'O','dish':'D','soup':'P'}
EVENT={(None,'onion','O'):'pickup_onion',(None,'dish','D'):'pickup_plate',('dish','soup','P'):'soup_pickup',
       ('onion',None,'P'):'placement',('soup',None,'S'):'delivery'}
def human():
    src=read_trials(DEFAULT_SOURCE).query("layout_name=='coordination_ring'")
    for n,(trial,d) in enumerate(src.groupby('trial_id')):
        grid,frames=human_frames(d)
        assert grid==GRID
        states=[legacy(f.state) for f in frames]+[legacy(frames[-1].next_state)]
        for t,s in enumerate(states):s['timestep']=t
        yield f'H{n:02}',None,[f'H{n:02}{x}' for x in 'ab'],[0,1],states,[f.actions for f in frames],d.reward.iloc[:-1].tolist(),None,f'trial={trial}'

def r_games():
    for path in [Path('experiments/s3/results/research/coverage'),RAW/'r_pilot',RAW/'r_expansion']:
        df=pd.read_csv(path/'episodes.csv').query('group=="R"')
        for trace,sub in df.groupby('trace'):
            with gzip.open(path/trace,'rb') as f:
                for row in sub.sort_values('seed').itertuples():
                    raw=[orjson.loads(next(f)) for _ in range(400)]
                    assert all(x['seed']==row.seed for x in raw)
                    players=[row.partner]*2
                    players[row.seat]=row.ego
                    eid=f'R_{row.partner}_{row.ego}_{row.seat}_{row.seed}'
                    yield eid,row.seed,players,[1-row.seat],[x['state'] for x in raw]+[raw[-1]['next_state']],[
                         action_pair(x['executed_joint_action']) for x in raw],[x['sparse_reward'] for x in raw],None,str(path/trace)
                assert not f.read()

def obj(i,p):
    if i==1:return None
    return dict(position=p,name={3:'onion',5:'dish',9:'soup'}[i],state=['onion',3,20] if i==9 else None)

def decode(pos,direction,inv,maze,t):
    players=[dict(position=p,orientation=d,held_object=obj(item,p)) for p,d,item in zip(pos,direction,inv)]
    objects=[]
    for y,x in ((0,3),(1,4)):
        assert maze[y][x][0]==8
        code=maze[y][x][2]
        if code<23:objects.append(dict(position=[x,y],name='soup',state=['onion',min(3,23-code),max(0,20-code)]))
    for y,x in COUNTERS:
        v=maze[y][x][0]
        if v in (3,5,9):objects.append(obj(v,[x,y]))
        else:assert v in (1,2)
    return dict(players=players,objects=objects,order_list=None,timestep=t)
COUNTERS=[(y,x) for y,row in enumerate(GRID) for x,ch in enumerate(row) if ch=='X']

def j_games():
    paths=sorted((RAW/'j').glob('*.npz'))
    assert len(paths)==36
    for path in paths:
        partner,anchor=path.stem.split('__')
        with np.load(path) as z:
            a={k:z[k] for k in z.files}
        pad=(a['maze'].shape[2]-5)//2
        assert a['mask'].all()
        for n in range(64):
            arrays=[a[k][n].tolist() for k in ('pos','dir','inv')]+[a['maze'][n,:,pad:pad+5,pad:pad+5].tolist()]
            states=[decode(*x,t) for t,x in enumerate(zip(*arrays))]
            acts=[tuple(A[v] for v in q) for q in a['actions'][n].tolist()]
            yield f'J_{partner}_{anchor}_{n:02}',34957,[anchor,partner],[1],states,acts,a['sparse'][n,:,0].tolist(),n,str(path)

@lru_cache(None)
def shortest(pos,ori,dest):
    # Static target-adjacent distance and oriented action lower bound including final interact.
    q=deque([(pos,0)]);seen={pos}
    while q:
        here,d=q.popleft()
        if dest in [offset(here,v) for v in A[:4]]:
            return d,route(GRID,dict(position=pos,orientation=ori),(dest,))[0]
        for v in A[:4]:
            nxt=offset(here,v)
            if terrain(GRID,nxt)==' ' and nxt not in seen:
                seen.add(nxt);q.append((nxt,d+1))
    raise AssertionError(dest)

def mask(p,ok):
    return [int(tuple(p['orientation'])!=v or terrain(GRID,offset(p['position'],v))==' ') for v in A[:4]]+[1,int(ok)]

def process(src):
    episodes=[];tasks=[];errors=[];opps=[];runs=[];starts=[]
    rawbase=P/'data/common_trajectories'
    with gzip.GzipFile(str(rawbase/(src+'.jsonl.gz')),'wb',compresslevel=2,mtime=0) as stream:
        for index,(eid,seed,names,targets,states,acts,rewards,key,origin) in enumerate({'H':human,'R':r_games,'J':j_games}[src]()):
            if index%250==0:print(src,index,flush=True)
            total=len(acts); limit=total//400*400
            starts.append(dict(source=src,episode_id=eid,seed=seed,episode_index=key,origin=origin,steps=total,
                               analyzed=limit,initial=orjson.dumps(states[0]).decode(),sparse=sum(rewards)))
            assert len(states)==total+1
            for i,name in enumerate(names):
                focus=i in targets
                anchor=names[1-i]
                unit=dict(source=src,policy_id=name,partner_id=anchor,episode_id=eid,seed=seed,episode_index=key,player_index=i)
                common=unit|dict(environment_id=ENV[src],environment_version=VER[src],layout='coordination_ring',
                                 player_id=name,focus=focus,mask_origin=('human_unlogged' if src=='H' else
                                    'native_all' if src=='J' else 'script_no_mask' if name=='script' else 'reconstructed'))
                c=Counter(dict(steps=limit,interactions=0,invalid=0,strict=0,stay=0,blocked=0,collision=0,
                          moved=0,waiting=0,contested=0,unresolved=0,allowed_invalid=0,allowed_hits=0,
                          forbidden=0,active=0,allowed_active=0,deliveries=0,wall_turn=0))
                strata=defaultdict(lambda:Counter(dict(steps=0,active=0,hits=0,invalid=0)))
                pending=None;last=None;length=0
                def begin(item,t,where,s):
                    pl=s['players'][i]
                    return unit|dict(task=TASK[item],start=t,origin=where,acquired=where!='initial',
                           start_xy=tuple(pl['position']),start_dir=tuple(pl['orientation']),
                           start_pots=tuple(sorted([o['state'][1] for o in s['objects'] if o['name']=='soup' and terrain(GRID,o['position'])=='P'])),
                           distance=0,invalid_steps=0,stays=0,blocked=0,active_steps=0)
                if held(states[0]['players'][i]):
                    pending=begin(held(states[0]['players'][i]),-1,'initial',states[0])
                for t,(joint,reward) in enumerate(zip(acts,rewards)):
                    s,nxt=states[t:t+2]
                    a=joint[i];p=s['players'][i];q=nxt['players'][i]
                    item=held(p);after=held(q);pos=tuple(p['position']);ori=tuple(p['orientation'])
                    dest=target(p);tile=terrain(GRID,dest)
                    ctx,allowed=context(GRID,SimpleNamespace(state=s),i)
                    av=None if src=='H' or name=='script' else ([1]*6 if src=='J' else mask(p,allowed))
                    if av is not None:assert av[A.index(a)]==1,(eid,i,t,a,av)
                    hit=a==INTERACT;changed=item!=after
                    assert not changed or hit,(eid,t)
                    same=hit and joint[1-i]==INTERACT and target(s['players'][1-i])==dest
                    kind=('none' if not hit else 'effective' if changed else 'contested' if same else
                          'unresolved' if ctx=='compatible' else ctx)
                    invalid=kind not in ('none','effective','contested','unresolved','cooking_wait')
                    event=EVENT.get((item,after,tile))
                    if changed and tile=='X':event='counter_pickup' if after else 'counter_drop'
                    assert not changed or event
                    move=tuple(q['position'])!=pos
                    blocked=a in A[:4] and not move
                    collision=blocked and terrain(GRID,offset(pos,a))==' '
                    scope=t<limit
                    stream.write(orjson.dumps(common|dict(timestep=t,analyzed=scope,state_before=s,state_after=nxt,
                      position_before=pos,position_after=q['position'],orientation_before=ori,orientation_after=q['orientation'],
                      held_object_before=item,held_object_after=after,action=A.index(a),joint_action=[A.index(v) for v in joint],
                      available_action_mask=av,zsc_interact_allowed=allowed,sparse_reward=reward,effective_interaction=changed,
                      invalid_interaction=invalid,invalid_interaction_type=kind if invalid else None,
                      interaction_outcome=kind,blocked_movement=blocked,player_collision=collision,stay=a==STAY,task_event=event),
                      option=orjson.OPT_APPEND_NEWLINE))
                    if not scope or not focus:continue
                    c.update(interactions=hit,invalid=invalid,strict=invalid and ctx not in ('empty_counter','occupied_counter','dish_incomplete_pot','full_pot'),
                             stay=a==STAY,blocked=blocked,collision=collision,moved=move,active=a!=STAY,
                             waiting=kind=='cooking_wait',contested=kind=='contested',unresolved=kind=='unresolved',
                             allowed_invalid=allowed and invalid,allowed_hits=allowed and hit,forbidden=not allowed,
                             allowed_active=allowed and a!=STAY,deliveries=event=='delivery',wall_turn=blocked and not collision and ori!=a)
                    strata[(ctx,tile,item or 'empty',allowed)].update(steps=1,active=a!=STAY,hits=hit,invalid=invalid)
                    if invalid:
                        gap=t-last if last is not None else None
                        length+=1
                        errors.append(unit|dict(timestep=t,kind=kind,held=item or 'empty',tile=tile,context=ctx,
                              zsc_allowed=allowed,gap=gap,run_position=length))
                        last=t
                    if length and (not invalid or t==limit-1):
                        runs.append(unit|dict(first=last-length+1,length=length,right_edge=last==limit-1))
                        length=0
                    if pending:
                        pending['distance']+=move
                        pending['stays']+=a==STAY
                        pending['blocked']+=blocked
                        pending['invalid_steps']+=invalid
                        pending['active_steps']+=a!=STAY
                        if changed or t==limit-1:
                            end='complete' if changed and tile==TARGET[item] else 'counter_exit' if changed else 'right_censored'
                            pending.update(end=end,stop=t,duration=t-pending['start'],dest=dest if changed else None)
                            if end=='complete':
                                walk,lower=shortest(pending['start_xy'],pending['start_dir'],dest)
                                assert pending['distance']>=walk and pending['duration']>=lower,(eid,pending,walk,lower)
                                pending.update(shortest=walk,action_bound=lower,excess=pending['duration']-lower,
                                    path_efficiency=walk/pending['distance'] if pending['distance'] else None,
                                    speed_efficiency=lower/pending['duration'])
                            tasks.append(pending)
                            pending=None
                    if changed and after:
                        pending=begin(after,t,tile,nxt)
                        if t==limit-1:
                            tasks.append(pending|dict(end='right_censored',stop=t,duration=0,dest=None))
                            pending=None
                if focus:
                    assert not pending and not c['unresolved'],(eid,c)
                    episodes.append(unit|dict(c)|dict(team_sparse=sum(rewards[:limit])))
                    for (ctx,tile,item,ok),vals in strata.items():
                        opps.append(unit|dict(context=ctx,tile=tile,item=item,zsc_allowed=ok,**vals))
    for label,data in [('episodes',episodes),('tasks',tasks),('events',errors),('opportunities',opps),('runs',runs),('sources',starts)]:
        pd.DataFrame(data).to_csv(RAW/f'{src}_{label}.csv',index=False)
    print(src,len(episodes),len(tasks),len(errors),flush=True)

if __name__=='__main__':
    for src in sys.argv[1:]:process(src)
