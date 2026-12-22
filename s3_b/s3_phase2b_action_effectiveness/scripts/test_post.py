from analyze_post_invalid import *
def state(d=(0,-1),held='onion',clock=2,mate='dish'):
    def player(p,d,h):return dict(position=p,orientation=d,held_object={'name':h} if h else None)
    return dict(players=[player((3,1),d,held),player((2,1),(1,0),mate)],objects=[dict(name='soup',position=(3,0),state=['onion',3,clock])] if clock is not None else [])
def example(states,labels):
    return list(measures([dict(state_before=a,state_after=b,player_index=0,action=act,invalid_interaction_type='full_pot' if act==5 and not ok else None,effective_interaction=ok,interaction_outcome='effective' if ok else 'other',task_event='',zsc_interact_allowed=True) for a,b,(act,ok) in zip(states,states[1:],labels)]))[0]
v=(5,False);idle=(4,False)
s=state();rot=state((1,0))
assert example([s,s,s,s],[v,v,idle])['retry_length']==2
assert example([s,s,rot],[v,(2,False)])['first_change']=='self'
assert example([s,s,state(held=None)],[v,(5,True)])['valid_step1']==1
assert example([s,s,state(clock=3)],[v,idle])['first_change']=='natural'
# Fixture for a shared counter, each agent faces its opposite side.
def counter(item):
    a=state(mate=item);a['players'][0].update(position=(1,2),orientation=(1,0))
    a['players'][1].update(position=(3,2),orientation=(-1,0))
    a['objects']=[] if item else [dict(name='dish',position=(2,2))]
    return a
c=counter(None)
assert example([c,c,counter('dish')],[v,idle])['first_change']=='teammate'
assert example([s,s],[v])['valid_step10'] is None
print('six isolated detector fixtures passed')
# Re-read sampled physical transitions independently of the window code.
a=pd.read_csv(B2/'spot_checks.csv')
for src,x in a.groupby('source'):
    targets={(eid,i):z for (eid,i),z in x.groupby(['episode_id','player_index'])}
    with gzip.open(Q/f'data/common_trajectories/{src}.jsonl.gz','rb') as f:
        for key,seq in groupby(map(orjson.loads,f),lambda r:(r['episode_id'],r['player_index'])):
            if key not in targets:continue
            frames=[r for r in seq if r['analyzed']]
            for r in targets.pop(key).itertuples():
                t=r.timestep;assert frames[t]['action']==5 and frames[t]['invalid_interaction_type']==r.kind
                tail=frames[t+1:]
                n=next((k for k,u in enumerate(tail,1) if u['effective_interaction']),None)
                assert n==r.delay or n is None and pd.isna(r.delay)
                hit=next((u for u in tail if u['action']==5),None)
                assert pd.isna(r.repeat) if hit is None else r.repeat==(hit['invalid_interaction_type']==r.kind and station(hit['state_before'],key[1])[0]==station(frames[t]['state_before'],key[1])[0])
            if not targets:break
    assert not targets
    print(src,len(x),'verified')
