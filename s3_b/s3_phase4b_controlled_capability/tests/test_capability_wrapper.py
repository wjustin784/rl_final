from roll import *
def test_all():
    for item,k,objects in [('onion','A',[]),('dish','B',[dict(position=[3,0],state=['onion',3,20])])]:
        pl=dict(position=[3,1],orientation=[0,-1],held_object=dict(name=item))
        s=dict(players=[pl,pl],objects=objects)
        for a,pr in itertools.product(range(6),[[0,0],[1,0],[0,1],[1,1]]):
            b,t=execute(s,1,a,[1]*6,pr,.99)
            assert b==(4 if a==5 and pr['AB'.index(k)] else a)
        assert event(s,s,1)==''
    job=('test','fcp1','P0',[0,0],80007,0)
    r=episode(job)
    assert r==episode(job,True)
    env=environment()
    env.seed(80007);env.reset()
    for s,m,pr,a,k,u,events,reward in r[1]:
        assert orjson.loads(orjson.dumps(env.base_env.state.to_dict()))==s
        assert np.array_equal(env._get_available_actions(),m)
        info=env.step([[j] for j in a])[4]
        assert sum(info['sparse_r_by_agent'])==reward
    print('native identity and replay OK')
if __name__=='__main__':test_all()
def test_competition():
    env=environment()
    env.reset()
    mdp=env.base_env.mdp
    s=env.base_env.state.to_dict()
    for player,pos,ori in zip(s['players'],[[1,2],[3,2]],[[1,0],[-1,0]]):
        player.update(position=pos,orientation=ori,held_object=None)
    s['objects']=[dict(position=[2,2],name='onion',state=None)]
    state=type(env.base_env.state).from_dict(s)
    h,_=mdp.get_state_transition(state,['interact','interact'])
    assert [event(s,h.to_dict(),i) for i in range(2)]==['take','']
    for i in range(2):
        assert execute(s,i,5,[1]*6,[1,1],0)==(5,'')
    print('same counter collision OK')
if __name__=='__main__':test_competition()
