"""Unit fixtures for two native transition functions. No policies or episode data are changed."""
import sys,json
from pathlib import Path
P=Path('s3_phase2_existing_partners')
out=P/'manifests'
D=[(0,-1),(0,1),(1,0),(-1,0),(0,0),'interact']
# (positions, directions, inventory, right pot code, actions, time)
fixtures={
 'north':([(1,2),(3,1)],[3,0],[1,1],23,[0,2],0),
 'south':([(1,2),(3,1)],[3,0],[1,1],23,[1,2],0),
 'east':([(1,1),(3,1)],[0,0],[1,1],23,[2,2],0),
 'west':([(2,1),(3,1)],[0,0],[1,1],23,[3,2],0),
 'same_destination':([(1,1),(3,1)],[0,0],[1,1],23,[2,3],0),
 'swap':([(1,1),(2,1)],[0,0],[1,1],23,[2,3],0),
 'onion':([(1,3),(3,1)],[3,0],[1,1],23,[5,2],0),
 'plate':([(1,2),(3,1)],[3,0],[1,1],23,[5,2],0),
 'pot_first':([(3,1),(1,3)],[2,0],[3,1],23,[5,3],0),
 'pot_second':([(3,1),(1,3)],[2,0],[3,1],22,[5,3],0),
 'pot_third':([(3,1),(1,3)],[2,0],[3,1],21,[5,3],0),
 'plate_soup':([(3,1),(1,3)],[2,0],[5,1],0,[5,3],0),
 'delivery':([(2,3),(3,1)],[1,0],[9,1],23,[5,2],0),
 'counter_drop':([(1,2),(3,1)],[2,0],[3,1],23,[5,2],0),
 'end':([(1,2),(3,1)],[3,0],[1,1],23,[0,2],399),
}
def zsc():
    from experiments import harness
    from zsceval.envs.overcooked.overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
    env=harness.make_env('random1')
    mdp=env.base_env.mdp
    assert harness.Action.ALL_ACTIONS==D
    grid=[''.join(row) for row in mdp.terrain_mtx]
    info=dict(layout=grid,initial=env.base_env.state.to_dict(),obs=env.observation_space[0].shape,
              actions=D,mask=env.use_available_actions,shaping=mdp.reward_shaping_params,horizon=env.base_env.horizon)
    items={1:None,3:'onion',5:'dish',9:'soup'}
    def run(case):
        xy,dirs,inv,code,aa,t=case
        people=[]
        for pos,d,k in zip(xy,dirs,inv):
            cargo=None if k==1 else dict(position=pos,name=items[k],state=['onion',3,20] if k==9 else None)
            people.append(dict(position=pos,orientation=D[d],held_object=cargo))
        objects=[] if code==23 else [dict(position=[4,1],name='soup',state=['onion',min(3,23-code),max(0,20-code)])]
        state=OvercookedState.from_dict(dict(players=people,objects=objects,timestep=t,order_list=None))
        env.base_env.reset()
        env.base_env.state=state
        env.base_env.t=t
        mask=env._get_available_actions().tolist()
        st,r,done,_=env.base_env.step(tuple(D[i] for i in aa))
        o=st.objects.get((4,1))
        v=23 if not o else 23-o.state[1] if o.state[1]<3 else 20-o.state[2]
        return dict(pos=[p.position for p in st.players],dirs=[p.orientation for p in st.players],
                inv=[next(k for k,v in items.items() if v==(p.held_object.name if p.held_object else None)) for p in st.players],
                pot=v,center=int((2,2) in st.objects),sparse=r,done=bool(done),mask=mask)
    return info,run

def jax_env():
    import jax,jax.numpy as jnp
    from native_j import native,task
    from jaxmarl.environments.overcooked.common import make_overcooked_map,DIR_TO_VEC
    key=jax.random.PRNGKey(34957)
    _,s=native.reset(key)
    grid=[' ']*25
    for k,ch in [('wall','X'),('pot','P'),('plate_pile','D'),('onion_pile','O'),('goal','S')]:
        for j in native.layout[k+'_idx'].tolist():grid[j]=ch
    info=dict(layout=[''.join(grid[i:i+5]) for i in range(0,25,5)],random_reset=bool(native.random_reset),
              random_obj_state=bool(native.random_obj_state),shaping=dict(native.reward_shaping_params),
              actions=DIR_TO_VEC.tolist()+[(0,0),'interact'],horizon=native.max_steps)
    assert native.action_set.tolist()==[0,1,2,3,4,5]
    def pos(name):
        idx=native.layout[name+'_idx']
        return jnp.array([idx%5,idx//5],dtype=jnp.uint32).T
    step=jax.jit(native.step_env)
    def run(case):
        xy,dirs,inv,code,aa,t=case
        xy=jnp.array(xy,jnp.uint32); dirs=jnp.array(dirs)
        maze=make_overcooked_map(s.wall_map,s.goal_pos,xy,dirs,pos('plate_pile'),pos('onion_pile'),s.pot_pos,
             jnp.array([23,code]),jnp.array([]),jnp.array([]),jnp.array([]),pad_obs=True,num_agents=2,agent_view_size=native.agent_view_size)
        st=s.replace(agent_pos=xy,agent_dir=DIR_TO_VEC[dirs],agent_dir_idx=dirs,agent_inv=jnp.array(inv),maze_map=maze,time=t)
        _,after,_,done,infos=step(key,st,dict(agent_0=jnp.array(aa[0]),agent_1=jnp.array(aa[1])))
        pad=(maze.shape[0]-5)//2
        return dict(pos=after.agent_pos.tolist(),dirs=after.agent_dir.tolist(),inv=after.agent_inv.tolist(),
            pot=int(after.maze_map[pad+1,pad+4,2]),center=int(after.maze_map[pad+2,pad+2,0]==3),
            sparse=float(infos['base_reward'][0]),done=bool(done['__all__']),mask=[[1]*6]*2)
    return info,run

if __name__=='__main__':
    which=sys.argv[1]
    info,run=(zsc if which=='R' else jax_env)()
    # Follow the countdown with valid direction inputs in isolated fixtures.
    checks={k:run(v) for k,v in fixtures.items()}
    code=checks['pot_third']['pot']
    ticks=[code]
    while code>0 and len(ticks)<25:
        code=run(([(3,1),(1,3)],[2,3],[1,1],code,[0,1],len(ticks)))['pot']
        ticks.append(code)
    assert ticks[-1]==0 and checks['end']['done'] and checks['delivery']['sparse']==20
    (out/f'compat_{which}.json').write_text(json.dumps(dict(environment=info,cases=checks,countdown=ticks),indent=2))
    print(info,ticks)
