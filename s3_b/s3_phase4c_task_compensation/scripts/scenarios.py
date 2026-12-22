"""Conservative route witnesses. No changes to evaluation policies."""
from collections import deque
from common import D, H
from mechanics import POTS, held, face, levels, event, opportunity

GRID = ('XXXPX','X   P','D X X','O   X','XOSXX')
DIR = ((0,-1),(0,1),(1,0),(-1,0))
SERVE = (2,4)


def add(pos,k):
    return tuple(x+y for x,y in zip(pos,DIR[k]))


def witness(s,e,task,dest):
    """Let partner move aside once, then wait. BFS over ego pose and cargo."""
    ego, partner = s['players'][e],s['players'][1-e]
    assert tuple(partner['position'])==(3,1)
    initial = tuple(ego['position'])
    item = held(ego)
    need = {'A':'onion','B':'dish','D':'soup'}[task]
    if need=='soup' and item!='soup':
        return
    occupied = {tuple(x['position']):x['name'] for x in s['objects']}
    queue = deque()
    seen = set()
    for leave in [1,3]:
        blocked = add((3,1),leave)
        if blocked!=initial:
            queue.append((initial,DIR.index(tuple(ego['orientation'])),item,blocked,leave,[4]))
    while queue:
        pos,o,cargo,blocked,leave,actions = queue.popleft()
        key = (pos,o,cargo,blocked)
        if key in seen or len(actions)>=D:
            continue
        seen.add(key)
        front = add(pos,o)
        tile = GRID[front[1]][front[0]]
        if cargo==need and front==dest:
            return [actions+[5],[leave]+[4]*len(actions)]
        if cargo is not None and cargo!=need and tile=='X' and front not in occupied:
            queue.append((pos,o,None,blocked,leave,actions+[5]))
        if cargo is None and (tile=={'onion':'O','dish':'D'}.get(need) or
                              (tile=='X' and occupied.get(front)==need)):
            queue.append((pos,o,need,blocked,leave,actions+[5]))
        for k in range(4):
            nxt = add(pos,k)
            if nxt==blocked:
                continue
            if GRID[nxt[1]][nxt[0]]!=' ':
                nxt = pos
            queue.append((nxt,k,cargo,blocked,leave,actions+[k]))


def eligible(s,e):
    p = 1-e
    task = opportunity(s,p)
    if not task or s['timestep']+H>400:
        return
    pot = face(s['players'][p])
    route = witness(s,e,task,pot)
    if not route:
        return
    other = POTS[1-POTS.index(pot)]
    level = levels(s)[POTS.index(other)]
    alternatives = [('D',SERVE)]
    if level!=3:
        alternatives.append(('B' if level==4 else 'A',other))
    for alt,dest in alternatives:
        alternative = witness(s,e,alt,dest)
        if alternative:
            return dict(task=task,pot=pot,level=levels(s)[POTS.index(pot)],route=route,
                        alternative=alternative,alt=alt,dest=dest)


def certify(env,s,e,task,dest,route):
    from experiments import harness
    base = env.base_env
    old = base.state
    base.state = type(old).from_dict(s)
    assert len(route[0])==len(route[1])<=D
    try:
        for joint in zip(*route[::1 if e==0 else -1]):
            mask = env._get_available_actions()
            assert all(mask[i][a] for i,a in enumerate(joint))
            before = base.state.to_dict()
            base.state,_ = base.mdp.get_state_transition(base.state,
                [harness.Action.INDEX_TO_ACTION[a] for a in joint])
        assert event(before,base.state.to_dict(),e)==task and face(before['players'][e])==tuple(dest)
    finally:
        base.state = old
