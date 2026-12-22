from common import H, D
from mechanics import held, opportunity, face, POTS, levels


def count(rows,e):
    stats = dict(reward=sum(r[5] for r in rows),
                 blocked=sum(r[2]!=r[3][1-e] for r in rows),
                 moves=sum(r[3][1-e]<4 for r in rows))
    for a in 'ABD':
        for role,i in [('P',1-e),('E',e)]:
            stats[role+a] = sum(r[4][i]==a for r in rows)
        stats['T'+a] = stats['P'+a]+stats['E'+a]
    return stats


def instances(rows,p):
    """First eligible opportunity per partner carry. Batch IDs start at zero."""
    batch = dict.fromkeys(POTS,0)
    seen = False
    for t,(s,m,q,x,v,w) in enumerate(rows):
        task = opportunity(s,p)
        if task and not seen:
            seen = True
            pos = face(s['players'][p])
            yield t,task,pos,batch[pos],levels(s)[POTS.index(pos)]
        for i,ev in enumerate(v):
            if ev=='B':
                batch[face(s['players'][i])] += 1
        if v[p]:
            seen = False


def outcome(rows,e,task,pos):
    """Until first target event follow the partner's starting item through drops."""
    assert len(rows)==H and opportunity(rows[0][0],1-e)==task
    assert face(rows[0][0]['players'][1-e])==pos
    p = 1-e
    owner = p
    drop = transfer = handoff = switch = retries = 0
    attempts = 0
    first = ''
    partner = ego = H+1
    for j,(s,m,q,x,v,w) in enumerate(rows,1):
        if q==5 and opportunity(s,p)==task and face(s['players'][p])==pos:
            attempts += 1
        for i,ev in enumerate(v):
            if not ev:
                continue
            location = face(s['players'][i])
            if ev=='put' and i==owner:
                owner = location
                drop |= int(i==p)
            elif ev=='take' and location==owner:
                owner = i
                transfer |= int(i==e)
            elif ev==task:
                if location==pos:
                    if i==p:
                        first,partner = 'partner',j
                    else:
                        first,ego = 'ego',j
                        handoff = int(owner==e)
                    break
                if owner==i:
                    switch |= int(i==p)
                    owner = None
        if first:
            break
    return dict(partner=int(partner<=H),ego=int(ego<=H),team=int(bool(first)),
                unresolved=int(not first),partner_time=partner,ego_time=ego,
                team_time=min(partner,ego),by_deadline=int(partner<=D),
                drop=drop,transfer=transfer,handoff=handoff,switch=switch,
                attempts=attempts,retries=max(0,attempts-1))


def acquisitions(rows,end,p):
    stats = {}
    for task,item in [('A','onion'),('B','dish')]:
        active = False
        n = direct = drops = 0
        for t,row in enumerate(rows):
            ev = row[4][p]
            if ev=='take':
                nxt = rows[t+1][0] if t+1<len(rows) else end
                active = held(nxt['players'][p])==item
                n += int(active)
            elif ev and active:
                assert ev in (task,'put')
                direct += int(ev==task)
                drops += int(ev=='put')
                active = False
        stats.update({task+'takes':n,task+'direct':direct,task+'drops':drops})
    return stats
