"""Enrich existing labels. Never simulate actions, or cross episode boundaries."""
from shared import *
import gzip,orjson,sys,csv
from collections import defaultdict,Counter
from itertools import groupby
from bisect import bisect_right
GRID=['XXXPX','X   P','D X X','O   X','XOSXX']
actnames=['north','south','east','west','stay','interact']
def station(s,i):
    p=s['players'][i];d=tuple(p['orientation']);point=tuple(v+w for v,w in zip(p['position'],d));x,y=point
    tile=GRID[y][x].replace(' ','floor')
    held=(p['held_object'] or {}).get('name','empty')
    other=tuple(s['players'][1-i]['position'])==point
    ob=next((a for a in s['objects'] if tuple(a['position'])==point),None)
    obj='occupied' if other else ob['name'] if ob else 'empty'
    clock=None
    if tile=='P' and ob:
        _,load,clock=ob['state']
        obj='ready' if clock>=20 else 'cooking' if load==3 else 'load'+str(load)
    return (held,d,point,tile,obj),clock
def measures(seq,counts=None):
    n=len(seq);i=seq[0]['player_index']
    sig=[];clocks=[];hits=[];active=[];valid=[];invalid=[];kinds=[];actions=[]
    for j,r in enumerate(seq):
        s,clock=station(r['state_before'],i)
        sig.append(s);clocks.append(clock)
        act=r['action'];actions.append(act);kind=r['invalid_interaction_type'];kinds.append(kind)
        if act==5:hits.append(j)
        if act!=4:active.append(j)
        if kind:invalid.append(j)
        if r['effective_interaction']:valid.append(j)
        if counts is not None:
            code=(r['policy_id'],s[0],s[3],s[4],r['zsc_interact_allowed'])
            z=counts[code];z[0]+=1;z[1]+=act==5;z[2]+=bool(kind);z[3]+=act!=4
    if not invalid:return
    last,clock=station(seq[-1]['state_after'],i)
    sig.append(last);clocks.append(clock)
    changes=[]
    for j,r in enumerate(seq):
        before,after=r['state_before'],r['state_after']
        u,v=sig[j:j+2]
        own=before['players'][i]['position']!=after['players'][i]['position'] or u[:2]!=v[:2]
        # Hold the original target fixed when separating exogenous changes from a turn.
        pos=u[2];person=after['players'][1-i]
        obj=next((o for o in after['objects'] if tuple(o['position'])==pos),None)
        mate=(tuple(person['position'])==pos)!=(u[4]=='occupied')
        mate_item=lambda s:(s['players'][1-i]['held_object'] or {}).get('name','empty')
        teammate=before['players'][1-i]
        mate_target=tuple(a+b for a,b in zip(teammate['position'],teammate['orientation']))
        mate=mate or (mate_target==pos and mate_item(before)!=mate_item(after))
        natural=u[4]=='cooking' and obj is not None and obj['state'][2]>clocks[j]
        changes.append((own,mate,natural))
    retry=np.zeros(n,dtype=int)
    for j in reversed(invalid):
        retry[j]=1+(retry[j+1] if j+1<n and kinds[j+1]==kinds[j] and sig[j+1]==sig[j] else 0)
    for j in invalid:
        r=seq[j];s=sig[j];a=bisect_right(hits,j);b=bisect_right(active,j);c=bisect_right(valid,j)
        vi=valid[c] if c<len(valid) else None
        ni=hits[a] if a<len(hits) else None
        non=active[b:]
        same=lambda h:sig[h]==s and kinds[h]==kinds[j]
        row={k:r.get(k) for k in ('source','policy_id','partner_id','episode_id','seed','episode_index','player_index','timestep')}
        row.update(held=s[0],direction=s[1],target=s[2],tile=s[3],object_state=s[4],clock=clocks[j],signature=str(s),
           kind=kinds[j],zsc_allowed=r['zsc_interact_allowed'],native_mask=r.get('available_action_mask'),
           next_action=actnames[actions[j+1]] if j+1<n else None,
           next_interact_delay=ni-j if ni is not None else None,next_interact_kind=seq[ni]['interaction_outcome'] if ni is not None else None,
           repeat=int(same(ni)) if ni is not None else None,repeat_censored=ni is None,
           retry_length=int(retry[j]),retry_censored=bool(j+retry[j]==n),
           run_start=not (j and kinds[j-1]==kinds[j] and sig[j]==sig[j-1]),
           delay=vi-j if vi is not None else None,valid_censored=vi is None,followup=n-j-1,
           delay_nonstay=bisect_right(active,vi)-b if vi is not None else None,
           valid_same_target=int(sig[vi][2]==s[2]) if vi is not None else None,
           next_valid_event=seq[vi]['task_event'] if vi is not None else None,
           teammate_at_event=int(changes[j][1]),natural_at_event=int(changes[j][2]))
        for unit,idx,windows in [('step',range(j+1,n),[1,3,5,10]),('interaction',hits[a:a+3],[1,3]),('active',non[:10],[1,3,5,10])]:
            for k in windows:
                w=idx[:k];suf=f'{unit}{k}'
                row['available_'+suf]=len(w)
                row['valid_'+suf]=1 if vi in w else 0 if len(w)==k else None
                row['repeat_'+suf]=1 if any(same(h) for h in w) else 0 if len(w)==k else None
                if unit=='step':
                    for col,key in enumerate(['self','teammate','natural']):
                        row[key+'_'+str(k)]=1 if any(changes[h][col] for h in w) else 0 if len(w)==k else None
                    row['stay_'+str(k)]=sum(actions[h]==4 for h in w)
        row['first_change']='none' if n-j>10 else 'censored'
        for h in range(j+1,min(n,j+11)):
            if any(changes[h]):
                row['first_change']='+'.join(m for m,v in zip(['self','teammate','natural'],changes[h]) if v)
                break
        yield row
def extract(src,path,keep):
    counts=defaultdict(lambda:[0,0,0,0])
    with gzip.open(path,'rb') as f,open(D/f'events_{src}.csv','w') as out:
        writer=None
        for key,g in groupby(map(orjson.loads,f),lambda v:(v['episode_id'],v['player_index'])):
            seq=[r for r in g if r['focus'] and r['analyzed'] and r['policy_id'] in keep]
            if not seq:continue
            assert all(v['timestep']==k for k,v in enumerate(seq))
            for row in measures(seq,counts):
                if writer is None:
                    writer=csv.DictWriter(out,fieldnames=list(row));writer.writeheader()
                writer.writerow(row)
    save(D/f'contexts_{src}.csv',[dict(zip(['policy_id','held','tile','object_state','zsc_allowed','steps','hits','invalid','active'],k+tuple(v))) for k,v in counts.items()])
    print(src,'verified steps',sum(x[0] for x in counts.values()),'V',sum(x[2] for x in counts.values()))
if __name__=='__main__':
    for src in sys.argv[1:]:
        extract(src,Q/f'data/common_trajectories/{src}.jsonl.gz',set(metadata().index))
