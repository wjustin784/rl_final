"""Independent transition audit and post hoc sensitivity to pot interactions."""
import csv, gzip, ast, json
from collections import Counter
import pandas as pd
from s3b import HH, D, REF, WIDTH
from s2_validate import atomic_csv


def target(player):
    x,y=player['position']
    dx,dy=player['orientation']
    return x+dx,y+dy


def held(player):
    return (player['held_object'] or {}).get('name','empty')


def pot_signature(state,tile):
    for obj in state['objects']:
        if tuple(obj['position'])==tile:
            return len(obj.get('_ingredients',[])),obj.get('cooking_tick',-1)
    return (0,-1)


def main():
    seg=pd.read_csv(REF/'segments.csv').query("role=='validation' and keep")
    trials=set(seg.trial_id)
    source={}
    with gzip.open(HH,'rt') as f:
        for r in csv.DictReader(f):
            if int(r['trial_id']) in trials:
                source[int(r['trial_id']),int(float(r['cur_gameloop']))]=r
    interactions=Counter()
    sub=[]
    for row in seg.itertuples():
        base=row.seg*WIDTH
        frames=[source[row.trial_id,t] for t in range(base,base+WIDTH+1)]
        grid=[l.replace('1',' ').replace('2',' ') for l in ast.literal_eval(frames[0]['layout'])]
        states=[json.loads(frame['state']) for frame in frames]
        for seat in (0,1):
            presses=[]
            for t,item in enumerate(frames[:-1]):
                actions=ast.literal_eval(item['joint_action'])
                if actions[seat]!='INTERACT':
                    continue
                p=states[t]['players'][seat]
                x,y=target(p)
                tile=grid[y][x]
                a=held(p)
                b=held(states[t+1]['players'][seat])
                good=(tile=='X' and (a=='empty')!=(b=='empty')) or (tile,a,b) in {
                    ('O','empty','onion'),('D','empty','dish'),('P','dish','soup'),
                    ('P','onion','empty'),('S','soup','empty')}
                assert good==(a!=b)
                presses.append((t,good,tile))
                if not good:
                    cause='unchanged'
                    if tile=='P':
                        pre,tick=pot_signature(states[t],(x,y))
                        post,tick2=pot_signature(states[t+1],(x,y))
                        other=(actions[1-seat]=='INTERACT' and target(states[t]['players'][1-seat])==(x,y))
                        if pre!=post or (pre==3 and tick<0 and tick2>=0):
                            assert other, (pre,tick,post,tick2)
                        cause='pot_'+str(pre)+'_ingredients'
                        if a=='dish' and pre==3 and 0<=tick<20:
                            cause='dish_waiting_for_cooking'
                    interactions[row.layout,tile if tile!=' ' else 'floor',a,cause]+=1
            for w in [5,10,20]:
                eligible=success=same=0
                for j,(t,good,tile) in enumerate(presses):
                    if good or t+w>=WIDTH:
                        continue
                    eligible+=1
                    if j+1<len(presses):
                        nxt,ok,terrain=presses[j+1]
                        success+=int(nxt-t<=w and ok)
                        same+=int(nxt-t<=w and ok and terrain==tile)
                sub.append(dict(layout=row.layout,window=w,eligible=eligible,success=success,same_terrain=same))
    c=pd.DataFrame([(*k,n) for k,n in interactions.items()],columns=['layout','terrain','held','context','count'])
    result=pd.DataFrame(sub).groupby(['layout','window'],as_index=False).sum()
    h=pd.read_csv(D/'human_local.csv')
    assert c['count'].sum()==h.invalid.sum()
    assert result.query('window==10').success.sum()==h.corrected.sum()
    atomic_csv(c,D/'human_context.csv')
    atomic_csv(result,D/'recovery_sensitivity.csv')
    print(c.groupby('context')['count'].sum().to_dict())


if __name__=='__main__':
    main()
