"""Replay the original R cells and attribute inventory-preserving pot actions."""
from collections import Counter
import multiprocessing as mp
from unittest.mock import patch
import csv

from s3b import D, KEY, record, timestamp


def replay(row):
    import harness
    from pools import ego_spec,reference_pool
    idx=1-int(row['position'])
    out=Counter()
    create=harness.make_env
    def make(*args,**kwargs):
        env=create(*args,**kwargs)
        step=env.base_env.step
        def hook(actions):
            if actions[idx]!=harness.Action.INTERACT:
                return step(actions)
            out['interacts']+=1
            before=env.base_env.state
            player=before.players[idx]
            obj=player.get_object().name if player.has_object() else 'empty'
            loc=harness.Action.move_in_direction(player.position,player.orientation)
            tile=env.base_env.mdp.get_terrain_type_at_pos(loc)
            result=step(actions)
            after=result[0].players[idx]
            now=after.get_object().name if after.has_object() else 'empty'
            if obj==now:
                out['invalid']+=1
                if tile=='P':
                    out['bad_P']+=1
                    if before.has_object(loc):
                        _,n,tick=before.get_object(loc).state
                        status='partial' if n<3 else ('ready' if tick>=env.base_env.mdp.soup_cooking_time else 'cooking')
                    else:
                        status='empty'
                    out[obj+'_'+status]+=1
                    other=before.players[1-idx]
                    if actions[1-idx]==harness.Action.INTERACT and harness.Action.move_in_direction(other.position,other.orientation)==loc:
                        out['same_pot_both']+=1
            return result
        env.base_env.step=hook
        return env
    l=row['layout']
    with patch.object(harness,'make_env',make):
        game,=harness.run_pair(l,ego_spec(l,row['ego'],int(row['ego_seed'])),reference_pool(l)[row['member']],1-idx,1,
                               seed=int(row['seed']),paired_seed=True)
    assert game['reward']==20*float(row['soups'])
    assert all(out[key]==int(row[key]) for key in ['interacts','invalid','bad_P'])
    return l,out


if __name__=='__main__':
    with (D/'validation.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['arm']=='R']
    assert len(rows)==1440
    counts=Counter()
    with mp.get_context('spawn').Pool(24) as pool:
        for i,(layout,x) in enumerate(pool.imap_unordered(replay,rows,chunksize=3),1):
            counts.update(x)
            if i%360==0:
                print(timestamp(),'replay',i)
    assert counts['bad_P']==10326
    print(record(D/'replay.json',dict(n=len(rows),**counts)))
