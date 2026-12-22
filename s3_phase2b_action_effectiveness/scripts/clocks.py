from shared import *
import gzip,orjson,sys
from itertools import groupby
for source in sys.argv[1:]:
    path,code=(Q,source) if source in ['H','J','R'] else (P,{'BC':'J','SP':'R'}[source])
    ids=set(metadata().index) if path==Q else set(pd.read_csv(M/'additional_partner_inventory.csv').policy_id)
    rows=[]
    with gzip.open(path/f'data/common_trajectories/{code}.jsonl.gz','rb') as f:
        for (ep,i),seq in groupby(map(orjson.loads,f),lambda r:(r['episode_id'],r['player_index'])):
            a=b=0;last=None
            for r in seq:
                if not r['focus'] or not r['analyzed'] or r['policy_id'] not in ids:continue
                a+=r['action']!=4;b+=r['action']==5;t=r['timestep']
                if r['invalid_interaction']:
                    if last:
                        h,j,k=last
                        rows.append(dict(policy_id=r['policy_id'],episode_id=ep,window=t//400,within=h//400==t//400,gap=t-h,active=a-j,interactions=b-k))
                    last=t,a,b
    save(D/f'clock_{source}.csv',rows)
    print(source,len(rows))
