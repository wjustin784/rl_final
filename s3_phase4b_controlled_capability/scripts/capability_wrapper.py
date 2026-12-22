POTS=((3,0),(4,1))
def held(p):return (p['held_object'] or {}).get('name')
def face(p):return tuple(x+y for x,y in zip(p['position'],p['orientation']))
def levels(s):
    objects={tuple(x['position']):x['state'] for x in s['objects'] if tuple(x['position']) in POTS}
    return tuple(0 if k not in objects else 4 if objects[k][2]>=20 else objects[k][1] for k in POTS)
def opportunity(s,i):
    p=s['players'][i]
    pos=face(p)
    if pos in POTS:
        l=levels(s)[POTS.index(pos)]
        if held(p)=='onion' and l<3:return 'A'
        if held(p)=='dish' and l==4:return 'B'
    return ''
def execute(s,i,a,mask,probs,u):
    assert mask[a]
    task=opportunity(s,i) if a==5 else ''
    b=4 if task and u<probs['AB'.index(task)] else a
    assert mask[b]
    return b,task
def event(s,h,i):
    x,y=s['players'][i],h['players'][i]
    a,b=held(x),held(y)
    if a==b:return ''
    if face(x) in POTS:return {('onion',None):'A',('dish','soup'):'B'}[a,b]
    if face(x)==(2,4):return 'D'
    return 'take' if b else 'put'
