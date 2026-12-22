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
def event(s,h,i):
    x,y=s['players'][i],h['players'][i]
    a,b=held(x),held(y)
    if a==b:return ''
    if face(x) in POTS:return {('onion',None):'A',('dish','soup'):'B'}[a,b]
    if face(x)==(2,4):return 'D'
    return 'take' if b else 'put'


class Constraint:
    """One clock per outstanding slot or soup at a pot."""
    def __init__(self, target='', duration=0, probability=0):
        self.target = target
        self.duration = duration
        self.probability = probability
        self.expiry = {}

    def execute(self, s, i, proposal, mask, u):
        assert mask[proposal]
        if proposal != 5 or not self.target or opportunity(s, i) != self.target:
            return proposal
        if self.duration:
            pos = face(s['players'][i])
            t = s['timestep']
            stop = t < self.expiry.setdefault(pos, t+self.duration)
        else:
            stop = u < self.probability
        assert mask[4]
        return 4 if stop else proposal

    def observe(self, s, events):
        for i, ev in enumerate(events):
            if ev in ('A','B'):
                self.expiry.pop(face(s['players'][i]), None)
