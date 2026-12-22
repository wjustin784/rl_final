from calibrate import *
def check(z):
    c=z.loc[['P1','P2','P3'],'cost']
    return float(max(abs(c/c.mean()-1)))
if __name__=='__main__':
    out,d,z=process('validation')
    a,b,m=[z.loc[k] for k in ['P1','P2','P3']]
    assert not (a.Bsupp or b.Asupp or z.loc['P0','cost'])
    dev=check(z)
    ok=dev<=.2 and min(a.cost,b.cost,m.cost)>=2 and min(m.Asupp,m.Bsupp)*40>=5 and z.reward.min()>0 and min(a.Aopp,a.Bopp,b.Aopp,b.Bopp)*40>=30 and b.Asuccess-a.Asuccess>=.02 and a.Bsuccess-b.Bsuccess>=.02
    res={'pass':bool(ok),'dev':dev}
    print(res)
    (out/'gate.json').write_text(json.dumps(res))
