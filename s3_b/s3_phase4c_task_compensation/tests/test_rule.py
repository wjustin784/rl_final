import unittest
from mechanics import Constraint, opportunity

MASK = [1]*6

def state(t,item='onion',count=0,cook=0,pot=0):
    player = dict(position=(3,1),orientation=[(0,-1),(1,0)][pot],
                  held_object=dict(name=item))
    return dict(timestep=t,players=[player,player],objects=[dict(position=(3,0),state=['onion',count,cook])])

class TestRule(unittest.TestCase):
    def test_clock(self):
        r = Constraint('A',4)
        for a in range(5):
            self.assertEqual(r.execute(state(2),0,a,MASK,0),a)
        self.assertFalse(r.expiry)
        for t in [4,5,7]:
            self.assertEqual(r.execute(state(t),0,5,MASK,0),4)
        self.assertEqual(r.execute(state(6,pot=1),0,5,MASK,0),4)
        self.assertEqual(r.execute(state(8),0,5,MASK,0),5)
        self.assertEqual(r.execute(state(8,pot=1),0,5,MASK,0),4)
        r.observe(state(8),['put',''])
        self.assertEqual(r.execute(state(10),0,5,MASK,0),5)
        r.observe(state(10),['','A'])
        self.assertEqual(r.execute(state(11,count=1),0,5,MASK,0),4)

    def test_isolation(self):
        for item,n,c,k in [('dish',3,19,''),('dish',3,20,'B'),('onion',3,20,''),('onion',2,0,'A')]:
            s = state(3,item,n,c)
            self.assertEqual(opportunity(s,1),k)
            for target in 'AB':
                for a in range(6):
                    actual = Constraint(target,12).execute(s,1,a,MASK,0)
                    self.assertEqual(actual,4 if a==5 and k==target else a)
        self.assertEqual(Constraint().execute(state(1),0,5,MASK,0),5)
        self.assertEqual(Constraint('A',0,.4).execute(state(1),0,5,MASK,.4),5)
        with self.assertRaises(AssertionError):
            Constraint('A',4).execute(state(1),0,5,MASK[:5]+[0],0)
