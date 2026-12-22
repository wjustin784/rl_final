import unittest
from common import H
from scenarios import eligible
from metrics import outcome
from mechanics import POTS


def player(pos, orientation, item=None):
    return dict(position=pos, orientation=orientation,
                held_object=dict(name=item) if item else None)


def state(t=0):
    return dict(timestep=t, objects=[],
                players=[player((3,1),(0,-1),'onion'),player((1,1),(0,-1))])


class Scenarios(unittest.TestCase):
    def test_eligibility(self):
        case = eligible(state(),1)
        self.assertEqual(case['pot'],POTS[0])
        self.assertEqual(case['dest'],POTS[1])
        self.assertIsNone(eligible(state(401-H),1))
        s = state()
        s['objects'] = [dict(name='soup',position=POTS[1],state=('onion',3,10))]
        self.assertIsNone(eligible(s,1))

    def test_competing_and_censor(self):
        rows = [[state(t),None,4,None,['',''],0] for t in range(H)]
        self.assertEqual(outcome(rows,1,'A',POTS[0])['team_time'],H+1)
        rows[1][0]['players'][0]['orientation'] = (1,0)
        rows[1][4][0] = 'A'
        self.assertEqual(outcome(rows,1,'A',POTS[0])['switch'],1)
        self.assertEqual(outcome(rows,1,'A',POTS[0])['team'],0)
        rows[2][0]['players'][1] = player((3,1),(0,-1),'onion')
        rows[2][4][1] = 'A'
        rows[4][4][0] = 'A'
        result = outcome(rows,1,'A',POTS[0])
        self.assertEqual((result['team_time'],result['ego'],result['partner']),(3,1,0))

    def test_same_counter_pass(self):
        rows = [[state(t),None,4,None,['',''],0] for t in range(H)]
        rows[1][0]['players'] = [player((2,1),(0,1),'onion'),player((1,2),(1,0))]
        rows[1][4] = ['put','take']
        rows[3][0]['players'][1] = player((3,1),(0,-1),'onion')
        rows[3][4][1] = 'A'
        self.assertEqual(outcome(rows,1,'A',POTS[0])['handoff'],1)
        rows[1][0]['players'][1]['orientation'] = (-1,0)
        self.assertEqual(outcome(rows,1,'A',POTS[0])['handoff'],0)
