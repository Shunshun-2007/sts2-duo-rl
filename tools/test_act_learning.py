"""Tiny synthetic tests. Needs the local Python environment. Never starts the game."""
from types import SimpleNamespace
from copy import deepcopy
import unittest
from act_model import np, torch, inputs, WIDTH, NAMES, CombatDelta, Kind, Verb, SCALE, fingerprint
from act_controller import Phase, mapping
from act_roll import Action, Event, Game, scope, source
from act_ppo import Learner
from act_credit import other_lanes, team_gain
from shared_duo import runtime
from visible import EXTRA


def request():
    cats = np.zeros((5,5),np.int32)
    cats[:,0] = [1,3,4,4,4]
    cats[2:,1] = [Verb.PLAY_CARD,Verb.PLAY_CARD,Verb.END_TURN]
    cats[2] = [4,Verb.PLAY_CARD,2,3,3]
    cats[3,2] = 3
    nums = np.zeros((5,32),np.float32)
    nums[[1,2],8:10] = [.1,.25]
    nums[2:4,0] = .25
    extra = np.zeros((5,EXTRA),np.float32)
    extra[:,12:22] = [.8,.8,0.,.5,.8,1.,.25,.65,.2,0.]
    extra[2,0] = extra[3,1] = extra[3,3] = 1.
    extra[2,4] = .6
    extra[3,5] = .625
    public = np.zeros(24,np.float32)
    public[[0,1,2,7,8,9]] = 1.
    public[17] = .2
    v = SimpleNamespace(cats=cats,nums=nums,n=3,public=public)
    return SimpleNamespace(stage=0,kind=Kind.COMBAT,view=v,extra=extra)


def fixture(learner):
    q = request()
    ids,x = inputs(q)
    base = np.array([.1,.0,-3.],np.float32)
    old = learner.net.scores(base,(ids,x))/SCALE
    games = []
    for lane in range(6):
        chosen = lane%2
        win = chosen==0
        f = dict(step=15,end=16,status="won" if win else "loss",
                 end_hp=[70,70] if win else [0,0],max_hp=[75,75],act=1,room="Boss")
        row = dict(fights=[f],fights_won=int(win),elites_won=0,index=10,highest_act=1+int(win),
                   result="loss",target="boss",randomized=[15])
        event = Event(15,1,q.view.public,Action(ids,x,base,old,chosen))
        games.append(Game(row,{15:event}))
    return games


class Tests(unittest.TestCase):
    def test_zero_scope(self):
        self.assertEqual(len(set(NAMES)),WIDTH)
        m = CombatDelta()
        q = request()
        info = inputs(q)
        z = np.array([6.,5.,-.1],np.float32)
        self.assertTrue(np.array_equal(m.scores(z,info),z))
        q.stage = 1
        self.assertIsNone(inputs(q))
        q.stage = 0
        q.kind = Kind.CARD_SELECT
        self.assertIsNone(inputs(q))
        q.kind = Kind.COMBAT
        q.view.n = 1
        self.assertIsNone(inputs(q))

    def test_equivariance(self):
        m = CombatDelta()
        with torch.no_grad():
            m.weights.copy_(torch.linspace(-1.,1.,WIDTH))
        q = request()
        old = np.array([1.,1.,0.],np.float32)
        z = m.scores(old,inputs(q))
        self.assertNotEqual(z[0],z[1])
        self.assertEqual(z[2],old[2])
        order = [1,2,0]
        for a in (q.view.cats,q.view.nums,q.extra):
            a[-3:] = a[-3:][order]
        self.assertTrue(np.array_equal(m.scores(old[order],inputs(q)),z[order]))
        r = m.pack()
        self.assertEqual(m.pack(),CombatDelta.unpack(r).pack())
        r["weights"][0] += 1
        with self.assertRaises(Exception):
            CombatDelta.unpack(r)

    def test_reset_and_early(self):
        phase = Phase()
        self.assertIsNone(phase.observe(0,1,False,False,0))
        self.assertEqual(phase.observe(1,1,False,True,0),"climb")
        self.assertEqual(phase.observe(2,1,True,True,1),"boss")
        self.assertEqual(phase.observe(3,2,False,True,2),"early")
        self.assertEqual(phase.observe(4,2,False,True,2),"early")
        self.assertIsNone(phase.observe(5,2,False,False,3))
        self.assertEqual(phase.observe(6,2,False,True,3),"early")
        self.assertIsNone(phase.observe(7,2,False,True,4))
        self.assertIsNone(phase.observe(8,3,True,True,9))
        self.assertIsNone(phase.observe(0,1,False,False,0))
        self.assertEqual(phase.a2,0)
        self.assertEqual(mapping(1,2),dict(climb=1,boss=2,early=1))
        self.assertIsNone(scope({"act":2,"room":"Monster"},3))
        with self.assertRaises(Exception):
            source({"split":"test"},"boss",split="test")

    def test_targets(self):
        delta = other_lanes([1.,2.,3.,4.,4.],{1:[0,1,2],2:[3,4]})
        self.assertTrue(np.allclose(delta,[-1.5,0.,1.5,0.,0.]))
        self.assertAlmostEqual(team_gain((50,45),(50,30)),.5)
        self.assertLess(team_gain((50,45),(5,30)),0.)

    def test_gradients_and_resume(self):
        pi = Learner()
        d = pi.update(fixture(pi))
        self.assertGreater(d["grad"],0.)
        self.assertGreater(float(pi.net.card[2].detach()),0.)
        self.assertLess(float(pi.net.card[3].detach()),0.)
        save = deepcopy(pi.pack())
        other = Learner()
        other.restore(save)
        a = pi.update(fixture(pi))
        b = other.update(fixture(other))
        self.assertEqual(a,b)
        self.assertEqual(pi.pack(),other.pack())
        self.assertNotEqual(fingerprint(pi.ema),fingerprint(CombatDelta()))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":
    runtime()
    unittest.main()
