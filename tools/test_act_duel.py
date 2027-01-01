"""Use -S for the portable checks. Add --model in the pinned training environment for numerical tests."""
import sys
from types import SimpleNamespace as NS
import unittest
import act_duel as u

WITH_MODEL = "--model" in sys.argv
if WITH_MODEL:
    sys.argv.remove("--model")
    from act_duel_model import features,scope,visible_hp,freeze,torch,np,G
    from act_duel_opt import Learner,Sample
    from act_duel_credit import quality,difference,Critic
    from act_model import Kind,Verb,NAMES
    from act_roll import Game,Event
    from tokens import FOE,HAND,ACTION
    from visible import EXTRA
    torch.set_num_threads(1)


class Contract(unittest.TestCase):
    def test_exact_model(self):
        a = u.initial()
        self.assertEqual(a["model"],u.model_id(a))
        self.assertTrue(any(a["projection"][0]))
        self.assertFalse(any(a["readout"]))
        for key,value in (("linear",.1),("card",float("nan")),("foe",float("inf")),("card",2.)):
            bad = u.initial()
            bad[key][3] = value
            with self.assertRaises(Exception):
                u.model_id(bad)
        a["role"][2].append(0.)
        with self.assertRaises(Exception):
            u.model_id(a)

    def test_distinct_starts(self):
        for n in (4,5,8,17,1317,1500,2000):
            indices = range(n)
            seen = set()
            for t in range(u.EPOCHS):
                pairs = u.schedule("Boss",indices,t)
                self.assertEqual(len(set(pairs)),u.GROUP*u.LANES)
                self.assertEqual(4,len({i for i,l in pairs}))
                self.assertEqual(set(range(u.LANES)),{l for i,l in pairs})
                seen.update(i for i,l in pairs)
            self.assertEqual(len(seen),min(n,u.EPOCHS*u.GROUP))
        with self.assertRaises(Exception):
            u.schedule("Boss",[1,2,3,3],0)

    def test_cross_machine(self):
        bank = dict(bank="seed",batches=[[{"deaths":1},.125]],entries=[{"trace":"x"}])
        u.same_run(bank,dict(bank,batches=[[{"deaths":1},1.25]]))
        with self.assertRaises(Exception):
            u.same_run(bank,dict(bank,entries=[{"trace":"y"}]))
        train = dict(identity="run",room="Boss",models={"1":"x"},blocks=[{"after":"a","seconds":.2}])
        u.same_run(train,dict(train,blocks=[{"after":"a","seconds":.3}]))
        with self.assertRaises(Exception):
            u.same_run(train,dict(train,blocks=[{"after":"b","seconds":.2}]))

    def test_model_plan(self):
        self.assertEqual(set(u.CREDIT),set(u.d.ROOMS))
        for w in u.CREDIT.values():
            self.assertAlmostEqual(sum(w),1.)
        self.assertEqual(u.MID%u.BLOCK,0)
        self.assertEqual(u.EPOCHS%u.BLOCK,0)
        self.assertEqual(len(u.FIELDS),16)


def mock(unknown=False):
    # Two cards, a publicly visible enemy and four legal local choices.
    cats = np.zeros((8,5),dtype=np.int32)
    cats[0,0] = 1
    cats[1:3,0] = HAND
    cats[1:3,2] = [41,27]
    cats[3] = [FOE,0,0,53,3]
    cats[4:] = [[ACTION,Verb.PLAY_CARD,41,53,3],[ACTION,Verb.PLAY_CARD,27,0,0],
                [ACTION,Verb.END_TURN,0,0,0],[ACTION,Verb.USE_POTION,1026,53,3]]
    nums = np.zeros((8,32),np.float32)
    nums[[3,4,7],8:11] = [(-1 if unknown else 48)/60,120/60,0.]
    nums[[3,4,7],14:16] = [.35,.2]
    nums[[1,2,4,5],0] = .25
    p = np.array([1,.35,.9,.1,.5,.25,0, 1,.9,.92,0,.75,.75,0,
                  .4,1.,.25,(-1 if unknown else 48)/120,1.,0.,nums[3,8],nums[3,8],.2,.125],np.float32)
    ex = np.zeros((8,EXTRA),np.float32)
    ex[[1,4],:5] = [1,0,0,0,.6]
    ex[[2,5],:6] = [0,1,0,1,0,5/8]
    ex[4:,12:22] = [.35,.65,.1,.5,.8,2/3,.25,2/7,2/7,0]
    return NS(stage=0,kind=Kind.COMBAT,view=NS(cats=cats,nums=nums,n=4,public=p),extra=ex)


@unittest.skipUnless(WITH_MODEL,"needs pinned training environment")
class Numerical(unittest.TestCase):
    def test_scope(self):
        f = NS(gvals={G.ACT_INDEX:0,G.ROOM_TYPE:1})
        v = NS(name=lambda kind,k:("Monster","Elite","Boss")[k])
        for act in range(3):
            for stage in (0,1):
                for room in range(3):
                    f.gvals[G.ACT_INDEX],f.gvals[G.ROOM_TYPE] = act,room
                    got = scope(f,NS(stage=stage),v)
                    self.assertEqual(got,u.d.ROOMS[room-1] if act==stage==0 and room else None)
        q = mock()
        q.stage = 1
        self.assertIsNone(features(q))
        q.stage = 0
        q.view.cats[4:6,1] = Verb.END_TURN
        self.assertIsNone(features(q))

    def test_visible_and_order(self):
        q = mock()
        parts = features(q)
        z = np.array([1.,.2,-.7,.13],np.float32)
        self.assertTrue(np.array_equal(freeze(u.initial()).scores(z,parts),z))
        m = Learner().net
        with torch.no_grad():
            m.card[41] += .3
            m.foe[53] += .7
            m.role[53,1] += .5
            m.readout[6] = .125
        scores = m.scores(z,parts)
        self.assertTrue(np.array_equal(scores[2:],z[2:]))
        self.assertTrue((scores[:2]!=z[:2]).all())
        perm = [2,0,3,1]
        for values in (q.view.cats,q.view.nums,q.extra):
            values[4:] = values[4:][perm]
        self.assertTrue(np.allclose(m.scores(z[perm],features(q)),scores[perm]))
        q = mock(True)
        self.assertIsNone(visible_hp(q.view.public))
        self.assertEqual(visible_hp(mock().view.public),48)
        self.assertEqual(features(q)[2][0,NAMES.index("within_printed")],0.)
        self.assertEqual(difference(300,None),0.)
        self.assertEqual(difference(None,0),0.)
        self.assertEqual(difference(300,320),-20.)

    def test_incentives(self):
        def score(room,won,turns,hp,down=0):
            return quality(room,won,1-won,turns,hp,down,.5,.2,won)
        self.assertGreater(score("Elite",1,10,.8),score("Elite",1,5,.2))
        self.assertGreater(score("Elite",1,10,.5),score("Elite",1,10,.5,1))
        self.assertEqual(score("Boss",0,3,0),score("Boss",0,13,0))
        self.assertGreater(score("Boss",1,20,.1),score("Boss",0,3,0))
        self.assertGreater(score("Boss",1,10,.6),score("Boss",1,14,.6))

    def test_ppo_and_resume(self):
        def batch(net):
            games = []
            for index in range(u.GROUP):
                for lane in range(u.LANES):
                    won = lane!=2
                    f = dict(act=1,room="Elite",step=6,end=7,status="won" if won else "loss",
                             max_hp=[65,66],end_hp=[30+5*lane,24] if won else [0,0],
                             rounds=7,first_down=None if won else {"step":7})
                    r = dict(target="Elite",index=index,prefix_actions=6,fights=[f],
                             randomized=[6],highest_act=2 if won else 1)
                    q = mock(index==3)
                    z = np.array([.1,.2,-3.,-1.],np.float32)
                    part = features(q)
                    sample = Sample(part,z,net.scores(z,part)/u.PPO["temperature"],int(won))
                    games.append(Game(r,{6:Event(6,7,q.view.public,sample)}))
            return games
        one = Learner()
        sample = batch(one.net)
        step = one.update(sample)
        u.metric(step,0,u.initial()["model"],u.GROUP*u.LANES)
        self.assertGreater(step["sd"],0)
        self.assertEqual(one.net.foe[0].item(),0.)
        self.assertEqual(one.net.role[0].abs().sum().item(),0.)
        self.assertGreater(one.net.card[27].item(),one.net.card[41].item())
        with self.assertRaises(Exception):
            Learner().restore(dict(one.pack(),epoch=10000))
        two = Learner()
        two.restore(one.pack())
        self.assertEqual(one.update(batch(one.net)),two.update(batch(two.net)))
        self.assertEqual(one.pack(),two.pack())
        with self.assertRaises(Exception):
            two.update(sample)
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":
    unittest.main()
