"""Portable split checks plus numerical tests using --model in the pinned environment."""
import unittest

import act_relative as rel
import act_duel as u
import test_act_duel as parent
if parent.WITH_MODEL:
    from act_relative_model import GATE,RANK,SplitDelta,SplitLearner,torch,np
    from act_duel_model import features
    from act_duel_opt import Sample


class Split(unittest.TestCase):
    def test_separate_confirmation(self):
        new = rel.panel()
        self.assertEqual(len(set(new)),rel.N)
        self.assertTrue(all(set(new).isdisjoint(rel.d.tokens(s)) for s in ("train","dev","test")))
        for k in rel.ARMS[1:]:
            self.assertEqual(len(set(rel.primary(k))),5)
        for x,y,scope in rel.EDGES:
            self.assertEqual(set(rel.SPLIT[x])^set(rel.SPLIT[y]),{scope})

    def test_lane_and_prefix(self):
        def sample(index,lane,step,trace):
            return {"blocks":[{"updates":[{"games":[[index,lane,trace,142,step]]}]}]}
        ref = sample(7,2,56,"x")
        rel.same_jobs(ref,sample(7,2,56,"y"))
        for other in ((6,2,56),(7,1,56),(7,2,57)):
            with self.assertRaises(Exception):
                rel.same_jobs(ref,sample(*other,"x"))

    def test_choose_each_room_and_freeze(self):
        import act_relative_eval as e
        from test_act_duel_eval import entry
        def dev(hp,turns):
            return dict(selected=dict(Elite="192",Boss="384"),groups={
                rel.d.PARENT:{"rows":[]},
                "elite-192":{"rows":[entry("Elite",hp=hp)]},
                "boss-384":{"rows":[entry("Boss",turns=turns)]}})
        old = dev(31,12)
        self.assertEqual(e.selection(old,old)["winner"],rel.ABS)
        for new,winner in ((dev(32,13),rel.ELITE),(dev(29,11),rel.BOSS),(dev(40,11),rel.BOTH)):
            chosen = e.selection(old,new)
            self.assertEqual(chosen["winner"],winner)
            models = {method:{r:{t:method+t for t in e.p.CHECKS} for r in rel.d.ROOMS}
                      for method in (rel.ABS,rel.BOTH)}
            for arm in rel.ARMS:
                heads,rooms = e.policy(arm,models,chosen)
                self.assertEqual(tuple(rooms),rel.SPLIT[arm])
                self.assertEqual(len(heads),0 if arm==rel.d.PARENT else 2)
                for k,v in heads.items():
                    self.assertEqual(v,(rel.BOTH if k in rooms else rel.ABS)+old["selected"][k])
        changed = dev(20,8)
        changed["groups"][rel.d.PARENT]["rows"].append("extra")
        with self.assertRaises(Exception):
            e.selection(old,changed)

    def test_joint_pair(self):
        import act_relative_eval as e
        from test_act_duel_eval import raw,entry,fight
        from act_relative_stats import compare
        a,b = raw(),raw()
        b["moves"][1][0] = 3
        b["trace"] = "3"*64
        trace = [[1,"Boss",1,104],[2,"Boss",3,100]]
        self.assertEqual(e.joint_fork(a,b,trace,trace,None)[2],"Boss")
        with self.assertRaises(Exception):
            e.joint_fork(a,b,trace,trace,"Elite")
        r = entry("Boss")
        r["Elite"] = [fight()]
        g = {k:[r] for k in rel.ARMS}
        for key in rel.ARMS[1:]:
            tests = compare(g,key)
            self.assertEqual(len(tests),5)
            self.assertTrue(all(t["diff"]==0 and t["holm"]==1 for t in tests))


@unittest.skipUnless(parent.WITH_MODEL,"needs training environment")
class Identity(unittest.TestCase):
    def setUp(self):
        self.net = SplitDelta()
        self.base = np.array([-.5,-2.,2.,3.],np.float32)
        self.part = features(parent.mock())

    def test_equal_capacity(self):
        self.assertEqual(u.initial(),self.net.pack())
        self.assertEqual(sorted(GATE+RANK),list(range(u.WIDTH)))
        self.assertEqual(len(GATE),8)
        self.assertTrue(np.array_equal(self.net.scores(self.base,self.part),self.base))

    def test_mass_and_rank(self):
        t = u.PPO["temperature"]
        def mass(z):
            return np.logaddexp(z[0]/t,z[1]/t)-np.logaddexp(z[2]/t,z[3]/t)
        with torch.no_grad():
            self.net.card[41] = 26.
            self.net.card[27] = 28.
        b = self.net.scores(self.base,self.part)
        self.assertAlmostEqual(mass(b),mass(self.base),places=5)
        self.assertGreater(b[1]-b[0],self.base[1]-self.base[0])
        with torch.no_grad():
            self.net.linear[GATE[0]] = 2.
        c = self.net.scores(self.base,self.part)
        self.assertAlmostEqual(float(mass(c)-mass(b)),float(6*np.tanh(2/6)),places=5)
        self.assertAlmostEqual(c[0]-c[1],b[0]-b[1],places=5)
        self.assertTrue(np.array_equal(c[2:],self.base[2:]))
        with torch.no_grad():
            self.net.card[41] = -1.
            self.net.card[27] = 1.
        self.assertTrue(np.allclose(c,self.net.scores(self.base,self.part),atol=1.e-6))

    def test_gradients_and_single_play(self):
        z = torch.from_numpy(self.base)
        parts = tuple(torch.from_numpy(x) for x in self.part)
        out = self.net(*parts,z)
        (out[0]-out[1]).backward()
        self.assertEqual(float(self.net.linear.grad[GATE].abs().sum()),0.)
        self.assertGreater(float(self.net.card.grad.abs().sum()),0.)
        self.net.zero_grad(set_to_none=True)
        mass = torch.logsumexp(z[:2]/u.PPO["temperature"]+self.net(*parts,z)[:2],0)
        mass.backward()
        self.assertLess(float(self.net.card.grad.abs().sum()),1.e-6)
        self.assertGreater(float(self.net.linear.grad[GATE].abs().sum()),0.)
        single = parent.mock()
        single.view.cats[5,1] = parent.Verb.END_TURN
        with torch.no_grad():
            self.net.card[41] = 42.
        self.assertTrue(np.array_equal(self.net.scores(self.base,features(single)),self.base))

    def test_optimizer_restart(self):
        def step(model):
            old = model.net.scores(self.base,self.part)/u.PPO["temperature"]
            actions = [Sample(self.part,self.base,old,int(i%2)) for i in range(16)]
            adv = np.array([1.,-1.]*8,np.float32)
            return model.optimize(actions,adv,dict(quality=0.,sd=.1,active=8))
        left,right = SplitLearner(),SplitLearner()
        u.metric(step(left),0,u.initial()["model"],16)
        right.restore(left.pack())
        self.assertIsInstance(right.net,SplitDelta)
        self.assertEqual(step(left),step(right))
        self.assertEqual(left.pack(),right.pack())
        self.assertGreater(float(left.net.card[41].detach()),float(left.net.card[27].detach()))


if __name__=="__main__":
    unittest.main()
