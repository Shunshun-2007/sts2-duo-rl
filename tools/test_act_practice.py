"""Numerical and cohort invariants from train and development data. No practice/test scores used."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import act_practice as m
import act_practice_stats as stats
from act_base import load,digest


class Practice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bank = load(m.d.BANK)
        cls.env = {r:m.curriculum(bank,r) for r in m.d.ROOMS}
        cls.plan = dict(selection={room:spec for room,(spec,pool) in cls.env.items()})

    def test_target_training_population(self):
        for r,(spec,pools) in self.env.items():
            z = pools[m.HARD]
            self.assertEqual(len(z),{"Elite":537,"Boss":449}[r])
            self.assertEqual(len(spec["targets"]),m.TAIL)
            self.assertLess(set(z),set(pools[m.UNIFORM]))
            for i,v in pools[m.UNIFORM].items():
                self.assertEqual(i in z,m.enemy(v["foes"]) in spec["targets"])
            self.assertEqual({v["won"] for v in z.values()},{0,1})
            for k,p in pools.items():
                jobs = [j for t in range(m.UPDATES) for j in m.u.schedule(r,p,t)]
                self.assertEqual(len(jobs),m.UPDATES*m.u.GROUP*m.u.LANES)
                self.assertEqual(len({i for i,l in jobs}),min(len(p),m.UPDATES*m.u.GROUP))

    def test_training_chain(self):
        # Re-use an actual older training prefix with its own initialization and update count.
        room = "Elite"
        original = load(m.u.model_path(room))
        count = m.u.MID
        group = m.UNIFORM
        data = dict(identity=original["identity"],room=room,kind=group,
                    blocks=original["blocks"][:count//m.u.BLOCK],final=original["models"][str(count)])
        data["digest"] = digest(data)
        plan = dict(actors={room:m.u.initial()["model"]})
        conf = original["identity"],plan,self.env
        with patch.object(m,"UPDATES",count):
            self.assertEqual(m.check_training(data,conf,group,room),data["final"])
            data.pop("digest")
            data["blocks"][1]["before"] = "e"*64
            data["digest"] = digest(data)
            with self.assertRaises(RuntimeError):
                m.check_training(data,conf,group,room)

    def test_single_switch(self):
        heads = {k:{r:k+r for r in m.d.ROOMS} for k in m.KINDS}
        keys = m.policies({"Elite":"W0","Boss":"W1"},heads)
        for x,y,r in m.SQUARE:
            self.assertEqual([k for k in m.d.ROOMS if keys[x][k]!=keys[y][k]],[r])
        self.assertEqual(keys[m.H],heads[m.HARD])
        self.assertEqual(keys[m.G],heads[m.UNIFORM])

    def test_holdout_shape_only(self):
        import act_practice_report as report
        dev = load(m.d.OUT/"dev.json")["groups"][m.d.PARENT]
        n = 4*m.BATCH
        part = dict(rows=dev["rows"][:n],batches=dev["batches"][:n//m.BATCH])
        doc = dict(id="fixture",split="test",selected={},groups={k:deepcopy(part) for k in m.ARMS},
                   edges={x+"|"+y:[None]*n for x,y,room in m.EDGES})
        doc["digest"] = digest(doc)
        seeds = [v["team"]["seed"] for v in part["rows"]]
        with patch.object(m,"panel",return_value=seeds),patch.object(m,"N",n):
            groups = m.validate(doc,"fixture",{})
            tests = stats.compare(groups,self.plan)
            self.assertEqual(len(tests),5)
            self.assertTrue(all(x["holm"]==1 and x["diff"]==0 for x in tests))
            self.assertEqual([x["n"] for x in tests[:3]],[n]*3)
            for test in tests[3:]:
                self.assertTrue(0<test["n"]<n)
            files = report.test(groups,doc,self.plan)
            self.assertEqual(len(files["teams.csv"].splitlines()),n+1)
            self.assertEqual(files["README.md"].decode().count("尚不确定"),5)
            doc.pop("digest")
            doc["groups"][m.H]["rows"].reverse()
            doc["digest"] = digest(doc)
            with self.assertRaises(RuntimeError):
                m.validate(doc,"fixture",{})


if __name__=="__main__":
    unittest.main()
