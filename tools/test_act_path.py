"""Synthetic boundaries for the route head and the host migration checks."""
from copy import deepcopy
import unittest

from act_base import token
from act_path import KINDS,ROOMS,rank,examples,empty,add,derive
from act_path_eval import base_key,PATH_KEYS
from act_migration import changes
from act_continue import assignment,ROUNDS,REP,LONG
from act_plan import STREAMS,MAX_SCOUT
from act_twin import WIRE,header


def fixture():
    return dict(index=0,seed=token("train",0),mode="Standard",ascension=10,method="greedy",
                highest_act=1,split="train",accepted=2,steps=2,result="loss",
                moves=[[0],[1]],latency_us=[1,2],trace="a",starts=[dict(legal=[0,1],prefix="b")],
                floors=[dict(act=1,floor=1,room="Event",coord=[0,3]),
                        dict(act=1,floor=2,room="Elite",coord=[1,1])],
                menu=[dict(act=1,floor=1,kind="MAP",seat=0,move="TRAVEL/Monster/1,0",hp=40),
                      dict(act=1,floor=1,kind="MAP",seat=1,move="TRAVEL/Unknown/1,1",hp=20)])


def features(*types):
    a = [0.]*32
    for j,name in enumerate(types):
        a[5+9*j+KINDS.index(name)] = 1. if not j else .25
    return a


class PathTest(unittest.TestCase):
    def setUp(self):
        self.w = dict(shared=[0.]*6,heads={"Shop":[.6]+[0.]*5,"Elite":[-.6]+[0.]*5})
        self.q = [features("Monster","Elite"),features("Monster","Shop")]

    def test_scope(self):
        self.assertEqual(base_key("M"),"merged")
        self.assertEqual(list(map(base_key,PATH_KEYS[1:])),["E-9901","E-9902","E-9903"])
        with self.assertRaises(Exception):
            base_key("P-9999")

    def test_continued_split(self):
        ids = [i for epoch in range(ROUNDS["climb"]) for i in assignment(epoch)]
        self.assertEqual(ids,list(range(6144,7680)))
        self.assertGreaterEqual(min(ids),3072+len(STREAMS)*MAX_SCOUT)
        self.assertNotIn(REP,STREAMS)
        self.assertEqual(tuple(LONG),("long-G","long-B","long-E"))
        with self.assertRaises(Exception):
            assignment(ROUNDS["climb"])

    def test_public_phase(self):
        d = dict(wire=WIRE,seat=0,seq=5,counts=[1,2],phase="path",local={"stage":1})
        header(d,0,5)
        for bad in (dict(phase="boss"),dict(local={"stage":0}),dict(seed=0),dict(counts=[0,1,2]),
                    dict(seq=4),dict(seat=1),dict(phase="private")):
            with self.assertRaises(Exception):
                header(dict(d,**bad),0,5)

    def test_neighborhood(self):
        z = [3.,4.,-5.]
        self.assertIs(rank(z,[1,2],self.q,2,100,self.w,1),z)
        changed = rank(z,[1,2],self.q,2,100,self.w,3)
        self.assertEqual(changed[0],3.)
        self.assertEqual(changed[2],4.)
        self.assertLess(changed[1],4.)
        self.assertEqual(z,[3.,4.,-5.])

    def test_preserve_item(self):
        for high in (4.,5.):
            out = rank([high,4.,-2.],[1,2],self.q,2,100,self.w,3)
            self.assertEqual(max(range(3),key=out.__getitem__),0)
        x = [1.,2.]
        self.assertIs(rank(x,[1],[self.q[0]],4,75,self.w,3),x)

    def test_single_team_unknown(self):
        r = fixture()
        [(kind,floor,hp,credit,counts)] = list(examples(r))
        self.assertEqual((kind,floor,hp,counts["n"]),("Unknown",2,60,1))
        self.assertAlmostEqual(credit,-60/140)
        r["floors"][-1]["room"] = "Event"
        self.assertEqual(list(examples(r))[0][0],"Unknown")
        r["menu"][1]["seat"] = 0
        with self.assertRaises(Exception):
            list(examples(r))

    def test_no_dev_or_test(self):
        for split in ("test","dev","qa"):
            r = fixture()
            r.update(split=split,seed=token(split,0))
            with self.assertRaises(Exception):
                list(examples(r))

    def test_statistic(self):
        stats = [{k:empty() for k in ROOMS} for _ in range(4)]
        for s in stats:
            for k in ROOMS:
                for _ in range(5):
                    add(s[k],[1.,0.,0.,0.,0.,0.,float(k=="Shop")])
        w,cv = derive(stats)
        self.assertEqual(cv["n"],120)
        self.assertLess(cv["with_type"],cv["blind"])
        self.assertGreater(w["heads"]["Shop"][0],w["heads"]["Monster"][0])
        stats[0]["Shop"][0][1] += 1.
        with self.assertRaises(Exception):
            derive(stats)

    def test_behavioral_parity(self):
        r = fixture()
        y = deepcopy(r)
        y["starts"][0]["prefix"] = "other"
        y["trace"] = "other"
        self.assertEqual(changes(r,y)["prefix_changes"],1)
        for key,value in [("result","win"),("moves",[[1],[1]]),("starts",[dict(legal=[1],prefix="b")])]:
            with self.assertRaises(Exception):
                changes(r,dict(y,**{key:value}))


if __name__=="__main__":
    unittest.main()
