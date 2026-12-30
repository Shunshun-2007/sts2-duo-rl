"""Falsification checks for the independent, locked confirmation. Standard library only."""
from copy import deepcopy
import unittest

import act_confirm as q
from test_act_scores import example


class Tests(unittest.TestCase):
    def test_unique_and_rigid(self):
        codes = q.fresh()
        self.assertEqual(len(set(codes)),2048)
        self.assertTrue(set(codes).isdisjoint(q.b.seeds()["partitions"]["test"]))
        rows = []
        for i,s in enumerate(codes):
            r = example(2)
            r.update(index=i,priority=i%2,seed=s,trace=q.digest([s,i]))
            rows.append(r)
        counts = [q.clean(rows[j:j+q.BATCH]) for j in range(0,q.N,q.BATCH)]
        ref = {"identity":"test"}
        d = dict(key=q.REF,id="test",rows=rows,native=counts,seconds=[1.]*len(counts))
        def checked(changed):
            return q.validate(dict(changed,digest=q.digest(changed)),ref,q.REF)
        self.assertEqual(checked(d),rows)
        with self.assertRaises(RuntimeError):
            checked(dict(d,rows=rows[1:]+rows[:1]))
        with self.assertRaises(RuntimeError):
            checked(dict(d,native=counts[:-1]))
        with self.assertRaises(RuntimeError):
            checked(dict(d,id="different"))
        for k,v in (("seed",q.b.token("test",0)),("priority",1),("both2",1),("trace","bad")):
            with self.assertRaises(RuntimeError):
                checked(dict(d,rows=[dict(rows[0],**{k:v}),*rows[1:]]))

    def test_order_and_ties(self):
        a = [example(i) for i in range(4)]
        b = deepcopy(a)
        b[0].update(enter=1,boss_win=1,fight2=1,a2_prefix="a"*64,a2_enemy="SECOND",trace="b"*64)
        c = deepcopy(b)
        c[1].update(first2=1,one2=1,two2=1,both2=1,trace="c"*64)
        data = dict(zip(q.KEYS3,(a,b,c),strict=True))
        result = q.results(data)
        for field in ("boss","early"):
            u = result["pairs"][field]
            self.assertEqual((u["effect"]["improved"],u["exposed"],u["adjusted"],u["positive"]),(1,2,1.,False))
        empty = q.results({k:a for k in q.KEYS3})
        self.assertEqual(empty["pairs"]["boss"]["p"],1)
        c[0]["a2_prefix"] = "b"*64
        with self.assertRaises(RuntimeError):
            q.matched(data)


if __name__=="__main__":
    unittest.main()
