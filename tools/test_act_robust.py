"""Exact switches, multiplicity and fixed-start decomposition without PyTorch."""
from copy import deepcopy
import unittest
from act_robust import holm,exact,movement,boss_changes,split,tests as compare
from test_act_scores import example


class Tests(unittest.TestCase):
    def test_adjustment(self):
        self.assertEqual(exact(0,0),1.)
        self.assertEqual(exact(3,0),.25)
        self.assertEqual(exact(1,7),18/256)
        self.assertEqual(holm([.4,.5,.01,.04,.04]),[.8,.8,.05,.16,.16])
        self.assertEqual(holm([.99,1,.02]),[1.,1.,.06])
        for group in ([],[-.01],[float("nan")],[2.]):
            with self.assertRaises(RuntimeError):
                holm(group)

    def test_groups(self):
        a = [example(i) for i in range(5)]
        b = deepcopy(a)
        b[0].update(enter=1,boss_win=1)
        c = compare({"ready-deck":a,"deck-B":b})
        self.assertEqual(len(c),1)
        self.assertEqual((c[0]["gain"],c[0]["loss"],c[0]["points"],c[0]["adjusted"]),(1,0,20.,1.))
        self.assertEqual(boss_changes(a,b)["FIXTURE"],dict(n=2,kept=1,gain=1,loss=0,neither=0))
        self.assertEqual(split(a)["before"],dict(normal=3))
        self.assertEqual(split(b)["foes"]["FIXTURE"]["rounds"],None)
        self.assertEqual(movement(b,a,"enter")["loss"],1)
        with self.assertRaises(RuntimeError):
            movement(a,b[::-1],"enter")
        b[0]["boss_prefix"] = "different"
        with self.assertRaises(RuntimeError):
            boss_changes(a,b)


if __name__=="__main__":
    unittest.main()
