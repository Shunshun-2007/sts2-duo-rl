"""Synthetic outcome shifts. No training, dev or test results needed."""
import unittest
from copy import deepcopy
from test_act_duel_eval import entry,fight
import act_duel_flow as f


class Flow(unittest.TestCase):
    def test_denominators(self):
        pairs = [(fight("loss",3),fight("won",5)),(fight("won",12),fight("won",15)),
                 (fight("won",21),fight("loss",1))]
        for i,(x,y) in enumerate(pairs):
            x["hp"]=y["hp"]=(45,90,91)[i]
        self.assertEqual(f.by_opening_hp(pairs,f.p.fast),
                         [[1,0,1,1,0],[1,1,0,0,1],[1,0,0,0,0]])
        rows = f.curve(pairs)
        self.assertEqual(rows[0],[3,0,0,0,0])
        self.assertEqual(rows[f.CUTS.index(12)],[3,1,1,1,1])
        self.assertEqual(rows[-1],[3,2,2,1,1])
        self.assertEqual(f.curve([])[0],[0]*5)

    def test_stages(self):
        down,win = entry("Elite","loss"),entry("Elite")
        win["Boss"] = [fight()]
        boss = entry("Boss","loss")
        escape = entry("Elite","departed")
        later = deepcopy(escape)
        later["Elite"].append(fight("loss"))
        self.assertEqual(list(map(f.stage,[down,later,escape,boss,win])),[0,1,2,3,5])
        matrix = f.flow([down,win],[win,later])
        self.assertEqual((matrix[0][5],matrix[5][1]),(1,1))
        self.assertEqual(f.carry([down,win],[win,later]),[[0]*5,[1,0,1,0,1],[1,1,0,1,0],[0]*5])
        win["team"]["seed"] = "mutated"
        with self.assertRaises(RuntimeError):
            f.flow([down],[win])

    def test_both_panels(self):
        r = entry("Elite")
        r["Boss"] = [fight()]
        groups = {k:[deepcopy(r)] for k in (*f.d.ARMS,*f.rel.ARMS)}
        for relative,key in ((False,"duo"),(True,f.rel.BOSS)):
            markdown = f.render(groups,relative,key).decode("utf8")
            self.assertIn("两边均过幕 1 局",markdown)
            self.assertIn("新增 0 局",markdown)
            self.assertIn(f"到 `{key}`",markdown)
            self.assertEqual(markdown.count("第 12 回合内"),2)


if __name__=="__main__":
    unittest.main()
