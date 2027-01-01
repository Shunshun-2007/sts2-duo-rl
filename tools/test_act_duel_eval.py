"""Adversarial checks for pairing, clean-room switches and survival/tempo accounting."""
import unittest
from copy import deepcopy
from fractions import Fraction

import act_duel_protocol as p
import act_duel_stats as s
from act_duel_eval import heads,content


def fight(result="won",turns=11,hp=68,down=0):
    return dict(status=result,turns=turns,hp=91,cap=135,left=hp,down=down,enemy="OBSERVER",
                anchor="6"*64,step=32,end=52,floor=16,opening=300,after4=270,plays=19)


def entry(room,result="won",turns=11,hp=68,down=0):
    v = dict(team=dict(index=1,seed="seed",trace="2"*64,enter=int(result=="won")),Boss=[],Elite=[])
    v[room] = [fight(result,turns,hp,down)]
    return v


def raw():
    return dict(index=1,seed="seed",initial="same",characters=["SILENT"]*2,priority=1,ascension=10,
                mode="Standard",trace="1"*64,moves=[[0,0,3,1,4],[1,1,3,1,4],[4,0,8,1,4]],
                starts=[dict(step=1)],fights=[dict(act=1,room="Boss",step=1,end=3,rounds=5,
                hp=[45,52],max_hp=[50,60],floor=16,end_hp=[0,0],status="loss",
                enemies=["UNIT"],first_down=dict(step=3,indices=[0,1],combat=True),cards=[1,1],potions=[0,0])],
                downs=[dict(step=3,indices=[0,1],combat=True)])


class Protocol(unittest.TestCase):
    def test_illustrations(self):
        import act_duel_book as b
        data = {k:[] for k in p.d.ARMS}
        for i in range(12):
            for k in p.d.ARMS:
                won = bool(i%2==int(k!=p.CONTROL))
                f = entry("Boss","won" if won else "loss")
                f["Elite"] = [fight("won" if won else "loss")]
                f["team"].update(index=i,floor=i+10,battles=i)
                data[k].append(f)
        chosen = b.cases(data)
        self.assertEqual(len(chosen),len({item[0] for item in chosen}))
        self.assertTrue(any("反例" in x[-1] for x in chosen))
        html = b.detail([dict(model=k) for k in (p.CONTROL,"duo")],{},7)
        self.assertIn("index.html",html)
        self.assertIn("精英与首领",html)
        self.assertNotIn("step-list.html",html)
        self.assertIn("猎手",html)

    def test_seat_wire(self):
        from act_duel_twin import WIRE,header
        frame = dict(wire=WIRE,seat=1,seq=7,phase="elite",local=dict(stage=0),counts=[1,2])
        for phase in (None,"climb","elite","boss","early"):
            header(dict(frame,phase=phase),1,7)
        for change in (dict(seat=0),dict(seed="forbidden"),dict(seq=6),dict(local=dict(stage=1)),
                       dict(counts=[1,2,3]),dict(phase="train"),dict(wire=""),dict(private=[])):
            with self.assertRaises(Exception):
                header(dict(frame,**change),1,7)

    def test_scoring(self):
        a,b = entry("Boss"),entry("Boss","loss",3,hp=0,down=2)
        self.assertEqual(p.merit([a,b],"Boss"),Fraction(45,8))
        x = entry("Elite",hp=27)
        self.assertEqual(p.merit([x],"Elite"),Fraction(31,5))
        self.assertEqual(p.merit([entry("Elite","departed")],"Elite"),0)
        self.assertTrue(p.fast(fight(turns=12)))
        self.assertFalse(p.fast(fight(turns=13)))
        self.assertFalse(p.fast(fight("loss",turns=1)))
        self.assertEqual(p.budget(fight("loss",turns=5)),p.budget(fight("won",turns=17)))
        self.assertEqual(s.retained(fight("loss")),0)
        self.assertEqual(s.retained(fight("departed")),0)

    def test_public_timeline(self):
        r = raw()
        trace = [[1,"Boss",1,300],[2,"Boss",5,223]]
        sample = p.appearance(r,0,trace)
        self.assertEqual((sample["down"],sample["turns"],s.depletion(sample)),(2,5,77/4))
        self.assertEqual(s.depletion(dict(sample,after4=333)),-33/4)
        for j in (0,1):
            t = deepcopy(trace)
            t[j][-1] = None
            self.assertIsNone(s.depletion(p.appearance(r,0,t)))
        r["fights"][0].update(rounds=3)
        trace[1][2] = 3
        self.assertIsNone(s.depletion(p.appearance(r,0,trace)))
        r["fights"][0].update(status="won")
        self.assertEqual(s.depletion(p.appearance(r,0,trace)),75)
        with self.assertRaises(Exception):
            p.appearance(r,0,trace[1:])
        r["downs"] = []
        with self.assertRaises(Exception):
            p.appearance(r,0,trace)

    def test_pair_identity(self):
        a,b = entry("Boss"),entry("Boss","loss",8)
        b["team"]["trace"] = "b"*64
        change = [35,0,"Boss","6"*64]
        p.check_difference(a,b,change,"Boss")
        with self.assertRaises(Exception):
            p.check_difference(a,b,None,"Boss")
        with self.assertRaises(Exception):
            p.check_difference(a,b,[53,0,"Boss","6"*64],"Boss")
        with self.assertRaises(Exception):
            p.check_difference(a,b,change,"Elite")
        altered = deepcopy(b)
        altered["Elite"] = [fight()]
        with self.assertRaises(Exception):
            p.check_difference(a,altered,change,"Boss")
        for key in ("opening","step","floor","enemy","cap","anchor","hp"):
            unpaired = deepcopy(b)
            unpaired["Boss"][0][key] = None
            with self.assertRaises(Exception):
                p.matched(a,unpaired,"Boss")
        with self.assertRaises(Exception):
            p.matched(a,dict(b,Boss=[]),"Boss")

    def test_fork(self):
        a,b = raw(),raw()
        trace = [[1,"Boss",1,111],[2,"Boss",5,100]]
        self.assertIsNone(p.fork(a,b,trace,trace,"Boss"))
        b["moves"][1][0] = 2
        b["trace"] = "6"*64
        self.assertEqual(p.fork(a,b,trace,trace,"Boss")[:3],[1,1,"Boss"])
        with self.assertRaises(Exception):
            p.fork(a,b,trace,trace,"Elite")
        with self.assertRaises(Exception):
            p.fork(a,b,trace,[[1,"Boss",1,110]],"Boss")
        b["moves"][1][1] = 0
        with self.assertRaises(Exception):
            p.fork(a,b,trace,trace,"Boss")

    def test_parallel(self):
        a,b = [21,0,"Elite","x"],[71,1,"Boss","y"]
        p.check_square([[a],[a],[b],[None]])
        p.check_square([[None],[None],[b],[b]])
        for wrong in ([[a],[b],[b],[None]],[[a],[None],[a],[None]],[[a],[a],[a],[a]]):
            with self.assertRaises(Exception):
                p.check_square(wrong)

    def test_select_and_compose(self):
        rows = {k:[entry(room)] for k,(room,t) in p.ISOLATED.items()}
        tied = p.pick(rows)
        self.assertEqual(tied,dict.fromkeys(p.d.ROOMS,p.CHECKS[1]))
        rows["elite-"+p.CHECKS[1]][0]["Elite"][0]["down"] = 1
        chosen = p.pick(rows)
        self.assertEqual(chosen,dict(Elite=p.CHECKS[0],Boss=p.CHECKS[1]))
        models = {k:{t:k+t for t in p.CHECKS} for k in p.d.ROOMS}
        self.assertEqual(heads(p.CONTROL,models,chosen),{})
        self.assertEqual(heads("duo",models,chosen),dict(Elite="Elite192",Boss="Boss384"))
        self.assertEqual(set(heads("elite",models,chosen)),{"Elite"})
        self.assertEqual(set(heads("boss",models,chosen)),{"Boss"})
        with self.assertRaises(Exception):
            heads("other",models,chosen)

    def test_statistics(self):
        result = s.binary([0]*6,[1]*6)
        self.assertEqual(result["p"],2/64)
        self.assertEqual(result["ci"],[1,1])
        self.assertEqual(s.binary([1,0],[1,0])["p"],1)
        self.assertIsNone(s.rate(0,0))
        self.assertIsNone(s.effect([],[]))
        self.assertEqual(s.holm([.06,.011,.01]),[.06,.03,.03])
        a,b,c = entry("Boss"),entry("Boss","loss",3,0),entry("Boss",turns=13,hp=70)
        b["Boss"][0].update(after4=None)
        summary = s.local([a,b],[c,c],"Boss")
        self.assertEqual(summary["net4_coverage"],dict(paired=1,early_death=1))
        self.assertEqual(summary["effects"]["turns_double"]["n"],1)
        self.assertEqual(summary["effects"]["restricted"]["diff"],-.5)

    def test_identical_arms(self):
        import act_duel_report as report
        group = []
        for i in range(8):
            v = entry("Boss","won" if i%2 else "loss")
            v["Elite"] = [fight()]
            v["team"].update(seed="example"+str(i),index=i)
            group.append(v)
        estimates = s.compare({k:group for k in p.d.ARMS})
        self.assertEqual(len(estimates),7)
        self.assertTrue(all(x["diff"]==x["plus"]==x["minus"]==0 and x["p"]==x["holm"]==1 and
                            x["evidence"]=="uncertain" for x in estimates))
        self.assertIn("12 回合内胜率","".join(report.diagnostics(s.local(group,group,"Boss"))))
        self.assertIn("花园幽灵鳗",report.enemy("PHANTASMAL_GARDENER+PHANTASMAL_GARDENER"))
        self.assertEqual(report.enemy("TERROR_EEL"),"骇鳗")

    def test_compare_ignores_elapsed_time_only(self):
        doc = dict(id="a",split="test",edges={},selected={},groups={"x":dict(rows=[],batches=[[0,4.]])})
        alternate = deepcopy(doc)
        alternate["groups"]["x"]["batches"][0][1] += .23
        self.assertEqual(content(doc),content(alternate))
        alternate["groups"]["x"]["batches"][0][0] += 1
        self.assertNotEqual(content(doc),content(alternate))


if __name__=="__main__":
    unittest.main()
