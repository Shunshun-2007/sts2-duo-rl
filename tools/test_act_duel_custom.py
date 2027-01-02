"""The companion replay path cannot turn a diagnostic into a score or duplicate an arm."""
import unittest

import act_duel_custom as c
from act_duel_custom import rel,d

SEED = "001E11TEA100"


class Custom(unittest.TestCase):
    def test_masked_rounds(self):
        import act_duel_turns as turn
        def make(i,round,hp,verb):
            return dict(step=i,room="Elite",fight=4,round=round,hp=[7,42],hp_after=[6,42],
                        enemies=[dict(id="A",hp=hp),dict(id="B",hp=8)],floor=7,act=1,combat=True,
                        selected=0,options=[dict(verb=verb)])
        run = dict(steps=[make(0,1,34,"PLAY_CARD"),make(1,1,22,"USE_POTION"),
                          make(2,2,-1,"END_TURN")],title="Test",game={"floor":12})
        data = turn.extract(run,1)
        self.assertEqual(data["turns"][1]["foes"],42)
        self.assertEqual(data["turns"][1]["cards"],1)
        self.assertEqual(data["turns"][1]["uses"],1)
        self.assertIsNone(data["turns"][2]["foes"])
        self.assertIn("不可见",turn.meter(None,30,"foes"))
        self.assertNotIn("不可见",turn.meter(0,30,"team"))
        run["steps"][2]["round"]=0
        with self.assertRaises(RuntimeError):
            turn.extract(run,1)

    def test_packet(self):
        from act_duel_export import check_packet
        from act_base import digest
        packet = dict(duel=dict(Elite=1,Boss=2),relative=["Boss"])
        self.assertEqual(check_packet(packet,packet,digest(packet)),packet)
        with self.assertRaises(RuntimeError):
            check_packet(dict(packet,relative=[]),packet,digest(packet))
        with self.assertRaises(RuntimeError):
            check_packet(packet,packet,"0"*64)

    def test_metadata(self):
        doc = c.header("reg",[d.PARENT,"selected"],{"winner":rel.ELITE},SEED,7)
        self.assertEqual(doc["models"],[d.PARENT,rel.ELITE])
        self.assertEqual(doc["priority"],1)
        self.assertEqual(doc["seats"],["SILENT"]*2)
        self.assertEqual((doc["scored"],doc["live"],doc["split"]),(False,False,"diagnostic"))

    def test_bad_inputs(self):
        for keys,seed,i in (([],SEED,0),(["selected","relative-boss"],SEED,0),
                            (["absolute","duo"],SEED,0),(["boss","elite","duo"],SEED,1),
                            (["duo"],SEED,-1),(["boss"],"I"*12,0),(["../duo"],SEED,0)):
            with self.assertRaises(RuntimeError):
                c.resolve(keys,rel.BOSS,seed,i)

    def test_head_selection(self):
        modes = [rel.ABS,rel.BOTH]
        chosen = {m:{k:str(i) for k in d.ROOMS} for i,m in enumerate(modes)}
        models = {m:{k:{str(i):(m,k)} for k in d.ROOMS} for i,m in enumerate(modes)}
        self.assertEqual(c.policy("duo",models,chosen),c.policy("absolute",models,chosen))
        self.assertEqual(c.policy(d.PARENT,models,chosen),({},()))
        self.assertEqual(c.policy("boss",models,chosen),({"Boss":(rel.ABS,"Boss")},()))
        self.assertEqual(c.policy("elite",models,chosen),({"Elite":(rel.ABS,"Elite")},()))
        heads,split = c.policy(rel.BOSS,models,chosen)
        self.assertEqual(heads,{"Elite":(rel.ABS,"Elite"),"Boss":(rel.BOTH,"Boss")})
        self.assertEqual(split,("Boss",))

    def test_local_title(self):
        page = c.book.detail([{"model":"duo","steps":[]}],{},7,diagnostic=True)
        self.assertIn("自选开局",page)
        self.assertIn("猎手乙优先",page)
        self.assertNotIn("step-list.html",page)
        self.assertIn("未叠加本轮战斗模块",page)


if __name__=="__main__":
    unittest.main()
