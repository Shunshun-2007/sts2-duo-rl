"""The companion replay path cannot turn a diagnostic into a score or duplicate an arm."""
import unittest

import act_duel_custom as c
from act_duel_custom import rel,d

SEED = "001E11TEA100"


class Custom(unittest.TestCase):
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
