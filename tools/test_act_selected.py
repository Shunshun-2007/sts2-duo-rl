"""Development rows only. No access to either test ledger is needed by these checks."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import act_selected as m
import act_selected_stats as stats
from act_base import digest,load,BATCH


def fixtures(panel):
    old = load(m.bank.OUT/"dev.json")["groups"][m.C]
    g = dict(rows=old["rows"][:BATCH],batches=old["batches"][:1])
    source = dict(id="source",split="test",selected={},edges={},
                  groups={k:g for k in m.REUSE[panel].values()})
    doc = dict(id="supplement",split=panel,selected=dict(base=m.first.content(source)),
               groups={k:deepcopy(g) for k in m.missing(panel)},
               edges={a+"|"+b:[None]*BATCH for a,b,r in m.EDGES})
    doc["digest"] = digest(doc)
    return source,doc,[r["team"]["seed"] for r in g["rows"]]


class Selected(unittest.TestCase):
    def test_policy(self):
        models = {mode:{room:{"384":mode+room} for room in m.bank.ROOMS} for mode in (m.rel.ABS,m.rel.BOTH)}
        choice = {mode:{room:"384" for room in m.bank.ROOMS} for mode in models}
        choice["winner"] = m.rel.BOSS
        actions = {k:m.policy(k,models,choice) for k in m.ARMS}
        self.assertEqual(actions[m.C],({},()))
        self.assertEqual(actions[m.E],({"Elite":"absoluteElite"},()))
        self.assertEqual(actions[m.B],({"Boss":"relative-bothBoss"},("Boss",)))
        self.assertEqual(actions[m.W],({**actions[m.E][0],**actions[m.B][0]},("Boss",)))
        self.assertEqual(actions[m.A][1],())
        self.assertEqual(m.missing("duel"),(m.B,m.W))
        self.assertEqual(m.missing("relative"),(m.E,m.B))
        with self.assertRaises(RuntimeError):
            m.policy(m.W,models,dict(choice,winner=m.rel.BOTH))

    def test_identity_and_coverage(self):
        for panel in m.REUSE:
            ref,doc,seeds = fixtures(panel)
            with patch.object(m,"tokens",return_value=seeds):
                rows = m.validate(doc,panel,"supplement",ref)
                self.assertEqual(set(rows),set(m.ARMS))
                estimates = stats.compare(rows)
                self.assertEqual(len(estimates),10)
                self.assertTrue(all(x["diff"]==0 and x["holm"]==1 for x in estimates))
                with self.assertRaises(RuntimeError):
                    stats.pool({k:rows for k in m.REUSE})
                with self.assertRaises(RuntimeError):
                    m.validate(doc,panel,"supplement",dict(ref,id="other"))
                bad = deepcopy(doc)
                bad.pop("digest")
                bad["groups"][m.B]["batches"][0][0]["decisions"]+=1
                bad["digest"] = digest(bad)
                with self.assertRaises(RuntimeError):
                    m.validate(bad,panel,"supplement",ref)
                other = deepcopy(doc)
                other.pop("digest")
                other["edges"].pop(m.A+"|"+m.W)
                other["digest"] = digest(other)
                with self.assertRaises(RuntimeError):
                    m.validate(other,panel,"supplement",ref)

    def test_no_double_counting(self):
        doc,_,seeds = fixtures("duel")
        rows = doc["groups"][m.C]["rows"]
        inputs = {}
        for label in m.REUSE:
            inputs[label] = {k:deepcopy(rows) for k in m.ARMS}
            for group in inputs[label].values():
                for r in group:
                    r["team"]["seed"] = label+r["team"]["seed"]
        def fake(key):
            return [key+seed for seed in seeds]
        with patch.object(m,"tokens",side_effect=fake),patch.object(m,"CHUNKS",BATCH):
            self.assertEqual(len(stats.pool(inputs)[m.W]),2*BATCH)
            self.assertEqual([g["gain"] for g in stats.blocks(inputs)],[0,0])
            inputs["duel"][m.W].reverse()
            with self.assertRaises(RuntimeError):
                stats.pool(inputs)


if __name__=="__main__":
    unittest.main()
