"""Fast offline protocol and scoring tests without importing numpy, torch, the game, or any client."""
from common0 import *
from registry import CFG,R,ARMS,N,COUNT,EP,params,train_range,PROOF,OUT0
from evaluate0 import name_flags,OFF,MAIN
from score0 import score,make
from metrics0 import paired,showgame,fight_rows,aggregate
import unittest
from copy import deepcopy


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.panel=make_panel("qa-zero-synthetic",3,4,2)
        hashes={k+"_sha256":"1"*64 for k in ("game","host","policy","interface")}
        self.rows=[]
        for i,token in enumerate(self.panel["partitions"]["dev"]):
            r=dict(index=i,seed=token,priority=i%2,trace="2"*64,result="win" if i==2 else "loss",
                reason="WIN" if i==2 else "DEATH",ascension=0,mode="Standard",steps=190,
                characters=["SILENT","SILENT"],method="greedy",split="dev",prefix_actions=0)
            self.rows.append(make(r,self.panel,hashes))

    def fail_case(self,k,v):
        rows=deepcopy(self.rows)
        rows[1][k]=v
        with self.assertRaises((ValueError,RuntimeError)):
            score(rows,self.panel,"dev")

    def test_native(self):
        d=score(self.rows[::-1],self.panel,"dev")
        self.assertEqual((d["team_attempts"],d["wins"],d["rate"]),(4,1,.25))

    def test_modes(self):
        for k,v in (("mode","Dread"),("ascension",10),("ascension",False),("characters",["SILENT"]),
                    ("method","sampled_pass@8"),("split","train"),("trial",1),("n_actors",1)):
            self.fail_case(k,v)

    def test_oracle(self):
        for k in ("forced_hp","auto_gold","auto_single","search","team_votes","hidden","fallback","diagnostic"):
            self.fail_case(k,True)
        self.fail_case("first_priority",0)
        self.fail_case("scheduler","best")
        self.fail_case("shared_policy",False)
        self.fail_case("scope","team")

    def test_outcome(self):
        for code in ("cap","desync","invalid","abort","win"):
            self.fail_case("result",code)
        for k in ("DECISION_CAP","COMBAT_TURN_CAP","OTHER_TRUNCATION","WIN"):
            self.fail_case("reason",k)

    def test_ids(self):
        for k in ("game","host","interface","policy","panel"):
            self.fail_case(k+"_sha256","7"*64)
        self.fail_case("seed",self.panel["partitions"]["train"][0])
        self.fail_case("trace","")
        self.fail_case("index",2)
        self.fail_case("steps",0)

    def test_missing_duplicate(self):
        for xs in (self.rows[:-1],self.rows+[self.rows[0]]):
            with self.assertRaises(RuntimeError):
                score(xs,self.panel,"dev")


class StatisticsTests(unittest.TestCase):
    def test_schedule(self):
        seen=set()
        for rep in R:
            indices=[i for e in range(EP) for i in train_range(rep,e)]
            self.assertEqual(len(set(indices)),COUNT)
            self.assertTrue(seen.isdisjoint(indices))
            seen.update(indices)
        self.assertEqual(len(seen),COUNT*len(R))
        self.assertLess(max(seen),PLAN["train"])

    def test_one_change(self):
        for arm in ("no_status","uniform","old_economy","old_combat"):
            self.assertEqual(len({k for k,v in params(arm).items() if params("focus")[k]!=v}),1)
        for code in OFF:
            origin,cfg=name_flags(code)
            self.assertEqual(origin,MAIN)
            self.assertEqual(sum(cfg.get(k)!=v for k,v in name_flags(MAIN)[1].items())+int("disabled" in cfg),1)

    def test_paired(self):
        def observation(i,d):
            return dict(index=i,seed=str(i),priority=i%2,floor=d)
        x=[observation(0,4),observation(1,7)]
        y=[observation(0,5),observation(1,6)]
        v=paired([x,x],[y,x],metrics=["floor"])["floor"]
        self.assertEqual((v["n_seeds"],v["replicas"],v["change"]),(2,2,0))
        self.assertEqual(v["ci95"],[-.5,.5])
        with self.assertRaises(RuntimeError):
            paired([x],[y[::-1]],metrics=["floor"])

    def test_qa_receipts(self):
        rows=read_rows(EVID/"baseline-qa/first/traces.jsonl.gz")
        g=[showgame(r) for r in rows]
        fs=[v for r in rows for v in fight_rows(r)]
        d=aggregate(g,fs)
        self.assertEqual(d["n"],12)
        self.assertEqual(d["totals"]["steps"],sum(r["steps"] for r in rows))
        self.assertEqual(d["totals"]["four"],sum(r["fights_won"]>=4 for r in rows))
        self.assertEqual(d["totals"]["elite_n"],sum(x["room"]=="Elite" for x in fs))
        self.assertEqual(d["acts"][1]["conditional"]["rate"],None)
        self.assertEqual(d["clear"]["rate"],0)

    def test_broken_receipt(self):
        row=read_rows(EVID/"baseline-qa/first/traces.jsonl.gz")[0]
        for corrupt in ("move","priority","winner","difficulty"):
            r=deepcopy(row)
            if corrupt=="move":
                r["menu"][0]["selected"]=1000
            if corrupt=="priority":
                r["priority"]=1-r["priority"]
            if corrupt=="winner":
                r["fights_won"]+=1
            if corrupt=="difficulty":
                r["ascension"]=10
            with self.assertRaises(RuntimeError):
                showgame(r)

    def test_no_reward(self):
        proof=load(PROOF/"summary.json")
        self.assertTrue(proof["resume"])
        self.assertTrue(all(proof["updated_layers"].values()))
        if proof["zero_reward"] is not None:
            self.assertEqual(proof["zero_reward"]["actor_updates"],0)
        self.assertTrue(max(proof["after"]["power_controls"])>0)
        self.assertTrue(max(proof["masked"]["power_controls"])==0)

    def test_identity(self):
        self.assertEqual(identity(False),load(EVID/"registration.json")["identity"])
        self.assertEqual(panel()["sha256"],load(EVID/"panel.json")["sha256"])


if __name__=="__main__":
    unittest.main()
