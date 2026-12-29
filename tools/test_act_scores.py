"""Public score invariants and tamper tests with synthetic QA rows. No game artifacts needed."""
from copy import deepcopy
import unittest
from act_base import token, digest, BATCH, SIZES, seeds
from act_eval import validate, compare_prefixes
from act_proof import zero_id, verify_delta
from act_plan import climb_ids, scout_ids, EPOCHS, MAX_SCOUT, STREAMS, BANK
from act_scores import conditioned, aligned, clean, totals, INTS, TEXT


def example(i):
    x = {**dict.fromkeys(INTS,0),**dict.fromkeys(TEXT,"")}
    x.update(index=i,seed=token("qa",i),priority=i%2,trace=digest(["fixture",i]),
             floor=7,battles=3,steps=99,outcome="normal")
    if i in (0,1):
        x.update(boss=1,boss_read=1,battles=6,floor=16,four=1,outcome="boss",boss_hp=90,boss_turns=5,
                 boss_prefix=digest(["first",i]),boss_enemy="FIXTURE")
    if i==1:
        x.update(boss_win=1,enter=1,fight2=1,a2_prefix=digest(["second",i]),a2_enemy="MONSTER",floor=18,
                 outcome="normal",battles=7)
    return x


class Tests(unittest.TestCase):
    def setUp(self):
        self.a = [example(i) for i in range(BATCH)]
        self.b = deepcopy(self.a)
        self.b[0].update(boss_win=1,enter=1,fight2=1,a2_prefix=digest(["second",0]),a2_enemy="MONSTER",
                         outcome="elite",floor=18,battles=7,trace=digest(["B",0]))
        self.e = deepcopy(self.b)
        self.e[1].update(one2=1,battles=8,floor=19,trace=digest(["E",1]))

    def test_alignment(self):
        compare_prefixes({"G-9901":self.a,"B-9901":self.b,"E-9901":self.e})
        c = conditioned(self.a,self.b,"boss")
        self.assertEqual(c["n"],2)
        self.assertEqual(c["effects"]["enter"]["change"],.5)
        masked = deepcopy(self.a)
        masked[0].update(boss_read=0,boss_left=0)
        check = conditioned(masked,self.b,"boss")
        self.assertEqual(check["effects"]["boss_left"]["n_seeds"],1)
        self.assertEqual(check["effects"]["enter"]["n_seeds"],2)
        self.assertEqual(conditioned(self.b,self.e,"early")["effects"]["one2"]["change"],.5)
        self.assertEqual(totals(self.e)["one2"],1)
        for i,key in ((0,"boss_prefix"),(1,"a2_prefix"),(2,"trace")):
            x = deepcopy(self.e)
            x[i][key] = digest("wrong")
            with self.assertRaises(RuntimeError):
                aligned(self.b,x,"early")

    def test_scores(self):
        mark = dict(design=dict(split="qa",teams=BATCH,models={"base":{}}),identity="local")
        for rows in (self.a,self.b,self.e):
            raw = dict(id="local",key="base",rows=rows,native=[clean(rows)])
            validate(dict(**raw,digest=digest(raw)),mark,"base")
        for tamper in (lambda z:z["rows"].reverse(),lambda z:z["native"][0].update(errors=1),
                       lambda z:z["native"][0].update(teams=BATCH-1),lambda z:z["rows"][3].update(one2=1),
                       lambda z:z["rows"][1].update(priority=0),lambda z:z["rows"][3].update(steps=1),
                       lambda z:z["rows"][4].update(seed="wrong")):
            item = deepcopy(raw)
            tamper(item)
            item["digest"] = digest(item)
            with self.assertRaises(RuntimeError):
                validate(item,mark,"base")

    def test_actor(self):
        a = dict(model=zero_id(),card=[0.]*1024,weights=[0.]*102)
        self.assertEqual(verify_delta(a),zero_id())
        for bad in (1.,float("nan"),float("inf")):
            a["weights"][20] = bad
            with self.assertRaises(RuntimeError):
                verify_delta(a)

    def test_contrasts(self):
        from act_report import calculate,brief,table
        cases = dict(base=self.a,potion=self.a,card=self.a,merged=self.a)
        for rep in STREAMS:
            for k,seq in (("G",self.a),("B",self.b),("E",self.e)):
                cases[f"{k}-{rep}"] = seq
        report = calculate(cases,STREAMS)
        self.assertEqual(report["effects"]["E-merged"]["enter"]["n_seeds"],BATCH)
        self.assertEqual(report["effects"]["E-merged"]["enter"]["change"],1/BATCH)
        self.assertEqual(report["effects"]["E-B"]["enter"]["change"],0)
        self.assertEqual(report["effects"]["interaction"]["enter"]["change"],0)
        self.assertEqual(len(table(cases).splitlines()),1+BATCH*len(cases))
        self.assertIn("通过率",brief(report,BATCH,STREAMS))

    def test_partition(self):
        nums = list(range(BANK))
        for rep in STREAMS:
            for j in range(EPOCHS["climb"]):
                nums.extend(climb_ids(rep,j))
            for j in range(MAX_SCOUT//BATCH):
                nums.extend(scout_ids(rep,j))
        self.assertEqual(len(set(nums)),len(nums))
        self.assertLess(max(nums),SIZES["train"])
        self.assertEqual(len(seeds()["partitions"]["dev"]),SIZES["dev"])
        from act_prep_spec import schedule_check
        from act_continue import assignment,ROUNDS
        prepared = schedule_check()
        for epoch in range(ROUNDS["climb"]):
            nums.extend(assignment(epoch))
        self.assertEqual(len(set(nums+prepared)),len(nums)+len(prepared))
        self.assertLess(max(prepared),SIZES["train"])

    def test_preparations(self):
        from act_prep_report import calculate,KEY,BOTH,CAMP,DECK
        from act_prep_spec import ITEMS,WIDTH,BUCKETS,initial,validate_weights
        r = calculate({KEY:self.a,BOTH:self.b,CAMP:self.a,DECK:self.b})
        self.assertEqual(r["effects"]["两项合计"]["enter"]["change"],1/BATCH)
        self.assertEqual(r["effects"]["两项交互"]["enter"]["change"],0)
        self.assertEqual(r["changes"]["只改选牌"],dict(added=1,lost=0,changed=1))
        d = dict(params=dict(card=[0.]*ITEMS,weights=[[0.]*WIDTH for _ in range(BUCKETS)]),model=initial())
        validate_weights(d)
        d["params"]["card"][2] = .1
        d["model"] = digest(d["params"])
        with self.assertRaises(RuntimeError):
            validate_weights(d)

    def test_sil(self):
        from act_rescue_report import calculate
        groups = {"long-E":self.a,"sil-B":self.b,"sil-E":self.e,
                  "ready-both":self.a,"ready-sil-B":self.b,"ready-sil-E":self.e}
        report = calculate(groups)
        self.assertEqual(report["matched"]["sil-B"]["n"],2)
        self.assertEqual(report["matched"]["sil-B"]["better"],1)
        self.assertEqual(report["effects"]["ready-sil-B_ready-both"]["enter"]["change"],1/BATCH)
        self.assertEqual(report["effects"]["sil-E_sil-B"]["enter"]["change"],0.)
        groups["sil-B"] = deepcopy(self.b)
        groups["sil-B"][1]["boss_hp"] += 1
        with self.assertRaises(RuntimeError):
            calculate(groups)

    def test_repeatability(self):
        from act_stability import exact,replicate,switches
        self.assertEqual(exact(0,5),.0625)
        self.assertEqual(exact(5,0),.0625)
        self.assertEqual(exact(1,1),1.)
        self.assertEqual(replicate({"a":self.a,"b":self.b,"c":self.e},("a","b","c"),"enter"),
                         [BATCH-2,0,1,1])
        self.assertEqual(switches(self.a,self.b,"boss")["gained"],1)
        self.assertIsNone(switches(self.b,self.e,"early")["p"])

    def test_seats(self):
        from act_twin import header,WIRE
        msg = dict(wire=WIRE,seat=0,seq=7,counts=[1,3],local={"stage":0},phase="boss")
        header(msg,0,7)
        for phase in ("offer","camp","shop"):
            header(dict(msg,phase=phase,local={"stage":1}),0,7)
            with self.assertRaises(RuntimeError):
                header(dict(msg,phase=phase),0,7)
        for change in (dict(seat=1),dict(seq=8),dict(seed=5),dict(phase="future"),dict(counts=[1]),
                       dict(local={"stage":1})):
            with self.assertRaises(RuntimeError):
                header(dict(msg,**change),0,7)


if __name__=="__main__":
    unittest.main()
