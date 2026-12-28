"""Standard-library corruption and partition tests. Synthetic fixtures exist only in memory."""
import copy,unittest
from merge_duo import signature,aggregate,panel,slice_ids,validate,digest
from campaign import config,assignment,REPS,PLAN
from compare_scores import confirmed,compare
from reproduce_duo import match
from replicas_duo import repeats


def fixture(p):
    ids=slice_ids("dev",p,2)
    s=signature("1"*64,"2"*64,"prior","3"*64,"Standard","dev",None)
    rows=[dict(seed=panel()["partitions"]["dev"][i],index=i,trial=0,first_priority=i%2,sampling_pair=None,
               highest_act=1,highest_floor=i%6+1,steps=10,free=6,trace="4"*64,result="loss",reason="DEATH",
               final_fight=2,fights_won=1,bosses_won=0,elites_won=0,seat_steps=[4,6],
               final_kind="COMBAT",end_in_battle=True,final_room="Monster") for i in ids]
    counts=dict(teams=len(ids),wins=0,deaths=len(ids),decisions=len(ids)*10,caps=0,aborts=0,abandoned=0,
                errors=0,debug=0,refused=0,order=0,choice_order=0,unmapped=0,overflows=0,unknown=0)
    obj=dict(identity=s,part=p,parts=2,build=str(7+p)*64,counts=counts,rows=rows)
    return dict(data=obj,sha256=digest(obj))


class Contracts(unittest.TestCase):
    def test_independent_repetitions(self):
        def model(name,extra=0):
            a,b=fixture(0),fixture(1)
            for x in (a,b):
                x["data"]["identity"]["key"]=name
                for r in x["data"]["rows"]:
                    r["highest_floor"]+=extra
                x["sha256"]=digest(x["data"])
            return aggregate([a,b])
        p=model("prior")
        x,y=model("act1-9105",1),model("act1-9104",2)
        a,b=model("full-9104",3),model("full-9105",5)
        paired=repeats([x,y],[a,b])
        self.assertEqual(paired["seeds"],128)
        self.assertEqual(paired["repetition_ids"],[9104,9105])
        self.assertEqual(paired["metrics"]["floor"]["per_replica"],[1,4])
        self.assertEqual(repeats([p],[x,y])["metrics"]["floor"]["change"],1.5)
        for before,after in [([x,y],[a]),([x,x],[a,b]),([p],[x,b]),([x,y],[x,y])]:
            with self.assertRaises(RuntimeError):
                repeats(before,after)

    def test_reproduction(self):
        one,two=fixture(0),fixture(1)
        original=copy.deepcopy(aggregate([one,two]))
        for fixture_doc in (one,two):
            fixture_doc["data"]["build"]="f"*64
            fixture_doc["sha256"]=digest(fixture_doc["data"])
        self.assertTrue(match(original,aggregate([one,two]))["exact"])
        one["data"]["rows"][1]["trace"]="c"*64
        one["sha256"]=digest(one["data"])
        result=match(original,aggregate([one,two]))
        self.assertFalse(result["exact"])
        self.assertEqual(result["divergent_indices"],[1])
        for doc in (one,two):
            doc["data"]["identity"]["policy_sha256"]="e"*64
            doc["sha256"]=digest(doc["data"])
        with self.assertRaises(RuntimeError):
            match(original,aggregate([one,two]))

    def test_cross_build(self):
        a,b=fixture(0),fixture(1)
        r=aggregate([b,a])
        self.assertEqual(len(r["rows"]),128)
        self.assertEqual(r["report"]["events"],1280)
        self.assertEqual(r["report"]["successful_seeds"],0)
        self.assertNotEqual(*r["builds"])
        self.assertEqual(confirmed(r),r)
        self.assertEqual(compare([r],[r])["metrics"]["floor"]["change"],0)
        r["rows"][0]["highest_floor"]+=1
        with self.assertRaises(RuntimeError):
            confirmed(r)

    def test_reject(self):
        a,b=fixture(0),fixture(1)
        for bad in ([],[a],[a,a],[a,b,a]):
            with self.assertRaises(RuntimeError):
                aggregate(bad)
        for k,v in (("policy_sha256","c"*64),("host_sha256","c"*64),("mode","Dread"),("search",True),
                    ("panel_sha256","c"*64),("campaign","c"*64),("key","act1-9101")):
            x=copy.deepcopy(a)
            x["data"]["identity"][k]=v
            x["sha256"]=digest(x["data"])
            with self.assertRaises(RuntimeError):
                aggregate([x,b])
        for k,v in (("seed","X"*12),("first_priority",1),("reason","CAP"),("trial",1),("index",1)):
            x=copy.deepcopy(a)
            x["data"]["rows"][0][k]=v
            x["sha256"]=digest(x["data"])
            with self.assertRaises(RuntimeError):
                validate(x)
        a["data"]["counts"]["errors"]=1
        with self.assertRaises(RuntimeError):
            validate(a)
        a["sha256"]=digest(a["data"])
        with self.assertRaises(RuntimeError):
            validate(a)

    def test_aggregate_partition(self):
        for n in range(1,65):
            groups=[slice_ids("dev",i,n) for i in range(n)]
            self.assertEqual(sorted(sum(groups,[])),list(range(128)))
            self.assertTrue(all(2*sum(i%2 for i in g)==len(g) for g in groups))

    def test_paired_arms(self):
        fields=(("plain","gate","gate"),("plain","gauss","hl"),("plain","decouple","stale"),
                ("decouple","higher","high"),("retry0","sil","sil"),("crn0","rloo","alpha"),
                ("dread","mixed","mode"))
        for left,right,only in fields:
            a,b=config(left),config(right)
            self.assertEqual({k for k in a if a[k]!=b[k]},{"name",only})
            for e in range(a["epochs"]):
                self.assertEqual([j[1:] for j in assignment(a,9101,e)],[j[1:] for j in assignment(b,9101,e)])

    def test_split_training(self):
        seen=set()
        for rep in REPS:
            for arm in ("act1","full","mixed","plain","smoke"):
                cfg=config(arm)
                for e in range(cfg["epochs"]):
                    jobs=assignment(cfg,rep,e)
                    ids=[i for _,i,_ in jobs]
                    self.assertEqual(len(ids),cfg["teams"])
                    self.assertTrue(seen.isdisjoint(ids))
                    self.assertEqual(len(ids),len(set(ids)))
                    seen.update(ids)
                    if arm=="mixed":
                        self.assertEqual(sum(m=="Dread" for m,i,k in jobs),8)
        self.assertLess(max(seen),PLAN["per_replica"]*len(REPS))


if __name__=="__main__":
    unittest.main()
