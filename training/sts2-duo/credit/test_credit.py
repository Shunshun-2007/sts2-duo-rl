"""Game-free protocol and credit tests. No synthetic record enters any result."""
from base import (PLAN,S,E,ARMS,REPS,GB,K,HOME,GATE,PICK,ROUTE,scope,
                  OUT,check_prior,history_checks,panel,digest,require,cases)
from assign import credit,value,labels,same_prefix,first_divergence
from effects import contrast,cluster,CONTRASTS,changed_type,bootstrap
import unittest
import copy
import math
from statistics import mean


def example(cell):
    """Artificial truth table. The label depends on pick alone."""
    i,j,k = (cell>>s&1 for s in range(3))
    m = [dict(seat=0,floor=2,kind="REWARD",choices=[GATE,"PROCEED"],selected=i),
         dict(seat=0,floor=2,kind="CARD_REWARD",
              choices=[PICK+"A+0",PICK+"B+0","SKIP"],selected=j),
         dict(seat=1,floor=2,kind="MAP",choices=[ROUTE+"Monster/3,1",ROUTE+"Unknown/3,3"],selected=k)]
    return dict(seed="unit",priority=0,index=0,cell=cell,split="qa",method="sample",
                prefix_actions=4,opening="1"*64,first="3"*64,trace=digest(m),
                counts=[[1,0],[2,1],[0,1]],choices=[[1,0],[2,1],[0,1]],accepted=5,
                first_hp=[60,60],starts=[dict(step=4,floor=2,enemies=["a"]),
                                          dict(step=8,floor=3,enemies=["b"])],
                b1_decks=[[],[]],b2_decks=[[str(j)],[]],end_hp=[10*j,10*j],
                menu=m,repeats=[],targets=[[a,a,-.7,0] for a in range(3)],wins=1+j,
                result="two_wins" if j else "team_death")


class Contract(unittest.TestCase):
    def test_registry(self):
        check_prior()
        self.assertEqual(len(history_checks()),5)
        self.assertGreaterEqual(len(panel()["partitions"]["train"]),len(REPS)*GB)
        self.assertEqual((PLAN["dev"]-PLAN["preview"],PLAN["test"]),(256,2000))

    def test_budget(self):
        self.assertEqual((K,len(REPS),GB*K),(8,3,768))
        self.assertEqual(set((a["paired"],a["history"]) for a in ARMS.values()),
                         {(0,0),(1,0),(0,1),(1,1)})
        self.assertEqual(len(list(cases())),29)
        self.assertEqual({k if r is None else k.rsplit("-",1)[0] for k,a,r,v in cases()},
                         {p for _,a,b in CONTRASTS for p in (a,b)})

    def test_target_boundaries(self):
        self.assertEqual(scope("REWARD",[GATE,"GOLD","PROCEED"]),(0,[True,False,False]))
        self.assertEqual(scope("CARD_REWARD",["SKIP",PICK+"A",PICK+"B"]),(1,[False,True,True]))
        self.assertEqual(scope("MAP",[ROUTE+"Shop",ROUTE+"Unknown","X"]),(2,[True,True,False]))
        for kind,actions in [("SHOP",[PICK+"X","PASS"]),("EVENT",[GATE,"PASS"]),("MAP",[ROUTE+"A"]),
                             ("MAP",[ROUTE+"A","WAIT"]),("REWARD",["GOLD","PROCEED"]),
                             ("COMBAT",[PICK+"C","SKIP"]),("CARD_REWARD",[PICK+"X"])]:
            self.assertEqual(scope(kind,actions),(-1,[False]*len(actions)))


class Credit(unittest.TestCase):
    def test_folded_return(self):
        self.assertAlmostEqual(value(0,0),.9)
        self.assertAlmostEqual(value(24,32),.825)
        self.assertAlmostEqual(credit(0,1,.9,True),-.98)
        self.assertAlmostEqual(credit(1,0,.9,True),.82)
        self.assertAlmostEqual(credit(0,1,.9,False),-.9)
        self.assertAlmostEqual(credit(1,1,.9,True),.02)

    def test_factorial(self):
        rows = list(map(example,range(K)))
        a,s = labels(rows,0,0,"paired_h")
        self.assertEqual(s["discordant"],[0,4,0])
        self.assertEqual(s["active"],[0,8,0])
        self.assertEqual(s["changed"],[4,4,4])
        self.assertEqual(s["mixed"],1)
        self.assertEqual(s["actions"],[[8,0],[8,0],[0,8]])
        for i in range(K):
            y = (i>>1)&1
            self.assertAlmostEqual(a[i][1],.82 if y else -.98)
            self.assertAlmostEqual(a[i][0],.02 if y else -.18)
            self.assertAlmostEqual(a[i][2],a[i][0])

    def test_mc_and_history(self):
        rows = list(map(example,range(K)))
        a,_ = labels(rows,0,0,"mc_h")
        b,_ = labels(rows,0,0,"mc_0")
        self.assertEqual(a,b)
        for c in a:
            self.assertEqual(len(set(c)),1)
        self.assertEqual(labels(rows,12,20,"paired_h"),labels(rows,12,20,"paired_0"))

    def test_bad_data(self):
        rows = list(map(example,range(K)))
        for seq in (rows[:-1],rows[::-1],rows+rows,rows[:7]+rows[:1]):
            with self.assertRaises(RuntimeError):
                labels(seq,0,0,"paired_h")
        for key,d in (("first","0"*64),("priority",1),("method","greedy"),("targets",[]),
                      ("split","dev"),("result","decision_cap"),("seed","other")):
            bad = copy.deepcopy(rows)
            bad[4][key]=d
            with self.assertRaises(RuntimeError):
                labels(bad,0,0,"paired_h")

    def test_wrong_branch(self):
        rows = list(map(example,range(K)))
        for r in rows:
            i = r["cell"]
            r["menu"][0]["selected"]=(i>>2)&1
        with self.assertRaises(RuntimeError):
            labels(rows,0,0,"paired_h")

    def test_unanimous(self):
        rows = list(map(example,range(K)))
        for r in rows:
            r.update(wins=2,result="two_wins")
        adv,s = labels(rows,0,0,"paired_h")
        self.assertEqual(s["mixed"],0)
        self.assertTrue(all(abs(v-.02)<1.e-10 for a in adv for v in a))

    def test_label_estimand(self):
        # Enumerate two independent binary draws analytically. A baseline from
        # the other draw cannot change the expected score-function gradient.
        for p in (.12,.5,.83):
            for paired in (True,False):
                ans = sum((p if y else 1-p)*(p if z else 1-p)*(y-p)*credit(y,z,.7,paired)
                          for y in (0,1) for z in (0,1))
                self.assertAlmostEqual(ans,p*(1-p))


class Analysis(unittest.TestCase):
    def test_unpadded(self):
        from single_check import Single
        calls = []
        actor = Single(lambda qs: calls.append(len(qs)) or [n+1 for n in qs])
        self.assertEqual(actor([2,5,7,10]),[3,6,8,11])
        self.assertEqual(calls,[1,1,1,1])
        self.assertEqual(actor.forwards,4)

    def test_strict_trace(self):
        from trace_guard import observed
        a = example(0)
        b = copy.deepcopy(a)
        b["trace"]="a"*64
        with self.assertRaises(RuntimeError):
            observed(a,b)

    @unittest.skipUnless((OUT/"numeric/greedy-77").exists(),"requires original paired replay files")
    def test_frame_verification(self):
        from trace_guard import verify_marks,observed,verify,FILES
        from base import load
        proof,known = verify()
        a,b = known.values()
        self.assertEqual(proof["steps"],39)
        self.assertIsNone(observed(a,b))
        fake = copy.deepcopy(a)
        fake["end_hp"]=[24,45]
        with self.assertRaises(RuntimeError):
            observed(fake,b)
        x,y = [load(OUT/"numeric/greedy-77"/f/"replay.json")["marks"] for f in FILES]
        y[38]["frame"]="0"*64
        with self.assertRaises(RuntimeError):
            verify_marks(x,y)

    def test_crossover(self):
        from crossover import terms,origins,seeds
        for k in range(16):
            a,b,c,d = [(k>>j)&1 for j in range(4)]
            result = terms(a,b,c,d)
            self.assertEqual(result["cards"]+result["route"],d-a)
            self.assertEqual(result["interaction"],(d-b)-(c-a))
        self.assertEqual(terms(0,1,0,1)["route"],1.)
        self.assertEqual(terms(0,1,0,1)["cards"],0.)
        self.assertEqual(terms(0,0,1,1)["cards"],1.)
        self.assertEqual(origins("mp",4801),["mc_h-4801","mc_h-4801","paired_h-4801"])
        self.assertEqual(origins("pm",4801),["paired_h-4801","paired_h-4801","mc_h-4801"])
        self.assertEqual(len(set(seeds()[288:])),256)

    def test_loop_erasure(self):
        from loop_correction import keep_indices,panel as loop_panel
        self.assertEqual(keep_indices(["R","P","R","P","R","finish"],[0]*6),{4,5})
        self.assertEqual(keep_indices(["R","P","R"],[0,1,0]),{0,1,2})
        self.assertEqual(keep_indices(["A","B","C","B","C","D","C","A","Z"],[1]*9),{7,8})
        self.assertEqual(keep_indices([],[]),set())
        self.assertEqual(keep_indices(["X","Y","Y"],[0,1,1]),{0,2})
        self.assertEqual(len(loop_panel()["partitions"]["dev"]),128)

    def test_loop_targets(self):
        from loop_correction import fit_model,CFG
        menus = [dict(seat=0,choices=["x","y"],selected=j) for j in [0,0,0,0,1]]
        obs = [dict(key="P",i=i,counts=c,z=[1.,0.]) for i,c in [(1,[0,0]),(3,[1,0])]]
        row = dict(split="train",method="greedy",result="two_wins",wins=2,menu=menus,
                   targets=[[1,1],[3,1]],repeats=[[2,1,1],[3,1,1],[4,2,0]])
        n = CFG["train_n"]
        src = dict(rows=[row]*n,observations=[obs]*n)
        self.assertEqual(fit_model(src,[list("RPRPR")]*n)["eligible"],0)
        row["repeats"].pop()
        self.assertEqual(fit_model(src,[list("RPRPF")]*n)["eligible"],n)
        with self.assertRaises(RuntimeError):
            fit_model(src,[list("RPRPR")]*n)

    def test_scalar_grad(self):
        from exit_fit import loss_grad,disjoint
        self.assertEqual(len(disjoint()["partitions"]["dev"]),128)
        terms = [[([-.5,.3],[3,0],1),([3.,0.],[2,0],1)],[([0.,.2],[0,4],1)]]
        for w in (-1.,0.,.42):
            p = loss_grad(terms,w+1e-5)[0]
            m = loss_grad(terms,w-1e-5)[0]
            self.assertAlmostEqual(loss_grad(terms,w)[1],(p-m)/2e-5,places=7)

    def test_scalar_fit(self):
        from exit_fit import calibrate,CFG
        rows = [dict(split="train",method="greedy",result="two_wins",wins=2,
                    targets=[[0,1],[1,1]],menu=[dict(seat=0,choices=["a","b"],selected=j)
                    for j in (0,1)]) for _ in range(CFG["train_n"])]
        obs = [[dict(key="q",i=0,counts=[0,0],z=[1.,0.]),
                dict(key="q",i=1,counts=[1,0],z=[0.,1.])] for _ in rows]
        fit = calibrate(rows,obs)
        self.assertTrue(fit["delta"]<0 and fit["objective_before"]>fit["objective_after"])
        for r in rows:
            r.update(wins=1,result="team_death")
        self.assertEqual(calibrate(rows,obs)["delta"],0)
        obs[0][1]["counts"]=[0,0]
        with self.assertRaises(RuntimeError):
            calibrate(rows,obs)

    def test_all_outcome_cubes(self):
        from factorial import spectrum
        for flags in range(256):
            y = [(flags>>j)&1 for j in range(8)]
            s,d = spectrum(y)
            self.assertEqual(sum(s),sum(y)*(8-sum(y)))
            self.assertEqual(d,[sum(y[i]!=y[i^k] for i in range(8) if not (i&k)) for k in (1,2,4)])

    def test_history_cycle(self):
        from history_probe import cycle
        row = example(0)
        row.update(result="decision_cap")
        self.assertEqual(cycle(row),"other_cap")
        row["menu"] = [dict(seat=1,selected=0,choices=[m]) for m in (GATE,"ALT/SKIP")]*11
        row["repeats"] = [[i,i//2,i//2] for i in range(2,22)]
        self.assertEqual(cycle(row),"open_skip_loop")
        row["repeats"].pop()
        self.assertEqual(cycle(row),"other_cap")

    def test_compact_equality(self):
        from records import compact
        r = example(2)
        for k in ("targets","menu"):
            r[k] = r[k]*200
        r["repeats"] = [[1,2,3]]*200
        small = compact(copy.deepcopy(r))
        self.assertEqual(r,small)
        self.assertEqual(r["targets"][-1],small["targets"][-1])

    def test_cluster(self):
        g = [[1,0,-1,0],[1,0,0,0],[0,0,-1,0]]
        q = cluster(g)
        self.assertEqual((q["n"],q["any_difference"],q["mean"]),(4,2,0))
        self.assertEqual(bootstrap([0]*20)["degenerate"],True)
        self.assertEqual(cluster(g),cluster(g))

    def test_censoring(self):
        a,b = example(0),example(2)
        a.update(result="decision_cap")
        d,_ = contrast([(1,[a],[b])],"pick")
        self.assertEqual(d["identified"],[0.,1.])
        self.assertEqual(d["outcomes"]["censored"],1)
        self.assertIsNone(d["complete"])

    def test_pick_identity(self):
        a,b = example(0),example(2)
        d,c = contrast([(1,[a],[b])],"pick")
        self.assertEqual((d["delta"]["mean"],d["types"]["pick_identity_plus"]),(1,1))
        self.assertEqual(c[0]["kind"],"CARD_REWARD")
        self.assertEqual(d["exposure"],dict(teams=1,changed=1))
        self.assertEqual(first_divergence(a,b),1)


if __name__=="__main__":
    unittest.main(verbosity=2)
