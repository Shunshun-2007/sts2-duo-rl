"""Standard library contract regressions. Synthetic fixtures never enter score reports or training."""
import copy
import unittest
from aggregate import intervals,timing_check
from metrics import wins,compare,summary
import eval_stats
from audit_run import check
from integrity import STATUS
from project import load,HERE
from duo_eval import verify_panel,make_panel,QA,wire_id


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load(HERE/"config.json")
        self.panel=make_panel("duo-contract-test",24,6,3)
        self.row=dict(index=0,seed=self.panel["partitions"]["dev"][0],priority=0,split="dev",
                      method="sample",result="team_death",first_floor=2,prefix_actions=5,
                      start_hp=[56,56],end_hp=[0,0],rounds=11,seats=[25,16],choices=[16,14],
                      plays=[10,9],ends=[7,6],opening="1"*64,trace="2"*64,wall_s=1.0,
                      opening_s=.1,host_combat_s=.3,project_s=.2,actor_s=.4)
        self.left=dict(rows=[self.row],interface="abc",panel=self.panel["sha256"],scope="heldout",
                       method="sample",sampling_root=859691)

    def test_panels(self):
        c=self.cfg
        p=verify_panel(make_panel(c["panel_namespace"],c["train_size"],c["dev_size"],c["test_size"]))
        all_ids=[wire_id(v) for name,group in p["partitions"].items() for v in group]
        self.assertEqual(len(all_ids),len(set(all_ids)))
        self.assertTrue(all(i not in QA for i in all_ids))

    def test_one_team_not_two(self):
        s=check([self.row],"dev",[0],"sample",self.panel)
        self.assertEqual((s["teams"],s["combat_events"],s["eligible"],s["forced"]),(1,41,30,11))
        with self.assertRaises(RuntimeError): summary([self.row,self.row])
        for label in ("timeout","first_loss","truncated","fault",None):
            with self.assertRaises(RuntimeError): wins([dict(self.row,result=label)])

    def test_opening_pair(self):
        right=copy.deepcopy(self.left)
        right["rows"][0].update(result="first_win",end_hp=[47,23])
        ans=compare(self.left,right)
        self.assertEqual((ans["improved"],ans["regressed"],ans["mean_team_hp_change"]),(1,0,70))
        for key,val in [("index",1),("priority",1),("opening","3"*64),("first_floor",3),
                        ("start_hp",[55,56]),("seed","abc")]:
            with self.assertRaises(RuntimeError):
                compare(self.left,dict(right,rows=[dict(right["rows"][0],**{key:val})]))
        for k in ("sampling_root","interface","scope","method","panel"):
            with self.assertRaises(RuntimeError): compare(self.left,dict(right,**{k:"drift"}))

    def test_seat_counts(self):
        for k,v in [("priority",1),("seats",[25]),("choices",[26,14]),("split","test"),
                    ("trace",""),("method","greedy"),("end_hp",[-1,0])]:
            with self.assertRaises(RuntimeError):
                check([dict(self.row,**{k:v})],"dev",[0],"sample",self.panel)

    def test_censoring_does_not_create_a_death(self):
        token=self.panel["partitions"]["dev"][1]
        paused=dict(self.row,result="decision_cap",index=1,priority=1,seed=token,terminal=False,
                    seats=[1010,1033],end_hp=[0,47],rounds=423)
        with self.assertRaises(RuntimeError): wins([paused])
        a=check([self.row,paused],"dev",range(2),"sample",self.panel)
        self.assertEqual((a["teams"],a["team_deaths"],a["first_wins"],a["unresolved"]),(2,1,0,1))
        self.assertEqual(a["unlimited_bounds"],[0.,.5])
        self.assertEqual(a["end_team_hp"],0)
        with self.assertRaises(RuntimeError):
            eval_stats.summary([self.row,dict(paused,prefix_actions=4)])
        init=dict(self.left,rows=[self.row,paused])
        end=dict(self.left,rows=[self.row,dict(paused,result="first_win",end_hp=[30,10])])
        d=eval_stats.compare(init,end)
        self.assertEqual(d["unresolved_pair_indices"],[1])
        self.assertEqual(d["resolved_pairs"]["n"],1)
        self.assertEqual(d["resolved_pairs"]["change_b_minus_a"],0)
        self.assertEqual(d["change_b_minus_a"],.5)

    def test_common_resolved_seeds(self):
        d=intervals([[1,None,0],[None,0,1]],replicates=200)
        self.assertEqual((d["unique_seeds"],d["mean"]),(1,.5))

    def test_population(self):
        r=intervals([[1,0,-1,0],[-1,0,1,0]],replicates=200)
        self.assertEqual(r["unique_seeds"],4)
        self.assertEqual(r["paired_bootstrap95"],[0.,0.])
        self.assertEqual(timing_check([]),{})
        with self.assertRaises(RuntimeError): intervals([[1],[1,2]])

    def test_host_counter(self):
        ok=("serve done: exit 0, 2 episodes (0 win, 0 loss, 0 truncated, 0 aborted, 1 abandoned), "
            "120 decisions, 0 errors, debug episodes 0, debug RESETs refused 0, 2 s wall, "
            "order violations 0, choice order 0, unmapped refs 0, overflows 0, UNK lookups 0")
        self.assertIsNotNone(STATUS.search(ok))
        for prior,next_ in [("0 errors","1 errors"),("0 aborted","1 aborted"),
                            ("unmapped refs 0","unmapped refs 1"),("exit 0","exit 1"),
                            ("debug episodes 0","debug episodes 1")]:
            self.assertIsNone(STATUS.search(ok.replace(prior,next_)))


if __name__=="__main__":
    unittest.main(verbosity=2)
