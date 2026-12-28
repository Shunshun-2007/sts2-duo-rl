"""CPU numerical checks with synthetic arrays only. No native game and no real training."""
import unittest
from registry import *
from objectives import advantage
from restricted import restrict_logits
from visible import ECON,ACTIONS,RES,BASIC,EXTRA
from agent0 import torch,np,runtime
from metrics0 import paired


class Numeric(unittest.TestCase):
    def setUp(self):
        self.y=np.array([[0,.30,.6,.25,int(i&1!=0),int(i&2!=0),1,-1,1] for i in range(4)]+
                [[0,.10,.2,-.3,0,0,1,-1,1],[0,.2,.6,.5,1,1,1,-1,0],
                 [0,.20,.7,1.,0,0,0,0,1],[0,.2,.7,0.,0,0,0,0,1]],dtype=np.float32)
        self.v=np.zeros((len(self.y),3),np.float32)

    def test_fight_priority(self):
        a,w,_=advantage(self.y,self.v,params("focus"),.8)
        b,u,_=advantage(self.y,self.v,params("uniform"),.8)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(u,1)
        np.testing.assert_allclose(w[:5]/w[0],[1,2,2.5,3.5,1])
        np.testing.assert_allclose(w[5:],1)
        self.assertAlmostEqual(float(w[:5].mean()),1,6)
        self.assertEqual(a[5],0)
        self.assertGreater(a[6],a[7])
        self.assertLess(a[4],0)

    def test_no_win_no_learning_and_single_win(self):
        for scale in (1.,.65):
            a,_,_=advantage(self.y,self.v,params("win_only"),scale)
            np.testing.assert_allclose(a,0)
            won=self.y.copy()
            won[0,0]=1
            b,_,_=advantage(won,self.v,params("win_only"),scale)
            self.assertEqual(b[0],3)
            self.assertLess(b[1],0)
            self.assertEqual(b[5],0)
            self.assertTrue(np.isfinite(b).all())
            np.testing.assert_array_equal(b[-2:],0)

    def test_terminal_credit_not_annealed(self):
        self.y[1,0]=1
        cfg=params("focus")
        cfg["aux"]=False
        v1=advantage(self.y,self.v,cfg,1.)[0]
        v2=advantage(self.y,self.v,cfg,.65)[0]
        np.testing.assert_array_equal(v1,v2)
        self.assertGreater(v1[1],0.)

    def test_reward_scores(self):
        base=torch.tensor([[1.,3.,5.,7.,9.,0.] for _ in range(5)])
        z=base+torch.tensor([[3.,2.,-.5,-.3,2.,-1.e9]])
        mask=torch.tensor([[1,1,1,1,1,0],[1,1,0,0,0,0],[0,0,1,1,1,0],[1,1,1,1,1,0],[1,0,0,0,0,0]],dtype=torch.bool)
        x=torch.zeros(5,6,RES)
        x[...,33+ECON.index("REWARD")]=1.
        x[3,:,33]=0.
        x[3,:,33+ECON.index("SHOP")]=1.
        for k,name in enumerate(["Gold","Relic","Potion","Card","PROCEED"]):
            x[:,k,ACTIONS.index(name)]=1
        result=restrict_logits(z,base,x,mask)
        torch.testing.assert_close(result[0,:2],z[0,:2]-.4)
        torch.testing.assert_close(result[0,2:5],base[0,2:5])
        torch.testing.assert_close(result[1,:2],z[1,:2])
        torch.testing.assert_close(result[2,2:5],base[2,2:5])
        torch.testing.assert_close(result[3,:5],z[3,:5])
        torch.testing.assert_close(result[4,0],z[4,0])
        self.assertTrue(torch.all(result[~mask]==-1.e9))
        self.assertEqual(result[0].argmax().item(),4) # PROCEED remains possible
        shifted=restrict_logits(z+5.,base,x,mask)
        torch.testing.assert_close(shifted[0],result[0])
        order=torch.tensor([0,2,4,1,5,3])
        torch.testing.assert_close(restrict_logits(z[:,order],base[:,order],x[:,order],mask[:,order]),result[:,order])

    def test_candidate_permutation(self):
        a=self.y.copy()
        rng=np.random.default_rng(8837)
        order=rng.permutation(len(a))
        x,w,_=advantage(a,self.v,params("focus"),1.)
        xp,wp,_=advantage(a[order],self.v[order],params("focus"),1.)
        np.testing.assert_allclose(x[order],xp,atol=1.e-6)
        np.testing.assert_allclose(w[order],wp,atol=1.e-6)

    def test_paired_offsetting_replicas(self):
        rows=lambda seq:[dict(seed=str(i),index=i,priority=i%2,four=v) for i,v in enumerate(seq)]
        l=rows([0,1,0,0,1])
        r=rows([1,0,1,0,1])
        t=paired([l,r],[r,l],["four"])["four"]
        self.assertEqual(t["n_seeds"],5)
        self.assertEqual(t["replicas"],2)
        self.assertEqual(t["ci95"],[0,0])

    def test_online_scope_parameters(self):
        from refine_train import ScopeLearner,credit_copy,SimpleNamespace
        from agent0 import prior,fingerprint,sealed
        prior0=prior()
        arms=[ScopeLearner(a,"check",prior0) for a in ("scoped_fit","guard_equal")]
        self.assertEqual(fingerprint(arms[0].net),fingerprint(arms[1].net))
        self.assertEqual(fingerprint(arms[0].net),load(OUT0/"train"/"focus-6201"/"init.json")["actor"])
        sample=[SimpleNamespace(row={"effects":[[1,10,3,4,5,6]]},steps=[])]
        reduced=credit_copy(sample,1.)
        self.assertEqual(reduced[0].row["effects"],[[1,6.25,3,4,5,6]])
        self.assertEqual(credit_copy(sample,1.6)[0].row["effects"],[[1,10,3,4,5,6]])
        m=arms[1]
        x=torch.zeros(1,4,RES)
        x[...,33]=1.
        for k,name in enumerate(("Card","Gold","Relic","PROCEED")):
            x[0,k,ACTIONS.index(name)]=1
        ids=torch.zeros(1,4,2,dtype=torch.long)
        mask=torch.ones(1,4,dtype=torch.bool)
        own=torch.zeros(1,1,dtype=torch.long)
        z=torch.tensor([[.1,.3,-1.,.4]])
        values=lambda:m.net.econ(ids,x,own,z,mask)
        torch.testing.assert_close(values(),z)
        m.mopt.zero_grad(set_to_none=True)
        (-values().log_softmax(-1)[0,1]).backward()
        m.mopt.step()
        before=z[0];after=values()[0]
        self.assertTrue(after[1]>before[1] and torch.equal(after[[0,3]],before[[0,3]]))
        self.assertEqual(fingerprint(m.ema),fingerprint(arms[0].net))
        sealed(prior0)


if __name__=="__main__":
    runtime()
    unittest.main()
