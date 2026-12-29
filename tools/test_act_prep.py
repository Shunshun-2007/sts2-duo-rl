"""Menu invariants, paired credits and optional native rehearsal on two QA seeds."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from act_base import ROOT,token,headroom,bind,require,read_block,run_block,MODE
from act_plan import training
from act_continue import reserve,original
from act_path_eval import PathAgent
from act_eval import controller
from act_prep_model import (ACTIONS,np,torch,Kind,Verb,project,Update,SCOPES,revise,
                            CardSelectSub,Prepared)
from act_prep_spec import schedule_check,initial,LANES,REP,ROOT_RNG
from act_prep_train import (Learner,inputs,Recorder,payoff,jobs,checked_rows,block_at,
                            RunJob,Arenas,reconcile)


def example(kind,n):
    v = SimpleNamespace(n=n,nums=np.zeros((n+1,32),np.float32),cats=np.zeros((n+1,5),np.int64),
                        public=np.ones(24,np.float32))
    return SimpleNamespace(kind=kind,view=v,extra=np.zeros((n,72),np.float32),family=1,stage=1)


def offline():
    schedule_check()
    require(jobs(0)[0].index==2752 and jobs(95)[-1].index==8191,"training bounds")
    net = Update()
    scope = SCOPES["ready-both"]
    z = np.array([-3.,.16,-1.],np.float32)
    q = example(Kind.REST,3)
    for i,k in enumerate(("DISCARD_POTION","HEAL","SMITH")):
        q.extra[i,ACTIONS.index(k)] = 1.
    f = project(q,z,"camp",scope)
    require(f.indices.tolist()==[1,2] and f.bins.tolist()==[2,4] and revise(z,f,net) is z,
            "initial camp rank")
    require(project(q,z,None,scope) is None and project(q,z,"camp",SCOPES["ready-deck"]) is None and
            project(q,z[::-1].copy()+[2,0,0],"camp",scope) is None and
            project(q,np.array([.16,.16,0],np.float32),"camp",scope) is None,"camp mask")
    with torch.no_grad():
        net.weights[4,0] = 6.
    y = revise(z,f,net)
    require(y.argmax()==2 and y[0]==z[0] and y.max()==z.max() and z.argmax()==1,"camp rank")
    q = example(Kind.SHOP,4)
    for i,k in enumerate(("RELIC","POTION","CHARACTER_CARD","PROCEED")):
        q.extra[i,ACTIONS.index(k)] = 1.
    q.view.cats[1,3],q.view.cats[2,2],q.view.cats[3,2] = 514,1026,2
    info = project(q,np.arange(4,dtype=np.float32),"shop",scope)
    require(info.bins.tolist()==[7,8,5,10] and info.item.tolist()==[2050,2562,1026,0],"inventory groups")
    q = example(Kind.CARD_SELECT,3)
    q.view.cats[1:,1] = Verb.SELECT_CARD
    q.view.cats[1:,2] = [2,3,4]
    for room,sub,offset in (("camp",CardSelectSub.DECK_UPGRADE,3072),("shop",CardSelectSub.DECK_REMOVAL,4096)):
        require(project(q,z,room,scope) is None,"unreviewed purpose")
        q.view.nums[0,19] = sub/16
        require(project(q,z,room,scope).item.tolist()==[offset+v for v in (2,3,4)],"choice binding")
    q = example(Kind.CARD_REWARD,3)
    q.view.cats[1:,1] = [Verb.PICK_OFFER_CARD,Verb.PICK_OFFER_CARD,Verb.CHOOSE_OPTION]
    q.view.cats[1:,2] = [2,3,0]
    deal = project(q,z,"offer",scope)
    require(deal.bins.tolist()==[1,1,0] and deal.item.tolist()==[2,3,0] and
            project(q,z,"offer",SCOPES["ready-camp"]) is None and
            revise(z,deal,net) is z,"offered cards")
    rows = [dict(fights=[],highest_floor=t,highest_act=1,boss_meter=[0,0],result="loss") for t in (3,4,8,1)]
    require(payoff(rows[2])>payoff(rows[1])>payoff(rows[0])>payoff(rows[3]),"progress return")
    learner = Learner()
    data = [[],[(3,f,0,learner.net.scores(f))],[(4,deal,1,learner.net.scores(deal))],
            [(4,f,1,learner.net.scores(f))]]
    sd,packed = inputs(rows,data)
    require(sd>0 and packed[-1].argmax()==1 and packed[-1].argmin()==2,"within-seed credit")
    p = learner.learn(rows,data)
    restored = Learner()
    restored.restore(learner.pack())
    require(p["actions"]==3 and p["error"]<5.e-5 and p["after"]!=p["before"]==initial() and
            p["ema"]==restored.ema.pack()["model"]!=initial(),"real update and restart")
    print("PASS prepared offers, camp, shop, item protection, credit, PPO, EMA and restore")


def live(a):
    from act_merged import Fused
    from checks import checksum
    lock,bank = training()
    bind(a.out,bank)
    headroom(a.out)
    _,route = reserve(lock,bank)
    base = Fused(a.parent,bank)
    w = original(lock)
    core = PathAgent(controller(base,w),route,3)
    net = Learner()
    home = block_at(a.out/"qa-ready",0)
    with checksum(a.native):
        def greedy(pi,j):
            mark = run_block(block_at(home,j),pi,[0,1],"qa")
            pi.fixed()
            rows,native = read_block(home,mark,[0,1],"qa")
            return [r["trace"] for r in rows]
        old = greedy(core,0)
        require(old==greedy(Prepared(core,net.ema.pack(),"ready-both",a.out),1),"zero rank changed")
        queue = [RunJob(token("qa",i),i,"qa","sample",ROOT_RNG,REP,k,0)
                 for i in (0,1) for k in range(LANES)]
        block = block_at(home,2)
        probe = Recorder(core,net.net,queue)
        calls = core.calls
        with Arenas(block/"native",1,probe.perceive,MODE) as env:
            trials,stats = env.collect(queue,probe,keep=False,audit=probe.audit)
        rows,samples = probe.finish(trials)
        require(old==[r["trace"] for r in rows[::LANES]] and core.calls-calls==stats["events"],
                "QA control or event count")
        g = checked_rows(rows,0,qa=queue)
        require(reconcile(block/"native/host-0.log",rows,MODE)["teams"]==len(queue),"teams")
        p = net.learn(rows,samples)
        require(p["actions"]==g["offer"]+g["resources"] and g["offer"]>0 and g["resources"]>0,
                "missing active menus")
        core.fixed()
        print("PASS native QA, P-9901 exact controls, QA-only update",g,p["error"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    offline()
    if a.live:
        live(a)
