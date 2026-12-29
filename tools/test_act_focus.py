"""Two QA seeds. Check the control lane against the deployed deck policy and a throwaway update."""
import argparse
from pathlib import Path
from act_base import ROOT,MODE,read_block,run_block,bind,headroom,require
from act_focus import training,continued,prep_reserve,original,weights,REF,N,indices,fresh,unchanged
from act_prep_model import Prepared,Update,torch
from act_focus_train import warm,collect,audit,block_at,LANES,reconcile
from act_eval import controller
from act_path_eval import PathAgent


def test(a):
    torch.set_num_threads(1)
    lock,bank = training()
    allocation = fresh(lock)
    require(indices(0)[0]==3200 and indices(N-1)[-1]==3967 and allocation["count"]==768,"range")
    reg,route = continued(lock,bank)
    x = original(lock,reg,prep_reserve(reg))
    learner = warm(x)
    frozen = Update.unpack(x)
    require(learner.net.pack()==learner.ema.pack()==frozen.pack()==x,"incorrect starting actor")
    fake = learner.net.pack()
    fake["params"]["weights"][3][1] += .25
    try:
        unchanged(x,fake)
    except RuntimeError:
        pass
    else:
        raise AssertionError("resource change not detected")
    print("PASS focus allocation, warm start, freeze guard")
    if not a.live:
        return
    from act_merged import Fused
    from checks import checksum
    bind(a.out,bank)
    headroom(a.out)
    core = PathAgent(controller(Fused(a.parent,bank),weights(lock,reg)),route,3)
    home = block_at(a.out/"qa-focus",0)
    with checksum(a.native):
        pi = Prepared(core,x,REF,a.out)
        mark = run_block(block_at(home,0),pi,[0,1],"qa")
        pi.fixed()
        controls,_ = read_block(home,mark,[0,1],"qa")
        block = block_at(home,1)
        rows,events = collect(block,0,core,learner,frozen,True)
        totals = audit(rows,0,True)
        require([r["trace"] for r in rows[::LANES]]==[r["trace"] for r in controls] and
                reconcile(block/"native/host-0.log",rows,MODE)["teams"]==2*LANES,
                "fixed reference or team mismatch")
        p = learner.learn(rows,events)
        require(p["actions"]==totals["offer"]>0 and totals["resources"]==0 and
                p["before"]==x["model"]!=p["after"] and frozen.pack()==x,"bad sampled offers")
        for net in (learner.net,learner.ema):
            unchanged(x,net.pack())
        warm(x).restore(learner.pack())
        print("PASS native QA with 2 exact controls",totals,"error",p["error"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--live",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    test(p.parse_args())
