"""Offline checks of episode inclusion, normalized imitation, restart and optional QA replay."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from act_base import ROOT,require,batch,headroom,bind,token,digest
from act_plan import training
from act_continue import original
from act_rescue import TEMPS
from act_rescue_train import queue,death,generate,verify_block,block_at
from act_rescue_fit import fit,read,save,chosen,batches
from act_model import CombatDelta,WIDTH,np,torch
from act_roll import Action


def offline():
    head = CombatDelta()
    initial = head.pack()
    def example(j):
        ids = np.array([0,2,3],np.int64)
        x = np.zeros((3,WIDTH),np.float32)
        x[2,1] = 1.
        z = np.array([-1.,.04,0.],np.float32)
        return Action(ids,x,z,head.scores(z,(ids,x)),j)
    rows,raw = [],{}
    for i in range(2):
        for k in range(len(TEMPS)):
            take = k in (0,1,2) if not i else k==7
            r = dict(index=i,lane=k,randomized=list(range(1+i)),moves=[[15,0,1,False,3]]*(1+i),
                     target="boss",recovered=take)
            rows.append(r)
            raw[i,k] = {step:(15,example(2 if take else 1)) for step in r["randomized"]}
    kept = chosen(rows)
    require(len(kept)==3 and all(r["recovered"] for r in kept) and kept==chosen(reversed(rows)),
            "nondeterministic success selection")
    with TemporaryDirectory() as tmp:
        f = Path(tmp)/"wins.npz"
        save(f,rows,raw)
        e = read(f,rows)
        require(len(e)==3 and next(batches(e))[1].tolist()==[.25]*4,"seed weights")
        m,log = fit(initial,e)
        require(m==fit(initial,e)[0] and m["card"][3]>m["card"][2] and log and
                fit(initial,[])==(initial,[]),"imitation or zero-source fallback")
        kept[0]["moves"][0][0] = 16
        try:
            read(f,rows)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("unbound label accepted")
    print("PASS rescue positive-only training, seed weights, numeric replay, gradients, no-source handling")


def live(a):
    from act_merged import Fused
    from checks import checksum
    lock,bank = training()
    bind(a.out,bank)
    headroom(a.out)
    w = original(lock)
    base = Fused(a.parent,bank)
    folder = block_at(a.out/"qa-rescue",0)
    with checksum(a.native):
        rows,_,_ = batch(a.out/"smoke",0,bank,base,"qa",2)
        entry = death(rows[0],"qa")
        require(entry and entry[1].phase=="boss" and death(rows[1],"qa") is None,"QA fixture changed")
        src = entry[1]
        tag = dict(goal=src.phase,batch=0,source=src.key)
        jobs = queue([src],0,src.phase)
        starts = {src.index:src}
        mark = generate(folder,tag,base,w,jobs,starts)
        samples,g,p = verify_block(folder,mark,tag,jobs,starts)
        require(g["prefix"]==len(jobs)*src.step and g["eligible"]>0,"bad rescue rollouts")
        if samples:
            fit(w["heads"]["boss"],samples)
        print("PASS native exact fatal replay",g)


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
