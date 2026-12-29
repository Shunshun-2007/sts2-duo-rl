"""Training and paired, separate evaluation of first-act deck and resource decisions."""
import argparse
from pathlib import Path
from act_base import ROOT,require,load,atomic,digest,now,bind,headroom
from act_plan import training
from act_proof import RELEASE
from act_path_eval import PathAgent
from act_eval import result,controller,design as evaluation
from act_continue import BUNDLE,deploy,reserve as continued,seal as earlier_test
from act_prep_spec import DEST,TEST,SCOPES,check,reserve,parent_id

KEY = "long-E"


def weights(lock,reg,out=None):
    if out:
        return deploy(lock,reg,out/"continue/learn",KEY,out/"learn")
    return deploy(lock,reg,BUNDLE,KEY)


def publish(lock,reg,ready,out=None):
    w = weights(lock,reg)
    if out:
        require(w==weights(lock,reg,out),"different frozen controls")
        data = load(out/"ready/learn/final.json")
        check(data,ready,w)
        if not DEST.exists():
            atomic(DEST,data)
        require(data==load(DEST),"different deployment")
    return check(load(DEST),ready,w)


def model(w,actor,key):
    return dict(parent=parent_id(w),actor=actor["model"],enabled=list(SCOPES[key]))


def specification(lock,ready,split,n,models,parent=None):
    d = evaluation(lock,split,n,models)
    d.update(schema="acts-ready-eval/1",training=ready["identity"],main=parent,
          primary="Exploratory: ready-both minus long-E for entry to Act 2 from reset.",
          controls="Same parent and trained menu parameters. ready-deck changes offers only. "
            "ready-camp changes camp and store choices only. ready-both combines them. "
            "Keep long-E unchanged. Report four simple effects plus the difference of effects.",
          analysis="Original fixed panel, one team per seed per arm. Wilson 95% for proportions and "
            "5000 seed-paired bootstrap replicates. One training stream, no adjustment for multiple "
            "comparisons. Do not use selected survivors as the denominator for the primary effect.")
    return d


def seal(lock,reg,ready,write=False):
    parent = earlier_test(lock,reg)
    w,actor = weights(lock,reg),publish(lock,reg,ready)
    models = {k:model(w,actor,k) for k in SCOPES}
    d = specification(lock,ready,"test",parent["design"]["teams"],models,parent["identity"])
    require(d["seeds"]==parent["design"]["seeds"] and
            parent_id(w)==digest(dict(frozen=parent["design"]["models"][KEY]["base"],
                                     map=parent["design"]["models"][KEY]["path"])),"different parent or seeds")
    if write and not TEST.exists():
        atomic(TEST,dict(design=d,identity=digest(d),utc=now()))
    obj = load(TEST)
    require(obj["design"]==d and obj["identity"]==digest(d),"changed menu evaluation")
    return obj


def run(a):
    lock,bank = training()
    reg,route = continued(lock,bank)
    ready = reserve(reg,a.phase=="reserve")
    if a.phase=="reserve":
        print("RESERVED",ready["identity"])
        return
    if a.phase in ("verify","export"):
        print("PREPARATION",publish(lock,reg,ready,a.out if a.phase=="export" else None)["model"])
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,reg,ready,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    headroom(a.out/"ready")
    public = a.published or a.phase=="test"
    w = weights(lock,reg,None if public else a.out)
    from act_merged import Fused
    from checks import checksum
    base = None if a.audit else Fused(a.parent,bank)
    core = PathAgent(controller(base,w),route,3) if base else None
    with checksum(a.native):
        if a.phase=="train":
            from act_prep_train import train
            train(a.out,ready,w,core,a.until)
            return
        from act_prep_model import Prepared
        actor = check(load(DEST if public else a.out/"ready/learn/final.json"),ready,w)
        test = seal(lock,reg,ready) if a.phase=="test" else None
        n = test["design"]["teams"] if test else a.size or 128
        require(not a.size or a.size==n,"different panel length")
        keys = a.keys or list(SCOPES)
        require(len(keys)==len(set(keys))>0 and set(keys)<=set(SCOPES),"invalid arm")
        for k in keys:
            m = model(w,actor,k)
            if test:
                require(m==test["design"]["models"][k],"changed menu model")
                spec = test
            else:
                d = specification(lock,ready,"dev",n,{k:m})
                spec = dict(design=d,identity=digest(d))
            headroom(a.out)
            pi = Prepared(core,actor,k,a.out) if core else None
            result(a.out/"ready",spec,k,pi)
    if base:
        base.fixed()
    print("PASS",a.phase,keys)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("reserve","train","export","verify","dev","seal","test"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--published",action="store_true")
    p.add_argument("--native",type=Path)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--size",type=int)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--keys",nargs="+",choices=list(SCOPES))
    run(p.parse_args())
