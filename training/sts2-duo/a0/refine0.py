"""A separately committed, small, one-replica follow-up. No primary or scope test seeds."""
from scope0 import (SUP,FIX,confirmation,verified as checked_scope,config as scope_config)
from registry import *
from evaluate0 import digests,eval_signature,identify,run,score,make,read_score,deploy,MAIN
import argparse

ROOT_R=EVID/"refine"
PARAM={"scoped_fit":1.6,"guard_equal":1.0}
MODELS_R=("baseline",FIX[0],*PARAM)
REP=R[0]
RULES_R=dict(schema="a0-further-study/1",build="0.115.0",formation="2 SILENT, Standard A0",
    motivation="Observed a reward choice collapse and longer fourth and elite fights on 6201 development. No primary or confirmation panel outcomes used.",
    scope="Small post-hoc paired experiment, one training stream. Do not use as evidence across training runs.",
    training="Start independently at exactly the same transferred prior. Use identical seeds, actor, stream, PPO design and steps as focus-6201. The REWARD restriction applies at every training, monitoring and inference call in both variants. Train the resource branch with this differentiable projection.",
    battle="Only the weight of actual reduction in the incoming damage gap differs between variants. Preserve counts and all raw receipts. No simulated action advances.",
    changes=PARAM,rep=REP,episodes=COUNT,selection="24th epoch EMA before touching the separate evaluation panel, no selection",
    primary="Native WIN over 192 paired new seeds, greedy one action per observation. All other metrics exploratory.",
    controls=list(MODELS_R),contrasts=[["baseline","guard_equal"],[FIX[0],"scoped_fit"],
                                      ["scoped_fit","guard_equal"],["baseline","scoped_fit"]],
    data="Additional test cohort disjoint from main, supplemental and past experiments. No use of test outcomes to tune the policy.")


def new_panel():
    d=make_panel("a0-silent-duo-guard-20261228-r1",1,1,192)
    need={s for q in d["partitions"].values() for s in q}
    prev=p.load(p.OLD/"revisit/registration.json")["plan"]
    sets=[p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),p.erase_panel(),p.panel(),
          make_panel(prev["fresh"],1,prev["fresh_n"],1),panel(),confirmation()]
    sets.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    require("9CRED1T28A10" not in need and len(need)==194,"nonunique additional seeds")
    for other in sets:
        require(need.isdisjoint(v for q in other["partitions"].values() for v in q),"new panel overlaps")
    require(need.isdisjoint(label(v) for v in QA),"additional panel overlaps QA")
    return verify_panel(d)


def design_r(main,out):
    return dict(contract=RULES_R,base=eval_signature(main),scope=checked_scope(out/"scope",main),
                panel=new_panel()["sha256"],sources={k:sha(HOME0/k) for k in ("refine0.py","refine_train.py")})


def register_r(dest,main,out):
    design=design_r(main,out)
    dest.mkdir(exist_ok=False,parents=True)
    dump(dest/"registration.json",dict(utc=now(),design=design,token=digest(design)))
    dump(dest/"panel.json",new_panel())
    print("REGISTER paired follow-up",digest(design))


def verified_r(dest=ROOT_R,main=OUT0,out=EVID):
    v=load(dest/"registration.json")
    require(v["design"]==design_r(main,out) and v["token"]==digest(v["design"]) and
            load(dest/"panel.json")==new_panel(),"paired follow-up changed")
    return v["token"]


def parameter_r(name):
    return dict(params("focus"),reward_scope=True,guard_multiplier=PARAM[name])


def model_dir(dest,name):
    require(name in PARAM,"untrained configuration")
    return dest/name/"train"/MAIN


def policy_r(name,token,dest=ROOT_R,main=OUT0,out=EVID):
    ids=digests("baseline",main,out)
    ids["interface_sha256"]=token
    if name==FIX[0]:
        ids["policy_sha256"]=scope_config(name,out/"scope",main,out,"test")[1]["policy_sha256"]
    elif name in PARAM:
        path=model_dir(dest,name)
        info=load(path/"final.json")
        h=info["ema"]
        require(info["interface"]==token and info["variant"]==name and info["teams"]==COUNT
                and h["cfg"]==parameter_r(name) and h["epoch"]==EP and h["rep"]==REP
                and h["sha256"]==sha(path/"final-ema.pt"),"bad supplementary model")
        ids["policy_sha256"]=digest(dict(model=h["fingerprint"],role=name,restriction=True,interface=token,
                                          old=ids["policy_sha256"]))
    else:
        require(name=="baseline","unknown follow-up control")
    return ids


def deploy_r(name,token,old,dest=ROOT_R,main=OUT0,out=EVID):
    from learner0 import restore_ema
    from agent0 import Actor0
    from restricted import restrict
    policy_r(name,token,dest,main,out)
    if name=="baseline":
        return old
    if name==FIX[0]:
        model=deploy(MAIN,old,load(main/"registration.json")["interface"],main,out)
        restrict(model.net)
        return model
    _,net,meta=restore_ema(model_dir(dest,name)/"final-ema.pt",token,old)
    require(meta["cfg"]==parameter_r(name),"new deployment config")
    return Actor0(old,restrict(net))


def holdout_r(token,dest,main,out,write=False):
    cfg={k:policy_r(k,token,dest,main,out) for k in MODELS_R}
    path=dest/"holdout.json"
    if write and not path.exists():
        require(not (dest/"test").exists(),"late supplementary evaluation lock")
        dump(path,dict(utc=now(),models=cfg))
    require(load(path)["models"]==cfg,"supplemental model changed")
    return cfg


def evaluate_r(name,token,dest,main,out,old=None,workers=1):
    ids=policy_r(name,token,dest,main,out)
    data=load(dest/"panel.json")
    root=dest/"test"/name
    if old is not None:
        from inspection import Inspector
        from visible import project0
        actor=deploy_r(name,token,old,dest,main,out)
        print(now(),"EVAL follow-up",name,flush=True)
    games=[]; items=[]; states=[]; count=Counter()
    for tag,jobs in blocks(data["partitions"]["test"],"test"):
        folder=root/tag
        if old is not None and not folder.exists():
            obs=Inspector()
            run(folder,jobs,actor,token,ids["policy_sha256"],workers,project0 if name!="baseline" else None,obs)
            write_rows(folder/"after.jsonl.gz",[obs.data()])
            dump(folder/"after.json",dict(data=sha(folder/"after.jsonl.gz"),signature=ids,
                                source=sha(folder/"traces.jsonl.gz")))
        rows=receipts(folder,jobs,token,ids["policy_sha256"])
        extra=load(folder/"after.json")
        require(extra["signature"]==ids and extra["source"]==sha(folder/"traces.jsonl.gz")
                and extra["data"]==sha(folder/"after.jsonl.gz"),"post-game record changed")
        q,=read_rows(folder/"after.jsonl.gz")
        count.update(q["counts"])
        games+=rows;items+=q["resources"];states+=q["states"]
    require(sum(r["steps"] for r in games)==count["steps"] and len(states)==count["offered"]
            and count["attack"]==sum(s["taken"] for s in states),"supplemental steps")
    samples=[make(g,data,ids) for g in games]
    report=score(samples,data,"test")
    if old is not None and not (root/"score.json").exists():
        temp=root/"rows.writing"
        with temp.open("w",encoding="utf-8") as f:
            for r in samples:
                f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
        temp.replace(root/"rows.jsonl")
        dump(root/"score.json",report)
        print(now(),"SCORED",name,brief(games),flush=True)
    require(list(read_score(root/"rows.jsonl"))==samples and load(root/"score.json")==report,
            "follow-up score validation")
    return report,games,dict(count),states,items


def execute(a):
    signed,panels=verified0(a.main,a.out,a.proof,True)
    if a.action=="register":
        register_r(a.dest,a.main,a.out)
        return
    from agent0 import runtime,prior,sealed
    from checks import checksum
    from refine_train import train_r
    token=verified_r(a.dest,a.main,a.out)
    runtime()
    old=prior()
    with checksum(a.native) as check:
        if a.action=="train":
            for name in PARAM:
                train_r(name,a.dest,a.main,token,panels,old,a.workers,check)
                sealed(old)
        elif a.action=="test":
            holdout_r(token,a.dest,a.main,a.out,True)
            for name in MODELS_R:
                evaluate_r(name,token,a.dest,a.main,a.out,old,a.workers)
                sealed(old)


if __name__=="__main__":
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument("action",choices=("register","train","test"))
    opt.add_argument("--out",type=Path,default=EVID)
    opt.add_argument("--main",type=Path,default=OUT0)
    opt.add_argument("--proof",type=Path,default=PROOF)
    opt.add_argument("--dest",type=Path,default=ROOT_R)
    opt.add_argument("--native",type=Path)
    opt.add_argument("--workers",type=int,default=2,choices=(1,2,3))
    execute(opt.parse_args())
