"""One preassigned longer run on the learned route distribution. Separate from the 3-stream study."""
from pathlib import Path
import argparse
from act_base import (ROOT, TOOL, require, load, atomic, digest, normalized, now, SIZES,
                      BATCH, bind, headroom)
from act_plan import training, STREAMS, MAX_SCOUT, GROUPS, BLOCK, LANES
from act_proof import RELEASE, PHASES, check_curve, state, signature
from act_path import FILE, verify
from act_path_eval import path_test, PathAgent
from act_eval import result, controller, design as evaluation

BASE = STREAMS[0]
REP = 9911
START = 6144
RANDOM = 3304561
ROUNDS = dict(climb=128,boss=128,early=64)
LONG = ("long-G","long-B","long-E")
TRAIN = ROOT/"docs/evidence/acts-continue.json"
TEST = ROOT/"docs/evidence/acts-continue-test.json"
BUNDLE = RELEASE/"continue"


def assignment(epoch):
    require(0<=epoch<ROUNDS["climb"],"continuation epoch")
    n = GROUPS["climb"]
    return list(range(START+epoch*n,START+(epoch+1)*n))


def reserve(lock,bank,write=False):
    d = load(FILE)
    weights = verify(d,bank,load(RELEASE/"bank.json"))
    require(START>=3072+MAX_SCOUT*len(STREAMS) and
            max(assignment(ROUNDS["climb"]-1))<SIZES["train"] and all(t%BLOCK==0 for t in ROUNDS.values()),
            "overlap or capacity")
    spec = dict(schema="acts-continuation/1",parent=lock["identity"],rep=REP,initial=BASE,
             first=START,rounds=ROUNDS,rng=RANDOM,path=d["identity"],groups=GROUPS,lanes=LANES,
             sources={p.name:normalized(p) for p in (Path(__file__),TOOL/"act_continue_train.py",
                      TOOL/"act_proof.py",TOOL/"act_path.py",TOOL/"act_path_eval.py",TOOL/"act_eval.py")},
             purpose="More practice on the learned routing distribution. Use the first stream P-9901, "
              "regardless of development outcomes. No averaging or best-of-three selection.",
             method="Initialize each scoring head from its own final EMA. Restart optimizer and critics. "
              "Keep the same PPO and role visibility. Rerank public routes in Act 1. All inactive combat "
              "segments use the other original heads. Update G before boss on 1536 disjoint fresh resets. "
              "B uses the verified first-boss openings in those games. E uses first Act 2 encounters from G "
              "and B runs. Sample distinct source seeds uniformly and one verified prefix per seed per "
              "update. No external substitutes if a pool is empty. Keep every attempted team.",
             evaluation="Incrementally replace the corresponding G, B and E of P-9901. Freeze final EMAs. "
              "Separate supplementary comparisons on the original matched panel. This is one warm start.")
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(design=spec,identity=digest(spec),utc=now()))
    reg = load(TRAIN)
    require(reg["design"]==spec and reg["identity"]==digest(spec),"continuation procedure changed")
    return reg,weights


def original(lock,folder=RELEASE):
    return state(folder,lock,f"E-{BASE}")


def deploy(lock,reg,root,key,source=RELEASE):
    require(key in LONG,"unknown continued policy")
    base = original(lock,source)
    for i,goal in enumerate(PHASES):
        if i>LONG.index(key):
            break
        record = load(root/goal/"final.json")
        base["heads"][goal] = check_curve(record,goal,REP,reg,base["heads"][goal]["model"],rounds=ROUNDS[goal])
    return base


def publish(lock,reg,out=None):
    root = out/"continue/learn" if out else BUNDLE
    final = deploy(lock,reg,root,LONG[-1],out/"learn" if out else RELEASE)
    if out:
        require(original(lock)==original(lock,out/"learn"),"changed parent")
        for goal in PHASES:
            src = load(root/goal/"final.json")
            f = BUNDLE/goal/"final.json"
            f.parent.mkdir(parents=True,exist_ok=True)
            if not f.exists():
                atomic(f,src)
            require(load(f)==src,"different continued weights")
        require(final==deploy(lock,reg,BUNDLE,LONG[-1]),"export mismatch")
    return signature(final)


def model(d,w):
    return dict(base=signature(w),depth=3,path=d["identity"])


def specification(lock,reg,split,n,models,parent=None):
    spec = evaluation(lock,split,n,models)
    spec.update(schema="acts-continue-eval/1",training=reg["identity"],main=parent,
        primary="Supplement: long-E minus P-9901 probability of entering Act 2. One continuing training stream.",
        controls="long-G replaces the pre-boss head of P-9901, then long-B replaces the first boss head, "
                 "then long-E replaces the early Act 2 head. Report every arm on exactly the main panel.",
        analysis="5000 paired bootstrap resamples by seed. Wilson by arm. Verify exact pre-intervention "
                 "prefixes for each specialist. Secondary, not adjusted for multiplicity or training variation.")
    return spec


def seal(lock,reg,write=False):
    d = load(FILE)
    original_test = path_test(lock,d)
    require(model(d,original(lock))==original_test["design"]["models"][f"P-{BASE}"],"parent differs")
    n = original_test["design"]["teams"]
    models = {k:model(d,deploy(lock,reg,BUNDLE,k)) for k in LONG}
    design = specification(lock,reg,"test",n,models,original_test["identity"])
    require(design["seeds"]==original_test["design"]["seeds"],"changed seed panel")
    if write and not TEST.exists():
        atomic(TEST,dict(identity=digest(design),design=design,utc=now()))
    check = load(TEST)
    require(check["design"]==design and check["identity"]==digest(design),"continuation evaluation drift")
    return check


def run(a):
    lock,bank = training()
    reg,route = reserve(lock,bank,a.phase=="reserve")
    if a.phase=="reserve":
        print("RESERVED",reg["identity"])
        return
    if a.phase in ("export","verify"):
        print("CONTINUATION",publish(lock,reg,a.out if a.phase=="export" else None))
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,reg,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    from act_merged import Fused
    from checks import checksum
    base = None if a.audit else Fused(a.parent,bank)
    with checksum(a.native):
        if a.phase=="train":
            from act_continue_train import train
            parent = original(lock,a.out/"learn")
            train(a.out,reg,base,route,parent,a.until)
            return
        from act_scores import aligned
        published = a.published or a.phase=="test"
        root,source = (BUNDLE,RELEASE) if published else (a.out/"continue/learn",a.out/"learn")
        fixed = seal(lock,reg) if a.phase=="test" else None
        n = fixed["design"]["teams"] if fixed else (a.size or 128)
        require(not a.size or n==a.size,"changed sample size")
        keys = a.keys or LONG
        require(len(keys)==len(set(keys))>0 and set(keys)<=set(LONG),"invalid continued policy")
        d,runs = load(FILE),{}
        for k in keys:
            w = deploy(lock,reg,root,k,source)
            if fixed:
                require(fixed["design"]["models"][k]==model(d,w),"changed weights")
                study = fixed
            else:
                spec = specification(lock,reg,a.phase,n,{k:model(d,w)})
                study = dict(identity=digest(spec),design=spec)
            pi = PathAgent(controller(base,w),route,3) if base else None
            runs[k] = result(a.out,study,k,pi,auxiliary="continue")
        for x,y,phase in zip(LONG[:-1],LONG[1:],("boss","early"),strict=True):
            if x in runs and y in runs:
                aligned(runs[x],runs[y],phase)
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
    p.add_argument("--keys",nargs="+",choices=LONG)
    run(p.parse_args())
