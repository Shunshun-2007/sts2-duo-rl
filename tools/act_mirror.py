"""One supplemental first-boss experiment using matched parameter perturbations."""
from pathlib import Path
import argparse
from act_base import (ROOT,TOOL,require,load,atomic,digest,normalized,now,headroom,bind)
from act_plan import training
from act_proof import RELEASE,signature
from act_path_eval import FILE,PathAgent
from act_continue import (reserve as continuation,seal as parent_test,deploy,BUNDLE,model as identify,
                          START,assignment,ROUNDS)
from act_eval import design as evaluation,controller,result
from act_mirror_math import (SEEDS,EPOCHS,WIDTH,RNG,REP,RANGE,verify)

KEY = "mirror-B"
REF = "long-E"
TRAIN = ROOT/"docs/evidence/acts-mirror-v2.json"
TEST = ROOT/"docs/evidence/acts-mirror-test.json"
DEST = RELEASE/"mirror.json"


def reserve(reg,write=False):
    require(RANGE==(START,assignment(ROUNDS["climb"]-1)[-1]+1) and SEEDS*EPOCHS>=RANGE[1]-RANGE[0],
            "source count")
    names = ("mirror","mirror_math","mirror_train","continue","eval","model","roll","controller",
             "scores","rescue_train","host","proof","merged")
    spec = dict(schema="acts-mirror/1",base=reg["identity"],reference=REF,key=KEY,rep=REP,rng=RNG,
        groups=SEEDS,epochs=EPOCHS,parameters=WIDTH,limits=list(RANGE),
        rationale="Does optimization of deterministic choices help on a boss with sparse positive outcomes?",
        method="One run from long-E. Freeze all except the first-boss head's 102 visible feature weights. "
               "Use every natural first-boss opening from the 1536 climb runs of the continuation, including "
               "wins. Cycle a fixed shuffle of distinct training seeds, using each at most once per update. "
               "A Rademacher vector per team is added to and subtracted from the same weights. Replay the "
               "same verified prefix, act greedily on both trajectories and continue to natural termination. "
               "No policy selection. Adam ascent on the mean paired finite difference, EMA of all 96 steps.",
        objective="Boss win: 2 + 0.2 times team health fraction remaining. Defeat: positive part of one "
                  "minus the last visible enemy HP before the fatal action divided by opening enemy HP. "
                  "If either starting or fatal readout is unavailable, use twice the win indicator on "
                  "BOTH sides. Keep all pairs. No downstream return or imputation of hidden HP.",
        test="One additional locked, matched test arm. Compare against long-E only. No checkpoint selection, "
             "no pooling with earlier training or with the self-imitation study.",
        sources={n:normalized(TOOL/("act_"+n+".py")) for n in names})
    from act_batch import revision
    revision("mirror",spec)
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(design=spec,identity=digest(spec),utc=now()))
    d = load(TRAIN)
    require(d["identity"]==digest(spec) and d["design"]==spec,"paired training design changed")
    return d


def parent(lock,reg):
    return deploy(lock,reg,BUNDLE,REF)


def variant(w,study,out=None):
    if out:
        data = load(out/"mirror/learn/final.json")
        verify(data,study,w)
        if not DEST.exists():
            atomic(DEST,data)
        require(load(DEST)==data,"changed numerical file")
    h = verify(load(DEST),study,w)
    return dict(w,heads=dict(w["heads"],boss=h))


def spec(lock,study,w,split,n,primary=None):
    cfg = evaluation(lock,split,n,{KEY:identify(load(FILE),w)})
    cfg.update(schema="acts-mirror-eval/1",training=study["identity"],main=primary,
        primary="Secondary effect on Act 2 entry vs long-E. One training stream, greedy execution.",
        controls="Only the Act 1 boss head changes. Verify matched boss exposures, pre-encounter hashes "
                 "and complete trace identity when there is no boss. No test resampling or adaptation.",
        analysis="Wilson by arm, paired bootstrap with 5000 team resamples, conditional comparison on "
                 "the exact same boss openings. Exploratory, no multiplicity adjustment.")
    return cfg


def seal(lock,reg,study,write=False):
    p = parent_test(lock,reg)
    w = parent(lock,reg)
    require(identify(load(FILE),w)==p["design"]["models"][REF],"wrong reference")
    cfg = spec(lock,study,variant(w,study),"test",p["design"]["teams"],p["identity"])
    require(cfg["seeds"]==p["design"]["seeds"],"panel changed")
    if write and not TEST.exists():
        atomic(TEST,dict(design=cfg,identity=digest(cfg),utc=now()))
    d = load(TEST)
    require(d["design"]==cfg and d["identity"]==digest(cfg),"test registration changed")
    return d


def score_panel(out,study,base,weights,route,folder="mirror",key=KEY):
    class Policy(PathAgent):
        def perceive(self,f,*args):
            if not f.step_id:
                headroom(out)
            return super().perceive(f,*args)
    headroom(out)
    pi = Policy(controller(base,weights),route,3) if base else None
    require((folder,key) in (("mirror",KEY),("visible","visible-B")),"unknown supplemental evaluation")
    return result(out/folder,study,key,pi)


def run(a):
    lock,bank = training()
    reg,route = continuation(lock,bank)
    study = reserve(reg,a.phase=="reserve")
    if a.phase=="reserve":
        print("MIRROR",study["identity"])
        return
    w = parent(lock,reg)
    if a.phase in ("export","verify"):
        print("PASS paired reconstruction",signature(variant(w,study,a.out if a.phase=="export" else None)))
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,reg,study,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    from checks import checksum
    from act_merged import Fused
    base = None if a.audit else Fused(a.parent,bank)
    with checksum(a.native):
        if a.phase=="train":
            from act_mirror_train import train
            train(a.out,study,w,base,a.until)
            return
        weights = variant(w,study)
        if a.phase=="test":
            study = seal(lock,reg,study)
        else:
            d = spec(lock,study,weights,"dev",a.size or 128)
            study = dict(design=d,identity=digest(d))
        require(not a.size or a.size==study["design"]["teams"],"wrong evaluation length")
        score_panel(a.out,study,base,weights,route)
    print("PASS",KEY,a.phase)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("reserve","train","export","verify","dev","seal","test"))
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--size",type=int,default=0)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--native",type=Path)
    p.add_argument("--audit",action="store_true")
    run(p.parse_args())
