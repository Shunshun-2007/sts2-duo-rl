"""Missing-HP credit sensitivity. Preserve all original frozen experiments."""
import argparse
from pathlib import Path

from act_base import (ROOT,TOOL,load,atomic,require,digest,now,normalized,bind,headroom)
from act_continue import (BUNDLE,ROUNDS,REP,original,reserve as continuation,seal as parent_test,
                          model as identify)
from act_plan import training,GROUPS,LANES
from act_proof import RELEASE,check_curve
from act_eval import design as evaluation
from act_mirror import REF,parent,score_panel
from act_exposure import analyze,collect
from act_path_eval import FILE

KEY = "visible-B"
TRAIN = ROOT/"docs/evidence/acts-visible-v2.json"
TEST = ROOT/"docs/evidence/acts-visible-test.json"
DEST = RELEASE/"visible"


def reserve(reg,write=False):
    names = ("visible","visible_train","mirror","credit","ppo","continue","continue_train","roll","model",
             "exposure","train","proof","scores","eval","rescue_train")
    cfg = dict(schema="acts-visible/1",parent=reg["identity"],reference=REF,key=KEY,rounds=ROUNDS["boss"],
        observation="Some preterminal training observations of an Act 1 boss have HP equal to -1. "
                    "Original credit clamps a negative total to zero, which can give excess damage credit. "
                    "This sensitivity run changes training credit only. No assessment labels are changed.",
        method="Repeat the long-B training schedule exactly. Reuse every training opening, all 3 lanes, "
               "RNG, off-target policies, initial weights and PPO settings. Only after the games finish, "
               "in the learner's event copies, carry the last complete enemy HP total forward when the "
               "public minimum or total is negative. If the opening is unreadable set the reward's "
               "enemy HP series to zero throughout that battle. Keep the visibility indicator and all "
               "actor inputs. Actual wins get normal victory credit. Retain every team. Last EMA only.",
        primary="Exploratory. Replace long-E's boss head only. Evaluate on the same panel, matched at "
                "boss entry. No changes to any other registered run or best-checkpoint selection.",
        sources={n:normalized(TOOL/("act_"+n+".py")) for n in names})
    from act_batch import revision
    revision("visible",cfg)
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(identity=digest(cfg),design=cfg,utc=now()))
    obj = load(TRAIN)
    require(obj["design"]==cfg and obj["identity"]==digest(cfg),"credit sensitivity protocol drift")
    return obj


def compare(d,g,ref,r):
    """Each source, full opening hash and random lane is paired with the original PPO training."""
    analyze(g,d)
    analyze(r,ref)
    require(all(d[k]==ref[k] for k in ("rep","goal","init","pool","size","starts")),"different sources")
    changed = []
    G = GROUPS["boss"]
    for t,(line,old) in enumerate(zip(d["curve"],ref["curve"],strict=True)):
        items = g["groups"][t*G:(t+1)*G]
        reference = r["groups"][t*G:(t+1)*G]
        same = line["ppo"]["first"]==old["ppo"]["first"]
        for x,y in zip(items,reference,strict=True):
            require(x[:2]==y[:2] and (not same or x==y),"different paired openings or action traces")
        u = line["ppo"]["unreadable"]
        require(len({(i,k) for i,k,n,c in u})==len(u) and
                all(i in {x[0] for x in items} and k in range(LANES["boss"]) and type(n) is int and n>0 and
                    c in (0,1) for i,k,n,c in u) and sum(x[2] for x in u)<=line["games"]["target_steps"],
                    "invalid missingness counts")
        changed.extend((t+1,*x) for x in u)
        if not changed:
            require(line["ppo"]["last"]==old["ppo"]["last"],"training diverged before first missing HP")
    return dict(attempts=len(changed),frames=sum(x[3] for x in changed),cold=sum(x[4] for x in changed),
                seeds=len({x[1] for x in changed}),first=changed[0][0] if changed else None,
                original=ref["totals"]["wins"],corrected=d["totals"]["wins"])


def variant(w,study,out=None):
    ref = load(BUNDLE/"boss/final.json")
    existing = load(BUNDLE/"boss/exposure.json")
    require(w["heads"]["boss"]==ref["actor"],"parent mismatch")
    folder = out/"visible/learn" if out else DEST
    d = load(folder/"final.json")
    net = check_curve(d,"boss",REP,study,ref["init"],rounds=ROUNDS["boss"])
    groups = collect(folder,d) if out else load(DEST/"exposure.json")
    info = compare(d,groups,ref,existing)
    for k,v in (("final",d),("exposure",groups),("changes",info)):
        path = DEST/(k+".json")
        if out and not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            atomic(path,v)
        require(load(path)==v,"different credit record")
    return dict(w,heads=dict(w["heads"],boss=net))


def spec(lock,study,w,split,n,main=None):
    d = evaluation(lock,split,n,{KEY:identify(load(FILE),w)})
    d.update(schema="acts-visible-eval/1",training=study["identity"],main=main,
        primary="Exploratory sensitivity to negative HP observations. Compare Act 2 entry to long-E only.",
        controls="Matched test starts and exact first-boss opening. All other policies are unchanged. "
                 "Require identical trajectories on every seed without boss exposure.",
        analysis="One retraining with the same schedule. Wilson intervals and paired bootstrap with 5000 "
                 "replicates by team seed. Secondary, no correction for multiplicity or training variation.")
    return d


def seal(lock,reg,study,write=False):
    p = parent_test(lock,reg)
    w = parent(lock,reg)
    require(identify(load(FILE),w)==p["design"]["models"][REF],"different reference")
    cfg = spec(lock,study,variant(w,study),"test",p["design"]["teams"],p["identity"])
    require(cfg["seeds"]==p["design"]["seeds"],"changed panel")
    if write and not TEST.exists():
        atomic(TEST,dict(identity=digest(cfg),design=cfg,utc=now()))
    obj = load(TEST)
    require(obj["design"]==cfg and obj["identity"]==digest(cfg),"credit test drift")
    return obj


def run(a):
    lock,bank = training()
    reg,route = continuation(lock,bank)
    study = reserve(reg,a.phase=="reserve")
    if a.phase=="reserve":
        print("RESERVED",study["identity"])
        return
    w = parent(lock,reg)
    if a.phase in ("export","verify"):
        v = variant(w,study,a.out if a.phase=="export" else None)
        print("PASS",v["heads"]["boss"]["model"],load(DEST/"changes.json"))
        return
    if a.phase=="seal":
        print("LOCKED",seal(lock,reg,study,True)["identity"])
        return
    headroom(a.out)
    bind(a.out,bank)
    from act_merged import Fused
    from checks import checksum
    base = None if a.audit else Fused(a.parent,bank)
    with checksum(a.native):
        if a.phase=="train":
            from act_visible_train import train
            train(a.out,study,base,route,original(lock),a.until)
            return
        policy = variant(w,study)
        if a.phase=="test":
            study = seal(lock,reg,study)
        else:
            d = spec(lock,study,policy,"dev",a.size or 128)
            study = dict(identity=digest(d),design=d)
        require(not a.size or a.size==study["design"]["teams"],"wrong size")
        score_panel(a.out,study,base,policy,route,"visible",KEY)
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
