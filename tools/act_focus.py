"""Preregister one deck-only continuation after the preparation development ablation."""
from collections import Counter
from pathlib import Path
import math
import argparse
from act_base import (ROOT,TOOL,BATCH,require,load,atomic,digest,normalized,now,bind,headroom,token)
from act_plan import training,STREAMS,SCOUT,scout_ids
from act_proof import RELEASE,native_check,valid_hash
from act_eval import result,controller,design
from act_path_eval import PathAgent
from act_continue import reserve as continued
from act_prep_spec import (reserve as prep_reserve,validate_weights,schedule_check,PER,LANES,parent_id)
from act_prep import weights,publish as original,seal as prep_panel,model

KEY,REF = "focus-deck","ready-deck"
TRAIN = ROOT/"docs/evidence/acts-focus.json"
TEST = ROOT/"docs/evidence/acts-focus-test.json"
DEST = RELEASE/"focus.json"
N,REP,RNG,START = 96,9951,6095423,3200


def indices(t):
    require(0<=t<N,"bad focused training epoch")
    return list(range(START+t*PER,START+(t+1)*PER))


def fresh(lock):
    selected = [i for t in range(N) for i in indices(t)]
    scout = load(RELEASE/str(STREAMS[0])/"scout/summary.json")
    require(scout["study"]==lock["identity"] and scout["rep"]==STREAMS[0] and scout["games"]["teams"]==SCOUT,
            "the first stream used more than 128 scout seeds")
    native_check(scout["proof"],SCOUT,scout["games"]["steps"],SCOUT//BATCH)
    # Earlier scouts are complete. Use only the unused tail of the first scout allocation.
    require(len(selected)==len(set(selected))==768 and START==scout_ids(STREAMS[0],SCOUT//BATCH)[0]
            and max(selected)<scout_ids(STREAMS[1],0)[0] and set(selected).isdisjoint(schedule_check()),
            "focused training allocation")
    return dict(first=selected[0],last=selected[-1],count=len(selected),scout=digest(scout),
                seeds=digest([token("train",i) for i in selected]))


def reserve(lock,reg,ready,write=False):
    parent = original(lock,reg,ready)
    names = ("focus","focus_train","prep_model","prep_train","prep_spec","prep","ppo","path_eval",
             "continue","eval","batch","scores","controller","host","plan")
    case = dict(schema="acts-focus/1",study=ready["identity"],initial=parent["model"],key=KEY,
        reference=REF,allocation=fresh(lock),rounds=N,rep=REP,rng=RNG,per=PER,lanes=LANES,
        rationale="On 128 development openings, changes to card rewards alone reached Act 2 on 23 seeds "
                  "vs 7 under long-E. Does further training on these decisions improve the result?",
        update="Start from the final menu EMA with reset Adam. For each new training seed, play one "
               "fixed ready-deck reference and three independent on-policy lanes. Sample only the "
               "seat's eligible Act 1 card offers before the boss. Freeze all other choices including "
               "the potion, route, camp, shop, boss and early Act 2 heads. Keep all seeds. Use the same "
               "team payoff, other-three baseline, PPO clipping and last EMA as the preparation study.",
        comparison="One additional exploratory comparison against ready-deck for Act 2 entry from RESET. "
                   "Use the entire shared test panel. No checkpoint or seed selection. No pooling.",
        sources={name:normalized(TOOL/("act_"+name+".py")) for name in names})
    if write and not TRAIN.exists():
        atomic(TRAIN,dict(identity=digest(case),design=case,utc=now()))
    data = load(TRAIN)
    require(data["identity"]==digest(case) and data["design"]==case,"changed focused training design")
    return data


def unchanged(before,after):
    a,b = before["params"],after["params"]
    require(a["card"][1024:]==b["card"][1024:] and a["weights"][2:]==b["weights"][2:],
            "non-deck weights changed")


def validate_line(t,g,p,prev):
    require(g["teams"]==PER*LANES and g["control"]==PER and g["sample"]==PER*(LANES-1)
            and g["resources"]==0 and g["offer"]==p["actions"]==g["seat0"]+g["seat1"]>0
            and 0<=g["mixed"]<=PER and 0<=g["control_enter"]<=g["control_boss"]<=PER
            and 0<=g["sample_enter"]<=g["sample_boss"]<=g["sample"]
            and all(type(v) is int and v>=0 for v in g.values()) and p["before"]==prev
            and 1<=p["passes"]<=5 and 0<=p["error"]<5.e-5 and 0<p["grad"] and p["sd"]>=0
            and all(math.isfinite(p[k]) for k in ("grad","sd","kl"))
            and valid_hash(p["after"]) and valid_hash(p["ema"]) and p["after"]!=prev and 0<=t<N,
            "invalid focus update")


def check(data,study,w,initial):
    require(data["study"]==study["identity"] and data["parent"]==parent_id(w)
            and len(data["curve"])==len(data["proof"])==N and data["seconds"]>0 and math.isfinite(data["seconds"])
            and validate_weights(initial)==study["design"]["initial"],"bad focus evidence")
    totals = Counter()
    previous = initial["model"]
    for t,(line,proof) in enumerate(zip(data["curve"],data["proof"],strict=True)):
        p,g = line["ppo"],line["games"]
        require(line["epoch"]==t and line["indices"]==indices(t) and len(proof)==3
                and valid_hash(proof[2]) and proof[1]["teams"]==g["teams"] and proof[1]["decisions"]==g["steps"],
                "incomplete focus epoch")
        validate_line(t,g,p,previous)
        previous = p["after"]
        totals.update(g)
    require(dict(totals)==data["totals"] and min(totals["seat0"],totals["seat1"])>0 and
            validate_weights(data["actor"])==p["ema"]!=initial["model"],"focus coverage")
    unchanged(initial,data["actor"])
    native_check(data["proof"],N*LANES*PER,totals["steps"],N)
    return data["actor"]


def publish(study,w,initial,out=None):
    if out:
        data = load(out/"focus/learn/final.json")
        check(data,study,w,initial)
        if not DEST.exists():
            atomic(DEST,data)
        require(data==load(DEST),"focused deployment differs")
    return check(load(DEST),study,w,initial)


def spec(lock,study,w,actor,split,n,base=None):
    d = design(lock,split,n,{KEY:model(w,actor,REF)})
    d.update(schema="acts-focus-eval/1",training=study["identity"],main=base,
             primary="Exploratory. Change in Act 2 entry probability from ready-deck to focus-deck.",
             controls="Only replace Act 1 card offer weights. Compare one deterministic run per seed.",
             analysis="Fixed paired team panel. Wilson intervals by arm and 5000 paired seed bootstrap "
                      "replicates for effects. One training run, no multiplicity adjustment.")
    return d


def seal(lock,reg,ready,study,write=False):
    base = prep_panel(lock,reg,ready)
    w,x = weights(lock,reg),original(lock,reg,ready)
    a = publish(study,w,x)
    d = spec(lock,study,w,a,"test",base["design"]["teams"],base["identity"])
    require(d["seeds"]==base["design"]["seeds"] and model(w,x,REF)==base["design"]["models"][REF],
            "different reference or test seeds")
    if write and not TEST.exists():
        atomic(TEST,dict(design=d,identity=digest(d),utc=now()))
    v = load(TEST)
    require(v["design"]==d and v["identity"]==digest(d),"altered focus test")
    return v


def run(a):
    lock,bank = training()
    reg,route = continued(lock,bank)
    ready = prep_reserve(reg)
    study = reserve(lock,reg,ready,a.phase=="reserve")
    if a.phase=="reserve":
        print("FOCUS",study["identity"])
        return
    w,x = weights(lock,reg),original(lock,reg,ready)
    if a.phase in ("verify","export"):
        print("FOCUS",publish(study,w,x,a.out if a.phase=="export" else None)["model"])
        return
    if a.phase=="seal":
        print("SEALED",seal(lock,reg,ready,study,True)["identity"])
        return
    bind(a.out,bank)
    headroom(a.out)
    headroom(a.out/"focus")
    from act_merged import Fused
    from checks import checksum
    from act_prep_model import Prepared
    base = None if a.audit else Fused(a.parent,bank)
    core = PathAgent(controller(base,w),route,3) if base else None
    with checksum(a.native):
        if a.phase=="train":
            from act_focus_train import train
            train(a.out,study,w,x,core,a.until)
            return
        actor = publish(study,w,x)
        if a.phase=="test":
            protocol = seal(lock,reg,ready,study)
        else:
            d = spec(lock,study,w,actor,"dev",128)
            protocol = dict(identity=digest(d),design=d)
        require(not a.size or a.size==protocol["design"]["teams"],"different sample size")
        policy = Prepared(core,actor,REF,a.out) if core else None
        result(a.out/"focus",protocol,KEY,policy)
    if base:
        base.fixed()
    print("PASS",a.phase,KEY)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("reserve","train","verify","export","dev","seal","test"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--size",type=int,default=0)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    run(p.parse_args())
