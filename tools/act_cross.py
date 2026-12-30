"""Supplement to the registered encounter panel. Compare the same five heads under three menu policies."""
import argparse
from math import isfinite
from pathlib import Path

import act_choice as m
import act_confirm as c
import act_encounter as e
from act_base import ROOT,BATCH,MODE,digest,load,atomic,require,normalized,now,bind,headroom
from act_audit import first
from act_choice_world import check_fork

N = e.N
PLAN = ROOT/"docs/evidence/acts-cross-plan.json"
TARGET = ROOT/"docs/results-acts-cross"
LOCAL = "cross-v1"
ARMS = {"joined":(False,False),"new-rest":(True,False),
        "joined-combat":(False,True),"rest-combat":(True,True)}
GRID = (("joined","joined-combat"),("new-rest","rest-combat"),("joint","vs-early"))
# The target always remains entry to Act 2. Early fights are secondary diagnostics.
PRIMARY = (("deck-E","rest-combat","combined"),("joined","joined-combat","trained-menu"),
           ("new-rest","rest-combat","rest-menu"),("joined-combat","rest-combat","camp"),
           ("rest-combat","vs-early","route"))
EDGES = (*((a,b,"combat") for a,b in GRID),
         ("joined","new-rest","rest"),("joined-combat","rest-combat","rest"),
         ("new-rest","joint","route"),("rest-combat","vs-early","route"))


def study(create=False):
    reg,assets = e.study()
    identity,_ = m.deploy(reg["design"]["source"])
    dev = load(m.file("dev"))
    m.validate(dev,identity,"dev")
    d = dict(schema="menu-by-encounters/1",encounters=reg["identity"],menus=identity,
             decision_input=dev["digest"],test_start_digest=digest(list(e.fresh())),n=N,batch=BATCH,
             additional={k:list(v) for k,v in ARMS.items()},columns=["learned_rest","all_five_heads"],
             fixed="All four additional arms use joined preparation, the original route and frozen weights only. "
             "Reuse the deck-E, joint and vs-early results from the encounter test. No new independent seeds.",
             reason="After checking the 32-seed menu development split, before inspecting its 1024-seed results "
             "or running the 1536-seed encounter evaluation, add a separate supplementary comparison. "
             "Check whether training under the joined menu transfers when route or camp changes.",
             grid=[list(v) for v in GRID],checks=[list(v) for v in EDGES],
             primary=[list(v) for v in PRIMARY],endpoint="enter",
             statistics="Exact two-sided McNemar tests. Separate Holm family of five, positive effect and adjusted "
             "p < .05 required for supplementary evidence. Also report a conservative sensitivity adjustment "
             "over the original four and these five without changing their registrations. All estimates paired "
             "by start. 5000 paired bootstrap draws with salt 117923. Wilson 95% intervals for proportions. "
             "Differences of differences, progression, second-act outcomes and opponent counts are descriptive.",
             replay="rest-combat",sources={Path(__file__).name:normalized(Path(__file__))})
    if create and not PLAN.exists():
        atomic(PLAN,dict(design=d,identity=digest(d),utc=now()))
    doc = load(PLAN)
    require(doc["design"]==d and doc["identity"]==digest(d),"supplementary protocol changed")
    return doc["identity"],reg,assets


def binding():
    study_id,reg,assets = study()
    weights,menu,nets = e.deploy(reg)
    parent = load(e.TARGET/"test.json")
    previous = e.validate(parent,weights)
    identity = digest(dict(plan=study_id,weights=weights,scores=parent["digest"]))
    return identity,previous,assets,menu,nets


def agent(base,assets,out,key,menu,nets):
    from act_encounter_actor import policy
    rest,combat = ARMS[key]
    return policy(base,assets,out,"vs-early" if combat else "joint",{"rest":menu["rest"]} if rest else {},nets)


def change(a,b,scope):
    if scope!="combat":
        return check_fork(a,b,scope)
    pos = first(a,b,"combat")
    if not pos:
        return None
    _,delta = e.contrast_start(a,b,pos[2])
    require(delta[:2]==list(pos[:2]),"different specialist activation")
    return delta


def validate(doc,identity,previous):
    require(set(doc)=={"id","groups","edges","digest"} and doc["id"]==identity and
            doc["digest"]==digest({k:v for k,v in doc.items() if k!="digest"}) and
            set(doc["groups"])==set(ARMS) and set(doc["edges"])=={x+"_"+y for x,y,_ in EDGES},
            "wrong supplement")
    rows = {k:previous[k] for k in ("deck-E","joint","vs-early")}
    for key in ARMS:
        d = doc["groups"][key]
        require(set(d)=={"rows","native","seconds"} and len(d["rows"])==N and
                len(d["seconds"])==len(d["native"])==N//BATCH,"wrong arm length")
        rows[key] = d["rows"]
        for i,(r,s) in enumerate(zip(rows[key],e.fresh(),strict=True)):
            c.shape(r,i,s)
            require((r["index"],r["seed"],r["priority"])==tuple(rows["deck-E"][i][k]
                    for k in ("index","seed","priority")),"not the same reference start")
        for j,(proof,t) in enumerate(zip(d["native"],d["seconds"],strict=True)):
            require(proof==c.clean(d["rows"][j*BATCH:(j+1)*BATCH]) and type(t) in (int,float) and
                    isfinite(t) and 0<t<1.e8,"native receipt mismatch")
    for x,y,k in EDGES:
        for a,b,v in zip(rows[x],rows[y],doc["edges"][x+"_"+y],strict=True):
            if v is None:
                require(a==b,"unexplained divergence")
                continue
            step,seat,cause = v
            require(type(step) is int and 0<step<min(a["steps"],b["steps"]) and type(seat) is int and
                    seat in (0,1) and a["trace"]!=b["trace"],"invalid changed step")
            if k=="combat":
                require(cause in e.CUES,"unrelated enemy")
                phase = e.CUES[cause][0]
                if phase=="boss":
                    require(a["boss_prefix"]==b["boss_prefix"] and cause in a["boss_enemy"].split("+"),
                            "wrong first boss")
                if phase=="early":
                    require(a["a2_prefix"]==b["a2_prefix"] and a["fight2"] and a["enter"]==b["enter"],
                            "early fight changed act one")
            else:
                require(cause==k,"unrelated menu")
    return rows


def run(a):
    from checks import checksum
    from act_merged import Fused
    identity,previous,assets,menu,nets = binding()
    root = a.out/LOCAL
    bind(a.out,assets[0])
    bind(root,dict(study=identity))
    n = a.until or N
    require(0<n<=N and n%BATCH==0,"whole batches only")
    base = None if a.audit else Fused(a.parent,assets[0])
    parent = load(e.TEST)["identity"]
    out = dict(id=identity,groups={k:dict(rows=[],native=[],seconds=[]) for k in ARMS},
               edges={x+"_"+y:[] for x,y,_ in EDGES})
    with checksum(a.native):
        for i in range(0,n,BATCH):
            tokens = e.fresh()[i:i+BATCH]
            raw = {}
            for k in ("joint","vs-early"):
                rows,v,_,_ = c.block(a.out/e.ROOTDIR/"test"/k,k,parent,i,tokens,"test",None)
                require(v==previous[k][i:i+BATCH],"different original test")
                raw[k] = rows
            for k in ARMS:
                headroom(a.out)
                headroom(root)
                pi = agent(base,assets,a.out,k,menu,nets) if base else None
                rows,v,proof,sec = c.block(root/k,k,identity,i,tokens,"test",pi)
                raw[k] = rows
                entry = out["groups"][k]
                entry["rows"].extend(v)
                entry["native"].append(proof)
                entry["seconds"].append(sec)
            for x,y,scope in EDGES:
                out["edges"][x+"_"+y].extend(change(u,v,scope) for u,v in zip(raw[x],raw[y],strict=True))
            del raw,rows
            print(now()[11:19],"cross-checked",i+BATCH,"/",n,flush=True)
    if base:
        from act_model import torch
        base.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU load")
    if n==N:
        out["digest"] = digest(out)
        validate(out,identity,previous)
        m.written(root/"verified.json",out,True)
    print("PASS",n,"supplementary starts for four strategies")


def main(a):
    if a.action in ("register","verify"):
        print("Registered cross comparison",study(a.action=="register")[0])
    elif a.action=="test":
        run(a)
    else:
        identity,prev,_,_,_ = binding()
        target = TARGET/"test.json"
        doc = load(a.out/LOCAL/"verified.json" if a.action=="export" else target)
        validate(doc,identity,prev)
        m.written(target,doc,a.action=="export")
        print("PASS",N,"supplemental starts from existing test",doc["digest"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","verify","test","export","check"))
    p.add_argument("--out",type=Path,default=ROOT/".local/acts-v2")
    p.add_argument("--parent",type=Path,default=ROOT/".local/published")
    p.add_argument("--native",type=Path)
    p.add_argument("--until",type=int,default=0)
    p.add_argument("--audit",action="store_true")
    main(p.parse_args())
