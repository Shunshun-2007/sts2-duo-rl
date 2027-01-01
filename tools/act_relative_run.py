"""Sequential, restartable 2x2 switched scoring experiment and an independent reference run."""
import act_base as b
import act_duel_bank as d
import act_duel_protocol as p
import act_duel_eval as e
import act_relative as rel
import act_relative_eval as exp

from act_base import BATCH,headroom,digest,require,now,load
from act_duel_run import trial
from act_merged import Fused
from act_relative_model import Combined,torch
from checks import checksum


def evaluate(a):
    dev = a.action=="dev"
    home = a.out/d.LOCAL
    top = home/rel.SUB
    root = top/a.action
    headroom(a.out)
    headroom(home)
    identity,assets,menu,nets,models,choice,original = exp.design(a.action)
    panel = d.tokens("dev") if dev else rel.panel()
    n = a.until or len(panel)
    require(0<n<=len(panel) and n%BATCH==0 and (not a.audit or n==len(panel)),"partial block")
    b.bind(a.out,assets[0])
    b.bind(root,dict(id=identity))
    base = None if a.audit else Fused(a.parent,assets[0])
    names = p.DEV if dev else rel.ARMS
    doc = dict(id=identity,split=a.action,groups={k:dict(rows=[],batches=[]) for k in names},edges={})
    def play(i,keys,edges,skip=()):
        raw,public = {},{}
        for key in keys:
            for folder in (a.out,home,top,root):
                headroom(folder)
            actor = None
            if base is not None and key not in skip:
                prior = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
                if dev:
                    heads = e.heads(key,models[rel.BOTH],choice)
                    relative = tuple(heads)
                else:
                    heads,relative = exp.policy(key,models,choice)
                actor = Combined(prior,heads,relative)
            raw[key],rows,proof,public[key] = trial(root/key,key,identity,i,panel[i:i+BATCH],a.action,actor)
            g = doc["groups"][key]
            if key in skip:
                require(g["rows"][i:i+BATCH]==rows and g["batches"][i//BATCH]==proof,"changed arm")
            else:
                g["rows"].extend(rows)
                g["batches"].append(proof)
            if dev and key==d.PARENT:
                require(rows==original["groups"][d.PARENT]["rows"][i:i+BATCH],"different dev control")
        for x,y,room in edges:
            paired = zip(raw[x],raw[y],public[x],public[y],strict=True)
            changes = [exp.joint_fork(u,v,g,h,room) for u,v,g,h in paired]
            doc["edges"].setdefault(x+"|"+y,[]).extend(changes)
            for j,delta in enumerate(changes,i):
                exp.check_difference(doc["groups"][x]["rows"][j],doc["groups"][y]["rows"][j],delta,room)
        if not dev:
            p.check_square([doc["edges"][x+"|"+y][i:] for x,y,_ in rel.EDGES])
        if not a.audit or i+BATCH==n:
            print(now()[11:19],"relative",a.action,"matched",i+BATCH,"/",n,"new arms",len(keys)-len(skip),flush=True)

    with checksum(a.native):
        for i in range(0,n,BATCH):
            play(i,names[:-1] if dev else names,p.edges("dev") if dev else exp.EDGES)
        if dev and n==len(panel):
            choice = p.pick({k:v["rows"] for k,v in doc["groups"].items()})
            used = tuple(p.chosen_key(k,choice) for k in d.ROOMS)
            print("Frozen relative EMA",choice,flush=True)
            for i in range(0,n,BATCH):
                play(i,(*used,"duo"),p.edges("dev",choice)[-2:],used)
    if base:
        base.fixed()
    require(not torch.cuda.is_initialized(),"unexpected GPU use")
    if n==len(panel):
        doc["selected"] = choice
        doc["digest"] = digest(doc)
        def check(v):
            if dev:
                p.validate(v,identity,"dev")
                return exp.selection(original,v)
            exp.validate(v,identity,choice)
            return choice
        decision = check(doc)
        local = root/"verified.json"
        if not a.audit:
            e.compact(local,doc)
        else:
            require(load(local)==doc,"raw receipt differs")
            path = rel.OUT/(a.action+".json")
            if path.exists():
                prev = load(path)
                require(check(prev)==decision and e.content(doc)==e.content(prev),"different team evidence")
            else:
                e.compact(path,doc)
        print("Verified selection",decision,flush=True)
    print("PASS",a.action,n,"natural openings",len(names),"deployments per opening at completion")
