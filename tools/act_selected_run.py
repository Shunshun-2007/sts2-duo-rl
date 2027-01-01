"""Re-validate existing raw starts and run only the two missing full-game arms for a panel."""
import act_selected as s
import act_duel_bank as d
import act_duel_eval as ev
import act_duel_protocol as p
import act_relative as rel
from act_base import headroom,bind,require,load,digest,now,BATCH
from act_duel_run import trial
from act_merged import Fused
from act_relative_model import torch,Combined
from checks import checksum


def run(a,config):
    identity,plan,(_,assets,menu,nets,models,selected,_) = config
    panel = a.panel
    seeds = s.tokens(panel)
    n = a.until or len(seeds)
    require(n%BATCH==0 and 0<n<=len(seeds) and (not a.audit or n==len(seeds)),"bad budget")
    home = a.out/d.LOCAL
    reference = home/(rel.SUB if panel=="relative" else "")/"test"
    root = home/s.SUB/panel
    headroom(a.out)
    headroom(home)
    source = s.base(panel,plan)
    source_id = ev.content(source)
    require(load(reference/"lock.json")==dict(id=source["id"]),"unmatched source run")
    bind(a.out,assets[0])
    bind(root,dict(id=identity,panel=panel,ref=source_id))
    added = s.missing(panel)
    result = dict(id=identity,split=panel,selected=dict(base=source_id),edges={},
                  groups={k:dict(rows=[],batches=[]) for k in added})
    base = None if a.audit else Fused(a.parent,assets[0])
    with checksum(a.native):
        for i in range(0,n,BATCH):
            raw,rows,logs = {},{},{}
            part = seeds[i:i+BATCH]
            for key in (*s.REUSE[panel],*added):
                for folder in (a.out,home,root):
                    headroom(folder)
                old = s.REUSE[panel].get(key)
                if old is not None:
                    raw[key],rows[key],proof,logs[key] = trial(reference/old,old,source["id"],i,part,"test",None)
                    before = source["groups"][old]
                    require(rows[key]==before["rows"][i:i+BATCH] and proof[0]==before["batches"][i//BATCH][0],
                            "changed native replay or public timeline")
                else:
                    agent = None
                    if base is not None:
                        prior = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
                        agent = Combined(prior,*s.policy(key,models,selected))
                    raw[key],rows[key],proof,logs[key] = trial(root/key,key,identity,i,part,"test",agent)
                    result["groups"][key]["rows"].extend(rows[key])
                    result["groups"][key]["batches"].append(proof)
            for x,y,room in s.EDGES:
                pairs = zip(raw[x],raw[y],logs[x],logs[y],strict=True)
                changes = [p.fork(u,v,f,g,room) for u,v,f,g in pairs]
                result["edges"].setdefault(x+"|"+y,[]).extend(changes)
                for left,right,delta in zip(rows[x],rows[y],changes,strict=True):
                    p.check_difference(left,right,delta,room)
            p.check_square([result["edges"][x+"|"+y][i:] for x,y,_ in s.SQUARE])
            if not a.audit or i+BATCH==n:
                print(now()[11:19],"selected",panel,i+BATCH,"/",n,"added",*added,flush=True)
    if base:
        base.fixed()
    require(not torch.cuda.is_initialized(),"unexpected GPU use")
    if n==len(seeds):
        result["digest"] = digest(result)
        s.validate(result,panel,identity,source)
        local = root/"verified.json"
        if not a.audit:
            ev.compact(local,result)
        else:
            require(load(local)==result,"different raw verification")
            path = s.OUT/(panel+".json")
            if path.exists():
                original = load(path)
                s.validate(original,panel,identity,source)
                require(ev.content(original)==ev.content(result),"conflicting evidence")
            else:
                ev.compact(path,result)
    print("PASS",panel,n,"paired resets, two new arms and three verified controls")
