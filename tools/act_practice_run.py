"""One simulation worker, both actors sharing the same room weights. No special dispatch by enemy."""
import act_practice as study
import act_duel_train as trainer
import act_duel as u
import act_duel_bank as d
import act_duel_eval as ev
import act_relative_eval as exp
from act_base import BATCH,headroom,bind,load,atomic,require,digest,now
from act_duel_opt import Learner
from act_duel_run import trial
from act_relative_model import SplitLearner,Combined,torch


def warm(room,weights):
    learner = (SplitLearner if room=="Boss" else Learner)()
    reset = dict(learner.pack(),net=weights,ema=weights)
    learner.restore(reset)
    require(learner.epoch==learner.optimizer.steps==0 and learner.pack()==reset,"unmatched warm start")
    return learner


def fit(a,config,pi,root,pools,kind,room,n):
    identity,plan,_,_,_,initial,_,env = config
    pool = {i:pools[room][i] for i in sorted(env[room][1][kind])}
    require(digest(sorted(pool))==plan["selection"][room][kind],"practice source mismatch")
    learner = warm(room,initial[room])
    folder = root/kind/room
    blocks = []
    for t in range(0,n,u.BLOCK):
        for directory in (a.out,a.out/d.LOCAL,root):
            headroom(directory)
        before = learner.pack()
        tag = dict(study=identity,room=room,practice=kind,first=t,before=digest(before))
        stamp = folder/f"done-{t//u.BLOCK:03}.json"
        new = not stamp.exists()
        if new:
            require(pi is not None,"missing practice block")
            mark = trainer.generate(folder,tag,pool,pi,learner)
        else:
            mark = load(stamp)
        state,proof = trainer.audit(folder,mark,tag,pool,before)
        learner.restore(state)
        if new:
            atomic(stamp,mark)
        blocks.append(proof)
        if new or t+u.BLOCK==n:
            print(now()[11:19],"practice",kind,room,t+u.BLOCK,"/",n,
                  "sps",round(proof["native"]["decisions"]/proof["seconds"],1),flush=True)
    if n==study.UPDATES:
        doc = dict(identity=identity,room=room,kind=kind,blocks=blocks,final=learner.ema.pack())
        doc["digest"] = digest(doc)
        study.check_training(doc,config,kind,room)
        d.m.written(root/kind/(room+".json"),doc,not a.audit)
        if a.audit:
            path = study.file(kind,room)
            if path.exists():
                old = load(path)
                study.check_training(old,config,kind,room)
                def same(v):
                    return v["final"],[{k:w for k,w in g.items() if k!="seconds"} for g in v["blocks"]]
                require(same(old)==same(doc),"different practice trajectory or weights")
            else:
                d.m.written(path,doc,True)


def train(a,config):
    identity,_,assets,menu,nets,_,bank,_ = config
    n = a.until or study.UPDATES
    require(0<n<=study.UPDATES and n%u.BLOCK==0 and (n==study.UPDATES or not a.audit),"bad practice budget")
    home = a.out/d.LOCAL
    root = home/study.SUB/"learn"
    bind(a.out,assets[0])
    bind(home,dict(bank=bank["bank"]))
    bind(root,dict(id=identity))
    for folder in (a.out,home,root):
        headroom(folder)
    with trainer.checksum(a.native):
        pools,_ = trainer.extract(home,load(u.REG),bank)
        base = None if a.audit else trainer.Fused(a.parent,assets[0])
        prior = None if base is None else d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
        for kind in study.KINDS:
            for room in d.ROOMS:
                fit(a,config,prior,root,pools,kind,room,n)
        if base:
            base.fixed()
    if a.audit:
        study.trained(config)
    require(not torch.cuda.is_initialized(),"unexpected GPU")
    print("PASS matched start weights and both practice schedules",n,"updates each")


def test(a,config):
    identity,actors,weights = study.test_design(config)
    assets,menu,nets = config[2:5]
    seeds = study.panel()
    n = a.until or len(seeds)
    require(0<n<=len(seeds) and n%BATCH==0 and (n==len(seeds) or not a.audit),"bad practice evaluation size")
    home = a.out/d.LOCAL
    root = home/study.SUB/"test"
    bind(a.out,assets[0])
    bind(home,dict(bank=config[1]["bank"]))
    bind(root,dict(id=identity))
    base = None if a.audit else trainer.Fused(a.parent,assets[0])
    doc = dict(id=identity,split="test",selected=actors,edges={},
               groups={k:dict(rows=[],batches=[]) for k in study.ARMS})
    with trainer.checksum(a.native):
        for i in range(0,n,BATCH):
            raw,logs = {},{}
            for k in study.ARMS:
                for folder in (a.out,home,root):
                    headroom(folder)
                agent = None
                if base is not None:
                    prior = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
                    agent = Combined(prior,weights[k],("Boss",))
                raw[k],rows,proof,logs[k] = trial(root/k,k,identity,i,seeds[i:i+BATCH],"test",agent)
                doc["groups"][k]["rows"].extend(rows)
                doc["groups"][k]["batches"].append(proof)
            for x,y,room in study.EDGES:
                pairs = zip(raw[x],raw[y],logs[x],logs[y],strict=True)
                changes = [exp.joint_fork(r,s,f,g,room) for r,s,f,g in pairs]
                doc["edges"].setdefault(x+"|"+y,[]).extend(changes)
                for j,delta in enumerate(changes,i):
                    exp.check_difference(doc["groups"][x]["rows"][j],doc["groups"][y]["rows"][j],delta,room)
            study.p.check_square([doc["edges"][x+"|"+y][i:] for x,y,_ in study.SQUARE])
            if not a.audit or i+BATCH==n:
                print(now()[11:19],"practice test matched",i+BATCH,"/",n,flush=True)
    if base:
        base.fixed()
    require(not torch.cuda.is_initialized(),"unexpected GPU")
    if n==len(seeds):
        doc["digest"] = digest(doc)
        study.validate(doc,identity,actors)
        local = root/"verified.json"
        if not a.audit:
            ev.compact(local,doc)
        else:
            require(load(local)==doc,"inconsistent local reproduction")
            path = study.OUT/"test.json"
            if path.exists():
                ref = load(path)
                study.validate(ref,identity,actors)
                require(ev.content(doc)==ev.content(ref),"different matched panel")
            else:
                ev.compact(path,doc)
    print("PASS practice",n,"paired starts per arm")
