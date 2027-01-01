"""Reuse the same vetted sampler, critic, prefix receipts, optimizer audit and native host."""
import uuid

import act_duel as u
import act_relative as rel
import act_duel_train as trainer
from act_base import require,headroom,load,atomic,digest,now,bind
from act_relative_model import SplitLearner,Combined,torch
from act_duel_bank import c,m,f,LOCAL,PARENT,ROOMS,tokens,record


def exercise(root,ref,pi,learned,entries):
    n = max(next(i for i,v in enumerate(entries) if k in v["openings"]) for k in ROOMS)+1
    for label,values in (("initial",{k:u.initial() for k in ROOMS}),("trained",learned)):
        actor = Combined(pi,values,ROOMS)
        rows,_,_,_ = c.block(root/label,label,ref,0,tokens("train")[:n],"train",actor)
        require({x[1] for vv in actor.records for x in vv}==set(ROOMS),"incomplete room coverage")
        if label=="initial":
            require([record(r) for r in rows]==entries[:n],"initialization drift")
    print("PASS zero-output equivalence and two-room coverage",n,flush=True)


def run(a,reg,assets,menu,nets,bank):
    qa = a.action=="qa"
    count = u.BLOCK if qa else a.until or u.EPOCHS
    require(0<count<=u.EPOCHS and count%u.BLOCK==0 and (not a.audit or count==u.EPOCHS) and
            (not qa or not (a.until or a.audit)),"invalid training budget")
    home = a.out/LOCAL
    top = home/rel.SUB
    root = top/("qa-"+uuid.uuid4().hex[:10] if qa else "learn")
    bind(a.out,assets[0])
    bind(home,dict(bank=reg["design"]["parent"]))
    bind(root,dict(id=reg["identity"]))
    for directory in (a.out,home,top):
        headroom(directory)
    with trainer.checksum(a.native):
        pools,entries = trainer.extract(home,reg,None if qa else bank)
        print("Paired relative starts",{k:len(v) for k,v in pools.items()},flush=True)
        pi = None
        if not a.audit:
            base = trainer.Fused(a.parent,assets[0])
            pi = f.policy(base,assets,a.out,PARENT,menu,nets)
        learned,reports = {},{}
        for room,pool in pools.items():
            folder = root/room
            learner = SplitLearner()
            blocks,models = [],{}
            for t in range(0,count,u.BLOCK):
                for directory in (a.out,home,top,root):
                    headroom(directory)
                path = folder/f"done-{t//u.BLOCK:03}.json"
                before = learner.pack()
                tag = dict(study=reg["identity"],room=room,first=t,before=digest(before))
                new = not path.exists()
                if new:
                    require(pi is not None,"missing trained block")
                    mark = trainer.generate(folder,tag,pool,pi,learner)
                else:
                    mark = load(path)
                state,proof = trainer.audit(folder,mark,tag,pool,before)
                learner.restore(state)
                if new:
                    atomic(path,mark)
                blocks.append(proof)
                if t+u.BLOCK in (u.MID,u.EPOCHS):
                    models[str(t+u.BLOCK)] = state["ema"]
                lines = [v for update in proof["updates"] for v in update["games"]]
                if new or t+u.BLOCK==count:
                    print(now()[11:19],"relative",room,t+u.BLOCK,"/",count,"wins",sum(v[7] for v in lines),
                          "of",len(lines),"sampled",[sum(v[i] for v in lines) for i in (5,6)],
                          "sps",round(proof["native"]["decisions"]/proof["seconds"],1),flush=True)
            if qa:
                learned[room] = learner.ema.pack()
            if count==u.EPOCHS:
                report = dict(identity=reg["identity"],room=room,models=models,blocks=blocks)
                report["digest"] = digest(report)
                u.validate(report,reg,bank,room)
                rel.same_jobs(load(u.model_path(room)),report)
                m.written(root/(room+".json"),report,not a.audit)
                reports[room] = report
        if qa:
            exercise(root,reg["identity"],pi,learned,entries)
        if a.audit:
            for k,v in reports.items():
                dst = rel.path(k)
                if dst.exists():
                    stored = load(dst)
                    u.validate(stored,reg,bank,k)
                    u.same_run(stored,v)
                else:
                    m.written(dst,v,True)
        if pi:
            pi.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU")
        print("PASS",a.action,"relative policy, paired replay, optimizer and both seats")
