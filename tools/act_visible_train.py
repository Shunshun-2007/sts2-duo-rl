"""Sensitivity run for missing public HP. Reuse the original PPO rollout and optimizer."""
from collections import Counter,defaultdict

from act_base import require,load,atomic,digest,now,headroom
from act_continue import BUNDLE,ROUNDS,REP
from act_plan import BLOCK
from act_train import collect_starts,pool_digest,persist
from act_rescue_train import verified
from act_continue_train import generate,checked
from act_ppo import Learner
from act_model import torch
from act_proof import check_curve


def visible_credit(games):
    """Modify only per-event copies held for learning, after every native STEP is over."""
    changed = []
    for g in games:
        require(g.row["target"]=="boss" and g.events,"expect boss events")
        indices = sorted(g.events)
        require(indices==list(range(indices[0],indices[-1]+1)),"incomplete boss sequence")
        # p[17] is summed HP / 120. p[20] is the least visible HP / 60.
        missing = [i for i in indices if g.events[i].public[20]<0 or g.events[i].public[17]<0]
        if not missing:
            continue
        cold = missing[0]==indices[0]
        if cold:
            for i in indices:
                g.events[i].public[17] = 0.
        else:
            for i in missing:
                g.events[i].public[17] = g.events[i-1].public[17]
        changed.append([g.row["index"],g.row["lane"],len(missing),int(cold)])
    return changed


class Credit(Learner):
    def update(self,games):
        fixes = visible_credit(games)
        return dict(**super().update(games),unreadable=fixes)


def train(out,study,base,route,parent,until):
    goal = "boss"
    require(0<=until<=ROUNDS[goal] and until%BLOCK==0,"use four-update blocks")
    folder = out/"visible/learn"
    folder.mkdir(parents=True,exist_ok=True)
    persist(folder/"study.json",study)
    pool = defaultdict(list)
    for r in verified(out/"continue/learn/climb",BUNDLE/"climb/final.json"):
        collect_starts([r],goal,pool)
    ref = load(BUNDLE/"boss/final.json")
    initial = parent["heads"][goal]
    entry = dict(study=study["identity"],rep=REP,goal=goal,init=initial["model"],size=len(pool),
                 starts=sum(map(len,pool.values())),pool=pool_digest(pool))
    require(all(entry[k]==ref[k] for k in entry if k!="study"),"different sources or initialization")
    learner = Credit(initial)
    curve,proof,seconds,total = [],[],0.,Counter()
    frames = 0
    for t in range(0,until or ROUNDS[goal],BLOCK):
        headroom(out)
        headroom(out/"visible")
        before = learner.pack()
        tag = dict(**entry,first=t,before=digest(before))
        path = folder/f"done-{t//BLOCK:03}.json"
        fresh = not path.is_file()
        if fresh:
            require(base is not None,"incomplete visible-HP run")
            mark = generate(folder,tag,learner,pool,base,route,parent)
        else:
            mark = load(path)
        resume,rows,native = checked(folder,mark,tag,pool,before["net"]["model"])
        learner.restore(resume)
        p = [digest([r["trace"] for r in rows]),native,mark["after"]]
        proof.append(p)
        seconds += mark["seconds"]
        curve.extend(mark["curve"])
        for line in mark["curve"]:
            total.update(line["games"])
            frames += sum(v[2] for v in line["ppo"]["unreadable"])
        if not frames:
            require(p==ref["proof"][t//BLOCK],"different training before first correction")
        if fresh:
            atomic(path,mark)
        print(now()[11:19],"visible HP",t+BLOCK,"wins",total["wins"],"/",total["attempts"],
              "unreadable frames",frames,"sps",round(total["steps"]/seconds,1),flush=True)
    if until:
        return
    d = dict(**entry,actor=learner.ema.pack(),curve=curve,proof=proof,seconds=seconds,totals=dict(total))
    check_curve(d,goal,REP,study,initial["model"],rounds=ROUNDS[goal])
    require(not torch.cuda.is_initialized(),"unexpected GPU")
    persist(folder/"final.json",d)
    print("PASS missing HP credit",flush=True)
