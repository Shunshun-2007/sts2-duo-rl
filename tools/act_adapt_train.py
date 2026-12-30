"""Greedy training banks before and after the first specialist. One offline host at a time."""
from collections import defaultdict,Counter
from act_base import (BATCH,load,atomic,digest,require,now,headroom,run_block,read_block)
from act_plan import BLOCK
from act_adapt import (FIRST,COUNT,REP,ROUNDS,GOALS,KEYS,REF,variant,preparation,summarize,matched,
                       check_bank,verify)
from act_train import block_at,persist,collect_starts,pool_digest
from act_continue_train import generate,checked
from act_visible_train import Credit
from act_ppo import Learner
from act_model import torch
from act_exposure import collect


def gather(out,root,study,w,x,goal,policy,prior,until):
    folder = root/("runs-"+goal)
    folder.mkdir(exist_ok=True)
    ident = preparation(w,x,REF)
    totals,seconds,proof = [],[],[]
    pool = defaultdict(list)
    for j in range(COUNT//BATCH):
        if until==1 and j:
            return None,None
        headroom(out)
        headroom(out/"adapt")
        start = FIRST+j*BATCH
        ids = range(start,start+BATCH)
        tag = dict(study=study["identity"],controller=ident,goal=goal,first=start)
        path = folder/f"done-{j:03}.json"
        fresh = not path.exists()
        if fresh:
            require(policy is not None,"incomplete training bank")
            mark = dict(**tag,**run_block(block_at(folder,j),policy,ids,"train"))
            policy.fixed()
        else:
            mark = load(path)
        require(all(mark[k]==v for k,v in tag.items()),"wrong bank source")
        rows,counts = read_block(folder,mark,ids,"train")
        summary = [summarize(r) for r in rows]
        if prior:
            matched(summary,prior["rows"][j*BATCH:(j+1)*BATCH])
        collect_starts(rows,goal,pool)
        proof.append([digest(summary),counts])
        totals += summary
        seconds.append(mark["seconds"])
        if fresh:
            atomic(path,mark)
        print(now()[11:19],"deck bank",goal,len(totals),"/",COUNT,"openings",len(pool),
              "enter",sum(y[5] for y in totals),"sps",round(sum(y[2] for y in totals)/sum(seconds),1),flush=True)
    data = dict(study=study["identity"],goal=goal,controller=ident,rows=totals,seconds=seconds,proof=proof)
    starts = check_bank(data,study,w,x,goal,prior)
    require(starts and set(starts)==set(pool) and all(len(v)==1 and
            (v[0].key,v[0].source,v[0].step)==starts[i] for i,v in pool.items()),"unverified source")
    persist(root/("bank-"+goal+".json"),data)
    return data,pool


def train(out,study,w,x,base,route,deploy,until):
    require(until in (0,1,BLOCK),"use 1 for the first bank batch or 4 for the first PPO block")
    root = out/"adapt/learn"
    root.mkdir(parents=True,exist_ok=True)
    persist(root/"study.json",study)
    nets,prior = {},None
    for goal in GOALS:
        parent = w if goal=="boss" else variant(w,nets,KEYS[0])
        bank,pool = gather(out,root,study,parent,x,goal,deploy(parent),prior,until)
        if until==1:
            return
        folder = root/goal
        folder.mkdir(exist_ok=True)
        initial = parent["heads"][goal]
        entry = dict(study=study["identity"],rep=REP,goal=goal,init=initial["model"],size=len(pool),
                     starts=sum(map(len,pool.values())),pool=pool_digest(pool))
        learner = Credit(initial) if goal=="boss" else Learner(initial)
        curve,proof,seconds,totals = [],[],0.,Counter()
        for t in range(0,until or ROUNDS[goal],BLOCK):
            headroom(out)
            headroom(out/"adapt")
            before = learner.pack()
            tag = dict(**entry,first=t,before=digest(before))
            path = folder/f"done-{t//BLOCK:03}.json"
            fresh = not path.exists()
            if fresh:
                require(base is not None,"missing adaptation batch")
                # The frozen deck policy only runs before the boss. Those decisions are already
                # inside the forced, digest-verified prefix of both types of target encounter.
                mark = generate(folder,tag,learner,pool,base,route,parent)
            else:
                mark = load(path)
            state,rows,native = checked(folder,mark,tag,pool,before["net"]["model"])
            learner.restore(state)
            if fresh:
                atomic(path,mark)
            proof.append([digest([r["trace"] for r in rows]),native,mark["after"]])
            curve.extend(mark["curve"])
            seconds += mark["seconds"]
            for line in mark["curve"]:
                totals.update(line["games"])
            print(now()[11:19],"deck PPO",goal,t+BLOCK,"/",ROUNDS[goal],"wins",totals["wins"],"/",
                  totals["attempts"],"sps",round(totals["steps"]/seconds,1),flush=True)
        if until:
            return
        record = dict(**entry,actor=learner.ema.pack(),curve=curve,proof=proof,totals=dict(totals),seconds=seconds)
        groups = collect(folder,record)
        actor,summary = verify(study,w,x,nets,goal,record,bank,groups,prior)
        require(not torch.cuda.is_initialized(),"unexpected GPU use")
        persist(folder/"final.json",record)
        nets[goal],prior = actor,bank
        print("PASS adaptation",goal,summary,flush=True)
