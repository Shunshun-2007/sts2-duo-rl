"""Train standard A10 general, Act 1 boss and early Act 2 residuals on one CPU host."""
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import argparse
import uuid
from act_base import (require, sha, digest, load, atomic, now, headroom, bind, MODE, token, BATCH,
                      batch, agreement, read_rows, write_rows, run_block, read_block)
from act_plan import (BANK, BLOCK, EPOCHS, GROUPS, LANES, ROOT_RNG, SCOUT, MAX_SCOUT, STREAMS,
                      climb_ids, scout_ids, training)
from act_merged import Fused
from act_model import CombatDelta, fingerprint, np, torch
from act_controller import CombatPolicy, mapping
from act_roll import source, play, battles, inspect, keys
from act_ppo import Learner
from venue import RunJob, reconcile
from act_host import Arenas
from stock_cli import files
from checks import checksum


def folder_at(out,rep,goal):
    return out/"learn"/str(rep)/goal


def block_at(folder,j):
    path = folder/f"batch-{j:03}-{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True)
    return path


def schedule(goal,rep,epoch,pool):
    require(0<=epoch<EPOCHS[goal] and rep in STREAMS,"invalid update")
    task = list(EPOCHS).index(goal)
    root = ROOT_RNG+1000*task+epoch
    sources = {}
    if goal=="climb":
        indices = climb_ids(rep,epoch)
    else:
        require(pool,"no training encounter, cannot substitute dev or QA")
        gen = np.random.default_rng([ROOT_RNG,rep,epoch,task,91])
        indices = sorted(map(int,gen.choice(sorted(pool),size=min(GROUPS[goal],len(pool)),replace=False)))
        for i in indices:
            choices = pool[i]
            sources[i] = choices[int(gen.integers(len(choices)))]
    jobs = [RunJob(token("train",i),i,"train","sample",root,rep,lane,epoch)
            for i in indices for lane in range(LANES[goal])]
    return jobs,sources


def counters(rows,events):
    result = Counter(teams=len(rows),steps=sum(r["steps"] for r in rows),prefix=sum(r["prefix_actions"] for r in rows))
    for r in rows:
        for name,f in battles(r):
            if name==r["target"]:
                result["attempts"] += 1
                result["wins"] += int(f["status"]=="won")
                result["target_steps"] += f["end"]-f["step"]
            if name in ("boss","early"):
                result[name] += 1
                result[name+"_wins"] += int(f["status"]=="won")
        result["eligible"] += len(r["randomized"])
        result["enter"] += int(r["highest_act"]>=2)
        result["four"] += int(r["fights_won"]>=4)
        result["floor"] += r["highest_floor"]
        for j in r["randomized"]:
            result["seat"+str(r["moves"][j][1])] += 1
    for k in ("eligible","target_steps","prefix","seat0","seat1"):
        require(result[k]==events.get(k,0),"training event totals")
    require(result["steps"]==events["received"],"training team totals")
    return dict(result)


def verify_block(folder,mark,tag,pool):
    require(all(mark[k]==v for k,v in tag.items()) and len(mark["curve"])==BLOCK,"wrong optimization block")
    block = agreement(folder,mark)
    resume = load(block/"state.json")
    require(mark["after"]==digest(resume) and resume["epoch"]==tag["first"]+BLOCK,"bad restart")
    rows = read_rows(block/"games.jsonl.gz")
    native = reconcile(block/"native/host-0.log",rows,MODE)
    require(load(block/"native/counters.json")==[native],"bad service record")
    pos = 0
    for seq,item in enumerate(mark["curve"]):
        t = tag["first"]+seq
        jobs,src = schedule(tag["goal"],tag["rep"],t,pool)
        part = rows[pos:pos+len(jobs)]
        pos += len(jobs)
        for r,j in zip(part,jobs,strict=True):
            inspect(r,j,tag["goal"],src.get(j.index))
        line = item["ppo"]
        require(counters(part,item["events"])==item["games"] and line["actions"]==item["games"]["eligible"]
                and line["epoch"]==t+1 and line["grad"]>0 and line["updates"]>=1 and line["max_error"]<5.e-5
                and (seq==0 or line["first"]==mark["curve"][seq-1]["ppo"]["last"]),"bad curve")
    require(pos==len(rows) and mark["seconds"]>0 and resume["ema"]["model"]==line["ema"]
            and resume["net"]["model"]==line["last"],"incomplete optimization")
    return resume,rows,native


def generate(folder,tag,learner,pool,pi):
    start = perf_counter()
    j = tag["first"]//BLOCK
    block = block_at(folder,j)
    rows,curve = [],[]
    with Arenas(block/"native",1,None,MODE) as env:
        for epoch in range(tag["first"],tag["first"]+BLOCK):
            jobs,sources = schedule(tag["goal"],tag["rep"],epoch,pool)
            group,events = play(env,pi,tag["goal"],learner.net,jobs,sources)
            ppo = learner.update(group)
            raw = [g.row for g in group]
            stats = counters(raw,events)
            rows.extend(raw)
            curve.append(dict(events=events,ppo=ppo,games=stats))
            print(now()[11:19],tag["rep"],tag["goal"],epoch+1,
                  "target",stats["wins"],"/",stats["attempts"],"Act2",stats["enter"],
                  "n",stats["eligible"],"greedy",round(events["greedy_changed"]/stats["eligible"],3),
                  "kl",round(ppo["kl"],5),flush=True)
            del group
    pi.fixed()
    write_rows(block/"games.jsonl.gz",rows)
    state = learner.pack()
    atomic(block/"state.json",state)
    return dict(**tag,seconds=perf_counter()-start,curve=curve,after=digest(state),
                dir=block.name,files=files(block))


def collect_starts(rows,goal,pool):
    for r in rows:
        if not any(name==goal for name,f in battles(r)):
            continue
        s = source(r,goal)
        require(s,"missing target battle")
        lane = pool[s.index]
        if all(a.key!=s.key for a in lane):
            lane.append(s)


def overview(rows):
    return dict(teams=len(rows),steps=sum(r["steps"] for r in rows),
                four=sum(r["fights_won"]>=4 for r in rows),elite=sum(r["elites_won"]>0 for r in rows),
                boss=sum(any(t=="boss" for t,f in battles(r)) for r in rows),
                enter=sum(r["highest_act"]>=2 for r in rows),
                early=sum(any(t=="early" for t,f in battles(r)) for r in rows),
                clears=sum(r["result"]=="win" for r in rows),
                floor=sum(r["highest_floor"] for r in rows),best=max(r["highest_floor"] for r in rows))


def pool_digest(pool):
    return digest([[i,[[s.key,s.source,s.step] for s in pool[i]]] for i in sorted(pool)])


def reserve_bank(out,bank):
    pools = {"boss":defaultdict(list),"early":defaultdict(list)}
    total,proof = Counter(),[]
    for j in range(BANK//BATCH):
        rows,native,mark = batch(out/"bank",j,bank)
        for goal,pool in pools.items():
            collect_starts(rows,goal,pool)
        info = overview(rows)
        best = max(total["best"],info.pop("best"))
        total.update(info)
        total["best"] = best
        proof.append([digest([r["trace"] for r in rows]),native,mark["seconds"]])
    summary = dict(identity=bank["identity"],games=dict(total),batches=proof,
                   sources={k:pool_digest(v) for k,v in pools.items()})
    persist(out/"bank"/"summary.json",summary)
    print(now()[11:19],"verified bank",dict(total),flush=True)
    return pools,summary


def persist(path,data):
    if not path.exists():
        atomic(path,data)
    require(load(path)==data,"different evidence "+str(path.name))


def train(out,lock,rep,goal,initial,pools,pi,limit=0):
    folder = folder_at(out,rep,goal)
    pool = pools.get(goal,{})
    identity = dict(study=lock["identity"],rep=rep,goal=goal,pool=pool_digest(pool),
                    size=len(pool),starts=sum(map(len,pool.values())),
                    init=initial["model"] if initial else fingerprint(CombatDelta()))
    learner = Learner(initial)
    n = limit or EPOCHS[goal]
    require(n%BLOCK==0 and 0<n<=EPOCHS[goal],"invalid stopping point")
    print(now()[11:19],"source counts",rep,goal,identity["size"],identity["starts"],flush=True)
    curve,proof = [],[]
    total = Counter()
    elapsed = 0.
    for first in range(0,n,BLOCK):
        headroom(out)
        tag = dict(**identity,first=first,before=digest(learner.pack()))
        m = folder/f"done-{first//BLOCK:03}.json"
        fresh = not m.exists()
        if fresh:
            require(pi is not None,"required optimization block is missing")
            mark = generate(folder,tag,learner,pool,pi)
        else:
            mark = load(m)
        state,rows,native = verify_block(folder,mark,tag,pool)
        learner.restore(state)
        if fresh:
            atomic(m,mark)
        elapsed += mark["seconds"]
        curve.extend(mark["curve"])
        for line in mark["curve"]:
            total.update(line["games"])
        proof.append([digest([r["trace"] for r in rows]),native,mark["after"]])
        if goal=="climb":
            collect_starts(rows,"boss",pools["boss"])
        if goal!="early":
            collect_starts(rows,"early",pools["early"])
        print(now()[11:19],"checked",rep,goal,learner.epoch,"steps",total["steps"],
              "target wins",total["wins"],"of",total["attempts"],"sps",round(total["steps"]/elapsed,1),
              "next",len(pools["early"]),flush=True)
    require(total["seat0"]>0 and total["seat1"]>0 and not torch.cuda.is_initialized(),"both seats on CPU")
    actor = learner.ema.pack()
    evidence = dict(**identity,actor=actor,curve=curve,totals=dict(total),proof=proof,seconds=elapsed)
    if n==EPOCHS[goal]:
        persist(folder/"final.json",evidence)
    return actor


def scout(out,lock,rep,g,b,pool,pi):
    folder = folder_at(out,rep,"scout")
    tag = dict(study=lock["identity"],rep=rep,g=g["model"],b=b["model"])
    if pi is not None:
        controller = CombatPolicy(pi,mapping(CombatDelta.unpack(g),CombatDelta.unpack(b)))
    proof,elapsed = [],0.
    total = Counter()
    for j in range(MAX_SCOUT//BATCH):
        headroom(out)
        m = folder/f"done-{j:03}.json"
        idx = scout_ids(rep,j)
        info = dict(**tag,first=idx[0])
        fresh = not m.exists()
        if fresh:
            require(pi is not None,"scout block missing")
            mark = dict(**info,**run_block(block_at(folder,j),controller,idx,"train"))
            controller.fixed()
        else:
            mark = load(m)
        require(all(mark[k]==v for k,v in info.items()),"scout model or seeds changed")
        rows,native = read_block(folder,mark,idx,"train")
        if fresh:
            atomic(m,mark)
        elapsed += mark["seconds"]
        proof.append([digest([r["trace"] for r in rows]),native])
        collect_starts(rows,"early",pool)
        stats = overview(rows)
        best = max(total["best"],stats.pop("best"))
        total.update(stats)
        total["best"] = best
        print(now()[11:19],"scout",rep,dict(total),"unique starts",len(pool),flush=True)
        if pool and total["teams"]%SCOUT==0:
            break
    persist(folder/"summary.json",dict(**tag,games=dict(total),proof=proof,seconds=elapsed,pool=pool_digest(pool)))
    require(pool,"no natural Act 2 encounter in the registered source pool")


def qa(out,bank,pi):
    # Never used for optimization outside this isolated scratch check.
    rows,_,_ = batch(out/"smoke",0,bank,pi,"qa",2)
    ref = [r["trace"] for r in rows]
    home = out/"qa"
    zero = CombatDelta.unpack(CombatDelta().pack())
    test = CombatPolicy(pi,mapping(zero))
    m = run_block(block_at(home,0),test,[0,1],"qa")
    calc,_ = read_block(home,m,[0,1],"qa")
    require(ref==[r["trace"] for r in calc],"nonzero initial change")
    sample = next((s for r in rows if (s:=source(r,"boss","qa"))),None)
    require(sample,"QA boss fixture no longer reached")
    report = {"zero":ref}
    for j,goal in enumerate(("climb","boss"),1):
        trial = Learner()
        src = {sample.index:sample} if goal=="boss" else {}
        jobs = [RunJob(token("qa",sample.index),sample.index,"qa","sample",ROOT_RNG+50000,9991,i,0)
                for i in range(3)]
        folder = block_at(home,j)
        with Arenas(folder/"native",1,None,MODE) as env:
            data,stats = play(env,pi,goal,trial.net,jobs,src)
        ppo = trial.update(data)
        sums = counters([g.row for g in data],stats)
        trial.restore(trial.pack())
        require(ppo["first"]!=ppo["last"] and stats["seat0"] and stats["seat1"],"QA gradient")
        report[goal] = dict(ppo=ppo,stats=stats,games=sums)
        print("QA",goal,sums,"gradient",ppo["grad"],"KL",ppo["kl"],flush=True)
    pi.fixed()
    persist(home/"check.json",report)
    print("PASS zero logits trace, native prefix, PPO, both seats, checkpoint",flush=True)


def run(args):
    lock,bank = training()
    out = args.out
    bind(out,bank)
    headroom(out)
    persist(out/"learning.json",lock)
    pi = Fused(args.parent,bank) if args.phase!="audit" else None
    with checksum(args.native):
        if args.phase=="qa":
            return qa(out,bank,pi)
        saved,summary = reserve_bank(out,bank)
        require(len(set(args.reps))==len(args.reps)>0,"duplicate stream")
        for rep in args.reps:
            pools = {k:defaultdict(list,{i:list(v) for i,v in pool.items()}) for k,pool in saved.items()}
            def fit(goal,initial):
                return train(out,lock,rep,goal,initial,pools,pi,args.until if args.phase==goal else 0)
            g = fit("climb",None)
            if args.phase=="climb":
                continue
            b = fit("boss",g)
            if args.phase=="boss":
                continue
            scout(out,lock,rep,g,b,pools["early"],pi)
            if args.phase=="scout":
                continue
            fit("early",g)
        if pi:
            pi.fixed()
        print("PASS",args.phase,args.reps,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("phase",choices=("qa","climb","boss","scout","early","train","audit"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--parent",required=True,type=Path)
    p.add_argument("--native",type=Path)
    p.add_argument("--reps",nargs="+",type=int,choices=STREAMS,default=[STREAMS[0]])
    p.add_argument("--until",type=int,default=0)
    args = p.parse_args()
    require(not args.until or args.phase in EPOCHS,"specify a single stage to stop early")
    run(args)
