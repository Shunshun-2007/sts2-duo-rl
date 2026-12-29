"""A matched, parameter-space intervention at the first boss, on training openings only."""
from collections import Counter
from time import perf_counter

from act_base import (require,load,digest,agreement,token,atomic,read_rows,write_rows,MODE,now,headroom)
from act_train import persist,block_at
from act_host import Arenas
from act_batch import in_queue_order
from act_roll import Sampler,source,inspect,keys,only
from act_model import CombatDelta,inputs,np,torch
from act_mirror_math import (EPOCHS,RNG,REP,SEEDS,initial_state,shuffled,group,perturbed,advance,summary,
                             verify,pack)
from act_rescue_train import verified
from act_continue import BUNDLE
from act_proof import signature
from tokens import FOE
from stock_cli import files
from venue import RunJob,reconcile


def schedule(starts,t):
    return [RunJob(token(s.split,s.index),s.index,s.split,"sample",RNG+t,REP,j,t)
            for s in starts.values() for j in (0,1)]


class Mirrored(Sampler):
    def __init__(self,base,w,state,jobs,sources):
        super().__init__(base,"boss",None,jobs,sources)
        self.fixed = {k:CombatDelta.unpack(h) for k,h in w["heads"].items() if k!="boss"}
        self.networks,self.readings = {},{}
        for t in jobs:
            net = perturbed(w["heads"]["boss"],state,t.index,t.lane)
            self.networks[keys(t)] = CombatDelta.unpack(net)
            self.readings[keys(t)] = {"seats":[0,0],"open":0,"head":net["model"]}

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"wrong request")
        q = self.pending
        if self.forced is not None:
            self.prefix += 1
            return [only(np.zeros(q.view.n,np.float32),self.forced)]
        z = self.base.one(q)
        target = self.stage==self.goal and self.start.step==self.clock.start
        head = self.networks[keys(self.job)] if target else self.fixed.get(self.stage)
        info = inputs(q) if head is not None else None
        if target:
            entry = self.readings[keys(self.job)]
            if not entry["open"]:
                h = q.view.nums[q.view.cats[:,0]==FOE,8]
                require(np.isfinite(h).all(),"invalid projection")
                value = int(round(float(h.sum())*60)) if len(h) and np.all(h>=0) else -1
                entry["open"] = value if value>0 else -1
            if info is not None:
                entry["seats"][q.seat] += 1
        if info is not None:
            z = head.scores(z,info)
        return [only(z,int(z.argmax()))]

    def audit(self,t,f,g,q,b,j,z,choices,h,voc):
        require(self.job is t and self.pending is q and g.step_id==f.step_id+1 and j==int(z.argmax()),
                "non-greedy rollout or wrong receipt")
        if self.forced is not None:
            require(j==self.forced and h.moves[-1]==self.start.moves[int(f.step_id)],"prefix changed")
        self.received += 1
        self.pending = None

    def finish(self,trials):
        require(self.pending is None and self.next==len(self.jobs)==len(trials),"missing trial")
        rows = []
        for trial,t in zip(in_queue_order(trials,self.jobs),self.jobs,strict=True):
            s = self.sources[t.index]
            r = trial.row
            # The job sampling mode draws from a one-hot distribution. There is no action noise.
            r.update(target="boss",randomized=[],source=s.source,prefix_actions=s.step,
                     paired=self.readings[keys(t)])
            rows.append(r)
        require(self.prefix==sum(r["prefix_actions"] for r in rows),"replay counter")
        return rows


def outcome(r,s):
    i = len(s.starts)-1
    f = r["fights"][i]
    require(f["act"]==1 and f["room"]=="Boss" and f["step"]==s.step and f["status"] in ("won","loss")
            and s.key==r["starts"][i]["prefix"] and r["randomized"]==[],"wrong target or noisy choice")
    won = f["status"]=="won"
    left = 0
    if not won:
        end = r["final_action"]
        require(end["combat"] and r["reason"]=="DEATH" and f["end"]==r["steps"],"nonterminal defeat")
        foes = [u["hp"] for u in end["enemies"] if u["alive"]]
        require(all(type(v) is int and v>=-1 for v in foes),"invalid final health")
        left = sum(foes) if foes and min(foes)>=0 else -1
    require(sum(r["paired"]["seats"])<=f["end"]-s.step,"off-phase decisions")
    return dict(**r["paired"],won=int(won),left=left,hp=sum(f["end_hp"]),hmax=sum(f["max_hp"]),
                steps=r["steps"],trace=r["trace"],prefix=s.step,start=digest(s.starts))


def generate(folder,tag,base,w,state,jobs,starts):
    start = perf_counter()
    block = block_at(folder,state["t"])
    before = base.calls
    policy = Mirrored(base,w,state,jobs,starts)
    with Arenas(block/"native",1,policy.perceive,MODE) as env:
        games,counts = env.collect(jobs,policy,keep=False,audit=policy.audit)
    rows = policy.finish(games)
    require(policy.received==base.calls-before+policy.prefix==counts["events"],"missing decisions")
    base.fixed()
    write_rows(block/"games.jsonl.gz",rows)
    return dict(**tag,seconds=perf_counter()-start,dir=block.name,files=files(block))


def checked(folder,tag,mark,w,state,jobs,starts):
    require(all(mark[k]==v for k,v in tag.items()) and mark["seconds"]>0,"wrong training record")
    block = agreement(folder,mark)
    rows = read_rows(block/"games.jsonl.gz")
    native = reconcile(block/"native/host-0.log",rows,MODE)
    require(load(block/"native/counters.json")==[native],"host counters")
    items = []
    for r,t in zip(rows,jobs,strict=True):
        src = starts[t.index]
        inspect(r,t,"boss",src)
        ans = outcome(r,src)
        require(ans["head"]==perturbed(w["heads"]["boss"],state,t.index,t.lane)["model"],"unbound weights")
        items.append(ans)
    pairs = [[i,items[2*j],items[2*j+1]] for j,i in enumerate(starts)]
    require(len(items)==2*len(pairs) and all(x["start"]==y["start"] for _,x,y in pairs),"unpaired run")
    counts = summary(pairs)
    after = advance(state,pairs)
    proof = [digest([r["trace"] for r in rows]),native,digest(after)]
    return after,dict(before=digest(state),pairs=pairs),counts,proof


def train(out,reg,w,base,until):
    require(0<=until<=EPOCHS,"training limit")
    folder = out/"mirror/learn"
    folder.mkdir(parents=True,exist_ok=True)
    persist(folder/"study.json",reg)
    pool = {}
    for r in verified(out/"continue/learn/climb",BUNDLE/"climb/final.json"):
        s = source(r,"boss")
        if s:
            require(s.index not in pool,"duplicate continuation seed")
            pool[s.index] = s
    ids = shuffled(pool)
    require(len(ids)==load(BUNDLE/"climb/final.json")["totals"]["boss"],"incomplete source list")
    entry = dict(study=reg["identity"],reference=signature(w),ids=ids,
                 pool=digest([[i,pool[i].key,pool[i].step,pool[i].source] for i in ids]))
    state = initial_state()
    curve,proof,total,seconds,active = [],[],Counter(),0.,0
    for t in range(until or EPOCHS):
        headroom(out)
        headroom(out/"mirror")
        starts = {i:pool[i] for i in group(ids,t)}
        jobs = schedule(starts,t)
        tag = dict(study=entry["study"],pool=entry["pool"],reference=entry["reference"],epoch=t,
                   before=digest(state),indices=list(starts))
        path = folder/f"done-{t:03}.json"
        fresh = not path.exists()
        if fresh:
            require(base is not None,"missing training trial")
            mark = generate(folder,tag,base,w,state,jobs,starts)
        else:
            mark = load(path)
        state,line,counts,p = checked(folder,tag,mark,w,state,jobs,starts)
        if fresh:
            atomic(path,mark)
        seconds += mark["seconds"]
        active += int(counts["unequal"]>0)
        curve.append(line)
        proof.append(p)
        total.update(counts)
        print(now()[11:19],"mirror",t+1,"/",EPOCHS,"wins",total["wins"],"/",total["teams"],
              "split pairs",total["discordant"],"nonzero",total["unequal"],"sps",
              round(total["steps"]/seconds,1),flush=True)
    if until:
        return
    data = dict(**entry,totals=dict(total),active=active,curve=curve,proof=proof,seconds=seconds,
                actor=pack(w["heads"]["boss"],state["ema"]))
    verify(data,reg,w)
    require(not torch.cuda.is_initialized(),"unexpected GPU")
    persist(folder/"final.json",data)
    print("PASS paired greedy training",total,flush=True)
