"""Continue preassigned heads under the new routing distribution at single-host load."""
from collections import Counter,defaultdict
from time import perf_counter
from act_base import (load,atomic,digest,require,token,now,headroom,agreement,read_rows,write_rows,MODE)
from act_plan import LANES,GROUPS,BLOCK
from act_continue import REP,RANDOM,ROUNDS,PHASES,assignment
from act_proof import check_curve
from act_path import rerank
from act_train import counters,collect_starts,pool_digest,block_at,persist
from act_roll import Sampler,inspect
from act_ppo import Learner
from act_model import CombatDelta,inputs,np,torch
from act_host import Arenas
from shared_duo import G
from venue import RunJob,reconcile
from stock_cli import files


def schedule(goal,epoch,pool):
    require(goal in ROUNDS and 0<=epoch<ROUNDS[goal],"wrong continued target")
    order = PHASES.index(goal)
    root = RANDOM+order*1000+epoch
    source = {}
    if goal=="climb":
        ids = assignment(epoch)
    else:
        require(pool,"no natural source, cannot substitute another split")
        rng = np.random.default_rng([RANDOM,REP,order,epoch])
        ids = sorted(map(int,rng.choice(sorted(pool),size=min(GROUPS[goal],len(pool)),replace=False)))
        for i in ids:
            source[i] = pool[i][int(rng.integers(len(pool[i])))]
    jobs = [RunJob(token("train",i),i,"train","sample",root,REP,k,epoch) for i in ids for k in range(LANES[goal])]
    return jobs,source


class OffTarget:
    """Retain every frozen head except the one about to be trained."""
    def __init__(self,base,route,parent,goal):
        self.base,self.route,self.arm = base,route,base.arm
        self.heads = {k:CombatDelta.unpack(h) for k,h in parent["heads"].items() if k!=goal}
        self.slot,self.first = None,False

    def perceive(self,f,*args):
        self.first = int(f.gvals[G.ACT_INDEX])==0
        return self.base.perceive(f,*args)

    def one(self,q):
        z = self.base.one(q)
        if self.first and q.stage:
            return rerank(q,z,self.route,3)
        net = self.heads.get(self.slot)
        part = inputs(q) if net is not None else None
        return net.scores(z,part) if part is not None else z


class ContinueSampler(Sampler):
    def __call__(self,qs):
        # The parent receives a phase derived by the original public encounter counter.
        # Forced actions in the prefix never invoke the policy.
        self.base.slot = self.stage
        return super().__call__(qs)


def generate(folder,tag,learner,pool,base,route,parent):
    start = perf_counter()
    block = block_at(folder,tag["first"]//BLOCK)
    goal = tag["goal"]
    frozen = OffTarget(base,route,parent,goal)
    rows,curve = [],[]
    with Arenas(block/"native",1,None,MODE) as env:
        for t in range(tag["first"],tag["first"]+BLOCK):
            jobs,source = schedule(goal,t,pool)
            before = base.calls
            rollout = ContinueSampler(frozen,goal,learner.net,jobs,source)
            env.hosts[0].features = rollout.perceive
            episodes,stats = env.collect(jobs,rollout,keep=False,audit=rollout.audit)
            env.hosts[0].features = None
            batch = rollout.finish(episodes)
            require(rollout.received==stats["events"]==base.calls-before+rollout.prefix,
                    "unexpected policy call count")
            events = dict(rollout.stats)
            ppo = learner.update(batch)
            records = [g.row for g in batch]
            games = counters(records,events)
            rows.extend(records)
            curve.append(dict(events=events,games=games,ppo=ppo))
            print(now()[11:19],"continuation",goal,t+1,"target",games["wins"],"/",games["attempts"],
                  "boss",games.get("boss",0),"A2",games["enter"],"eligible",games["eligible"],flush=True)
            del batch,episodes,rollout
    base.fixed()
    write_rows(block/"games.jsonl.gz",rows)
    state = learner.pack()
    atomic(block/"state.json",state)
    return dict(**tag,seconds=perf_counter()-start,dir=block.name,curve=curve,
                after=digest(state),files=files(block))


def checked(folder,mark,tag,pool,first):
    require(all(mark[k]==v for k,v in tag.items()) and len(mark["curve"])==BLOCK and
            mark["seconds"]>0,"different checkpoint")
    block = agreement(folder,mark)
    state = load(block/"state.json")
    require(digest(state)==mark["after"] and state["epoch"]==tag["first"]+BLOCK,"interrupted checkpoint")
    rows = read_rows(block/"games.jsonl.gz")
    native = reconcile(block/"native/host-0.log",rows,MODE)
    require(load(block/"native/counters.json")==[native],"counter mismatch")
    n = 0
    for j,entry in enumerate(mark["curve"],tag["first"]):
        jobs,sources = schedule(tag["goal"],j,pool)
        section = rows[n:n+len(jobs)]
        for r,job in zip(section,jobs,strict=True):
            inspect(r,job,tag["goal"],sources.get(job.index))
        n += len(jobs)
        p = entry["ppo"]
        require(entry["games"]==counters(section,entry["events"]) and p["epoch"]==j+1 and
                p["actions"]==entry["games"]["eligible"] and p["first"]==first and
                p["grad"]>0 and p["updates"]>0 and p["max_error"]<5.e-5,"continuation receipt")
        first = p["last"]
    require(n==len(rows) and state["net"]["model"]==p["last"] and state["ema"]["model"]==p["ema"],
            "incomplete continuation block")
    return state,rows,native


def train(out,reg,base,route,parent,until=0):
    require(not until or (0<until<=ROUNDS["climb"] and until%BLOCK==0),"use full four-update blocks")
    root = out/"continue/learn"
    root.mkdir(parents=True,exist_ok=True)
    persist(root/"study.json",reg)
    pools = {g:defaultdict(list) for g in PHASES}
    for goal in PHASES:
        if goal=="early":
            pools["boss"].clear()
        folder = root/goal
        initial = parent["heads"][goal]
        pool = pools[goal]
        require(goal=="climb" or pool,"no verified opening")
        record = dict(study=reg["identity"],rep=REP,goal=goal,init=initial["model"],
                      size=len(pool),starts=sum(map(len,pool.values())),pool=pool_digest(pool))
        learner = Learner(initial)
        curve,proof,seconds,totals = [],[],0.,Counter()
        for t in range(0,until or ROUNDS[goal],BLOCK):
            headroom(out)
            before = learner.pack()
            tag = dict(**record,first=t,before=digest(before))
            path = folder/f"done-{t//BLOCK:03}.json"
            fresh = not path.exists()
            if fresh:
                require(base is not None,"missing complete optimization block")
                mark = generate(folder,tag,learner,pool,base,route,parent)
            else:
                mark = load(path)
            resume,rows,native = checked(folder,mark,tag,pool,before["net"]["model"])
            learner.restore(resume)
            if fresh:
                atomic(path,mark)
            proof.append([digest([r["trace"] for r in rows]),native,mark["after"]])
            seconds += mark["seconds"]
            curve.extend(mark["curve"])
            for line in mark["curve"]:
                totals.update(line["games"])
            if goal=="climb":
                collect_starts(rows,"boss",pools["boss"])
            if goal!="early":
                collect_starts(rows,"early",pools["early"])
            print(now()[11:19],"checked continuation",goal,t+BLOCK,"wins",totals["wins"],"/",totals["attempts"],
                  "teams",totals["teams"],"unique starters",*[len(pools[k]) for k in ("boss","early")],
                  "sps",round(totals["steps"]/seconds,1),flush=True)
        if until:
            return
        result = dict(**record,actor=learner.ema.pack(),curve=curve,proof=proof,seconds=seconds,totals=dict(totals))
        check_curve(result,goal,REP,reg,initial["model"],rounds=ROUNDS[goal])
        require(not torch.cuda.is_initialized(),"unexpected GPU use")
        persist(folder/"final.json",result)
    print("PASS complete continuation",flush=True)
