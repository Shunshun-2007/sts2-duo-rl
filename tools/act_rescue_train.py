"""Re-enact verified training deaths and teach from the recovered battle only."""
from collections import Counter
from time import perf_counter
from act_base import (require,digest,load,read_rows,write_rows,agreement,atomic,token,
                      headroom,now,MODE,check)
from act_plan import STREAMS
from act_batch import in_queue_order
from act_proof import RELEASE
from act_train import block_at,persist
from act_host import Arenas
from act_model import CombatDelta,inputs,np
from act_roll import Start,keys,Sampler,Action,only,battles,inspect
from act_prep_spec import DEST as PREP,parent_id
from act_rescue import GOALS,LIMIT,TEMPS,WIDTH,REP,ROOT_RNG,verify
from act_rescue_fit import save,read,chosen,fit
from stock_cli import files
from venue import RunJob,reconcile


def verified(folder,public):
    data = load(public)
    require(load(folder/"final.json")==data,"different source run")
    for j,proof in enumerate(data["proof"]):
        mark = load(folder/f"done-{j:03}.json")
        block = agreement(folder,mark)
        rows = read_rows(block/"games.jsonl.gz")
        require(proof[0]==digest([r["trace"] for r in rows]) and proof[2]==mark["after"] and
                proof[1]==reconcile(block/"native/host-0.log",rows,MODE) and
                load(block/"native/counters.json")==[proof[1]],"bad failure sources")
        yield from rows


def death(r,split="train"):
    if not r["fights"] or r["result"]!="loss" or r["reason"]!="DEATH":
        return None
    label,f = list(battles(r))[-1]
    if label not in GOALS or not r["final_action"]["combat"] or f["status"]!="loss" or f["end"]!=r["steps"]:
        return None
    check(r)
    step = f["step"]
    require(r["split"]==split and split in ("train","qa") and token(split,r["index"])==r["seed"]
            and r["characters"]==["SILENT","SILENT"] and r["mode"]==MODE and r["ascension"]==10 and
            r["accepted"]==r["steps"]==len(r["moves"]) and
            len(r["starts"])==len(r["fights"]) and r["starts"][-1]["step"]==step>0,
            "not a verified fatal encounter")
    living = [x["hp"] for x in r["final_action"]["enemies"] if x["alive"]]
    left = sum(living) if living and min(living)>=0 else 10**9
    return left,Start(r["index"],split,r["moves"][:step],r["starts"],label,r["trace"])


def select(pool,goal):
    def order(i):
        return digest([ROOT_RNG,goal,i])
    ids = sorted(pool,key=order)
    priority = []
    if goal=="boss":
        priority = sorted(ids,key=lambda i:pool[i][0])[:LIMIT[goal]//2]
    first = set(priority)
    queue = (priority+[i for i in ids if i not in first])[:LIMIT[goal]]
    return [pool[i][1] for i in queue]


def pools(out):
    groups = {k:{} for k in GOALS}
    tasks = [(out/"ready/learn",PREP),(out/"continue/learn/early",RELEASE/"continue/early/final.json")]
    tasks += [(out/f"learn/{rep}/early",RELEASE/f"{rep}/early/final.json") for rep in STREAMS]
    for folder,published in tasks:
        for r in verified(folder,published):
            info = death(r)
            if info is None:
                continue
            left,src = info
            require(published==PREP or src.phase=="early","wrong source stage")
            group = groups[src.phase]
            def rank(s):
                return digest([ROOT_RNG,s.phase,s.index,s.source])
            if src.index not in group or rank(src)<rank(group[src.index][1]):
                group[src.index] = (left,src)
        print(now()[11:19],"fatal sources",*[len(groups[k]) for k in GOALS],flush=True)
    return groups


def queue(sources,j,goal):
    return [RunJob(token(s.split,s.index),s.index,s.split,"sample",ROOT_RNG+GOALS.index(goal),REP,k,j)
            for s in sources for k in range(len(TEMPS))]


def recovered(r,src):
    i = len(src.starts)-1
    goal,f = list(battles(r))[i]
    require(goal==src.phase and f["step"]==src.step and src.starts[-1]["prefix"]==r["starts"][i]["prefix"]
            and all(f["step"]<=step<f["end"] for step in r["randomized"]),"not the same target battle")
    return f["status"]=="won"


class Rescue(Sampler):
    """In the early stage the first encounter is forced too if the failure was in encounter two."""
    def __init__(self,base,w,goal,jobs,sources):
        super().__init__(base,goal,None,jobs,sources)
        self.heads = {k:CombatDelta.unpack(h) for k,h in w["heads"].items()}
        self.raw = {keys(t):{} for t in jobs}

    def __call__(self,qs):
        require(len(qs)==1 and self.pending is qs[0],"unexpected branch request")
        q = qs[0]
        if self.forced is not None:
            self.prefix += 1
            return [only(np.zeros(q.view.n,np.float32),self.forced)]
        base = self.base.one(q)
        head = self.heads.get(self.stage)
        part = inputs(q) if head is not None else None
        z = head.scores(base,part) if part is not None else base
        if self.stage==self.goal and self.clock.start==self.start.step and part is not None:
            self.data = (*part,base,z)
            return [z/TEMPS[self.job.lane]]
        return [only(z,int(z.argmax()))]

    def audit(self,t,f,g,q,b,j,z,choices,h,voc):
        require(t is self.job and self.pending is q and g.step_id==f.step_id+1,"wrong action receipt")
        self.pending = None
        self.received += 1
        if self.data is None:
            require(j==int(z.argmax()),"stochastic move outside the targeted battle")
        else:
            ids,x,parent,original = self.data
            self.raw[keys(t)][int(f.step_id)] = (int(b[j]),Action(ids,x,parent,original,int(j)))
        if self.forced is not None:
            require(self.forced==j and h.moves[-1]==self.start.moves[int(f.step_id)],"replay mismatch")

    def attach(self,trials):
        rows = []
        require(len(self.jobs)==self.next==len(trials) and self.pending is None,"incomplete rescue")
        for trial,t in zip(in_queue_order(trials,self.jobs),self.jobs,strict=True):
            r = trial.row
            src = self.sources[t.index]
            r.update(target=self.goal,source=src.source,prefix_actions=src.step,randomized=list(self.raw[keys(t)]))
            inspect(r,t,self.goal,src)
            r["recovered"] = recovered(r,src)
            rows.append(r)
        require(sum(r["prefix_actions"] for r in rows)==self.prefix,"wrong prefix length")
        return rows


def generate(folder,tag,base,w,jobs,starts):
    start = perf_counter()
    block = block_at(folder,tag["batch"])
    before = base.calls
    policy = Rescue(base,w,tag["goal"],jobs,starts)
    with Arenas(block/"native",1,policy.perceive,MODE) as env:
        games,counts = env.collect(jobs,policy,keep=False,audit=policy.audit)
    rows = policy.attach(games)
    require(policy.received==base.calls-before+policy.prefix==counts["events"],"wrong step count")
    base.fixed()
    write_rows(block/"games.jsonl.gz",rows)
    save(block/"wins.npz",rows,policy.raw)
    return dict(**tag,dir=block.name,files=files(block),seconds=perf_counter()-start)


def verify_block(folder,mark,tag,jobs,starts):
    require(all(mark[k]==v for k,v in tag.items()) and mark["seconds"]>0,"changed rescue block")
    block = agreement(folder,mark)
    rows = read_rows(block/"games.jsonl.gz")
    native = reconcile(block/"native/host-0.log",rows,MODE)
    require(load(block/"native/counters.json")==[native],"rescue counters")
    wins = set()
    for r,t in zip(rows,jobs,strict=True):
        src = starts[t.index]
        inspect(r,t,tag["goal"],src)
        require(r["recovered"]==recovered(r,src),"wrong win label")
        if r["recovered"]:
            wins.add(t.index)
    kept = chosen(rows)
    samples = read(block/"wins.npz",rows)
    seats = Counter(r["moves"][j][1] for r in kept for j in r["randomized"])
    g = dict(teams=len(rows),prefix=sum(r["prefix_actions"] for r in rows),steps=native["decisions"],
             eligible=sum(len(r["randomized"]) for r in rows),wins=sum(r["recovered"] for r in rows),
             recovered=len(wins),kept=len(samples),groups=len(set(i for i,a in samples)),
             taught=sum(len(a) for i,a in samples),seat0=seats[0],seat1=seats[1])
    proof = [digest([r["trace"] for r in rows]),native,digest([tag,g,mark["files"]])]
    return samples,g,proof


def train(out,reg,w,base,until=0):
    folder = out/"rescue/learn"
    folder.mkdir(parents=True,exist_ok=True)
    persist(folder/"study.json",reg)
    require(until>=0,"negative rescue budget")
    pool = pools(out)
    for goal in GOALS:
        target = folder/goal
        target.mkdir(exist_ok=True)
        picked = select(pool[goal],goal)
        m = len(pool.pop(goal))
        initial = w["heads"][goal]
        entry = dict(study=reg["identity"],parent=parent_id(w),goal=goal,initial=initial["model"],
                     available=m,sources=len(picked),
                     pool=digest([[s.index,s.key,s.step,s.source] for s in picked]))
        totals = Counter(dict.fromkeys("teams prefix steps eligible wins recovered kept groups taught seat0 seat1".split(),0))
        samples,proof,seconds = [],[],0.
        for j,pos in enumerate(range(0,len(picked),WIDTH)):
            if until and j>=until:
                return
            headroom(out)
            headroom(out/"rescue")
            src = picked[pos:pos+WIDTH]
            starts = {s.index:s for s in src}
            jobs = queue(src,j,goal)
            dest = target/f"done-{j:03}.json"
            tag = dict(**entry,batch=j)
            fresh = not dest.exists()
            if fresh:
                require(base is not None,"missing rescue block")
                mark = generate(target,tag,base,w,jobs,starts)
            else:
                mark = load(dest)
            events,counts,p = verify_block(target,mark,tag,jobs,starts)
            if fresh:
                atomic(dest,mark)
            proof.append(p)
            totals.update(counts)
            seconds += mark["seconds"]
            samples.extend(events)
            print(now()[11:19],"rescue",goal,"sources",pos+len(src),"/",len(picked),
                  "won once",totals["recovered"],"wins",totals["wins"],"/",totals["teams"],
                  "kept",totals["kept"],"sps",round(totals["steps"]/seconds,1),flush=True)
        if until:
            return
        headroom(out)
        before = perf_counter()
        final,curve = fit(initial,samples)
        obj = dict(**entry,actor=final,curve=curve,seconds=seconds,totals=dict(totals),proof=proof,
                   fit_seconds=perf_counter()-before)
        saved = target/"final.json"
        if saved.exists():
            obj["fit_seconds"] = load(saved)["fit_seconds"]
        verify(obj,reg,w,goal)
        persist(saved,obj)
        print("PASS rescue",goal,len(curve),"updates",totals["groups"],"teaching seeds",flush=True)
