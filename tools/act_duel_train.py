"""Single-host team PPO. No snapshot injection. Only the training sampler can see replay bindings."""
import json
import uuid
import zlib
from collections import Counter
from functools import lru_cache
from time import perf_counter

import act_base as b
import act_duel_bank as d
from act_base import MODE,BATCH,require,now,atomic,load,digest,agreement,write_rows,read_rows,headroom
from act_duel import (EPOCHS,MID,BLOCK,GROUP,LANES,REP,SALT,PPO,KEYS,
                      schedule,metric,validate,model_path,same_run)
from act_duel_model import torch,np,features,visible_hp,scope,Agent
from act_duel_opt import Learner,Sample
from act_roll import Start,Game,Event,only,keys
from act_train import block_at
from act_host import Arenas
from act_merged import Fused
from shared_duo import G,LocalState
from stock_cli import files
from checks import checksum
from venue import RunJob,reconcile


def extract(root,reg,bank):
    # Keep only compact training prefixes, not thousands of entire game objects.
    pools = {k:{} for k in d.ROOMS}
    def take(r):
        for room in d.ROOMS:
            j = d.position(r,room)
            if j is None:
                continue
            step = r["starts"][j]["step"]
            require(step>0,"missing train prefix")
            values = [r["index"],"train",r["moves"][:step],r["starts"][:j+1],room,r["trace"]]
            pools[room][r["index"]] = zlib.compress(json.dumps(values,separators=(",",":")).encode(),1)
    n = BATCH if bank is None else d.SIZES["train"]
    actual = d.work(root,reg["design"]["parent"],n,None,take)
    if bank is not None:
        d.m.written(root/"bank.json",actual,False)
        same_run(actual,bank)
    for room,pool in pools.items():
        require(len(pool)>=GROUP and set(pool)=={r["index"] for r in actual["entries"] if room in r["openings"]},
                "no eligible openings or incomplete extraction")
    return pools,actual["entries"]


@lru_cache(24)
def unpack(raw):
    return Start(*json.loads(zlib.decompress(raw)))


def jobs(room,pool,t):
    salt = SALT+1000*d.ROOMS.index(room)+t
    return [RunJob(d.tokens("train")[i],i,"train","sample",salt,REP,l,t) for i,l in schedule(room,pool,t)]


def inspect(r,t,s):
    b.check(r)
    require(r["seed"]==t.seed==d.tokens("train")[s.index] and r["index"]==s.index==t.index and
            r["priority"]==s.index%2 and r["split"]==s.split==t.split=="train" and
            r["method"]==t.method=="sample" and r["mode"]==MODE and r["ascension"]==10 and
            r["characters"]==b.PLAN["seats"] and r["result"] in ("win","loss") and not r["worker"] and
            all(r[k]==getattr(t,k) for k in ("replica","version","lane","age")) and not r["retry"] and
            r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]),"unmatched training job")
    require(r["source"]==s.source and r["prefix_actions"]==s.step and r["moves"][:s.step]==s.moves and
            r["starts"][:len(s.starts)]==s.starts and r["target"]==s.phase in d.ROOMS and
            d.position(r,s.phase)==len(s.starts)-1,"different accepted prefix or opening observation")
    f = r["fights"][len(s.starts)-1]
    require(f["step"]==s.step and s.step<f["end"]<=r["steps"] and
            f["status"] in ("loss","won","departed") and
            all(r[k]==sorted(set(r[k])) and all(s.step<=i<f["end"] for i in r[k])
                for k in ("randomized","missing")) and
            all(r["moves"][i][-1]>1 for i in r["randomized"]),"off-scope sampling")
    return f


class Driver:
    def __init__(self,pi,learner,queue,pool):
        self.pi,self.net = pi,learner.net
        self.phase = pi.core.core.core.phase
        self.queue,self.pool = queue,pool
        self.next = self.prefix = self.received = 0
        self.events = {keys(t):{} for t in queue}
        self.pending = None

    def perceive(self,f,q,binding,choices,vocab):
        require(self.pending is None,"stale request")
        step = int(f.step_id)
        if not step:
            self.job = self.queue[self.next]
            self.next += 1
            self.start = unpack(self.pool[self.job.index])
            # The prefix bypasses inference, including the parent menu audit's step-zero hook.
            self.pi.events.append([])
        self.forced = self.part = None
        self.target = False
        s = self.start
        if step<s.step:
            self.phase.read(f,q,vocab)
            native,seat,_,_,n = s.moves[step]
            require(q.seat==seat and native in binding and len(binding)==n,"stale accepted action")
            self.forced = list(binding).index(native)
            self.pending = LocalState(q.view,q.stage,q.seat,q.kind,q.family,q.active,q.hist,
                                      mode=np.zeros(7,np.float32))
        else:
            self.pending = self.pi.perceive(f,q,binding,choices,vocab)
            self.target = self.phase.start==s.step and scope(f,q,vocab)==s.phase
            require(step!=s.step or self.target,"wrong public room")
        return self.pending

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"wrong training seat")
        if self.forced is not None:
            self.prefix += 1
            return [only(np.zeros(qs[0].view.n,np.float32),self.forced)]
        z = self.pi(qs)[0]
        parts = features(qs[0]) if self.target else None
        if parts is None:
            return [only(z,int(z.argmax()))]
        self.part = parts,z
        return [self.net.scores(z,parts)/PPO["temperature"]]

    def audit(self,t,f,g,q,binding,j,z,choices,h,vocab):
        require(t is self.job and q is self.pending and g.step_id==f.step_id+1,"wrong training receipt")
        self.pending = None
        self.received += 1
        step = int(f.step_id)
        if self.part is None:
            require(j==int(z.argmax()),"unplanned sampling")
        if self.forced is not None:
            require(self.forced==j and h.moves[-1]==self.start.moves[step],"changed prefix")
        if not self.target:
            return
        require(self.start.step==h.fights[-1]["step"] and q.view.public.shape==(24,),"misaligned event")
        sample = None if self.part is None else Sample(*self.part,z.astype(np.float32),int(j))
        self.events[keys(t)][step] = Event(step,int(f.gvals[G.COMBAT_ROUND]),q.view.public.copy(),sample)

    def finish(self,episodes):
        require(len(episodes)==self.next==len(self.queue) and self.pending is None,"missing training team")
        batch = []
        for t,g in zip(self.queue,episodes,strict=True):
            s,r = unpack(self.pool[t.index]),g.row
            events = self.events.pop(keys(t))
            r.update(prefix_actions=s.step,source=s.source,target=s.phase,
                     missing=[i for i,e in events.items() if visible_hp(e.public) is None],
                     randomized=[i for i,e in events.items() if e.action is not None])
            f = inspect(r,t,s)
            require(list(events)==list(range(s.step,f["end"])),"incomplete target battle")
            batch.append(Game(r,events))
        require(not self.events and self.prefix==sum(g.row["prefix_actions"] for g in batch)
                and self.received==sum(g.row["steps"] for g in batch),"missing receipts")
        self.pi.fixed()
        self.pi.events.clear()
        return batch


def receipt(rows,queue,pool):
    lines = []
    for r,t in zip(rows,queue,strict=True):
        f = inspect(r,t,unpack(pool[t.index]))
        seats = Counter(r["moves"][i][1] for i in r["randomized"])
        early = [x["status"]=="won" for x in r["fights"] if x["act"]==2][:2]
        lines.append([t.index,t.lane,r["trace"],r["steps"],r["prefix_actions"],seats[0],seats[1],
                      int(f["status"]=="won"),int(r["highest_act"]>=2),int(early==[True,True]),
                      int(r["result"]=="win"),len(r["missing"]),f["rounds"],sum(max(0,x) for x in f["end_hp"]),
                      int(f["first_down"] is not None),int(f["status"]=="departed")])
    return lines


def generate(folder,tag,pool,pi,learner):
    start = perf_counter()
    path = block_at(folder,tag["first"]//BLOCK)
    rows,updates = [],[]
    with Arenas(path/"native",1,None,MODE) as env:
        for t in range(tag["first"],tag["first"]+BLOCK):
            queue = jobs(tag["room"],pool,t)
            driver = Driver(pi,learner,queue,pool)
            env.hosts[0].features = driver.perceive
            before = pi.calls
            episodes,stats = env.collect(queue,driver,keep=False,audit=driver.audit)
            env.hosts[0].features = None
            batch = driver.finish(episodes)
            require(pi.calls-before+driver.prefix==driver.received==stats["events"],"missing forward")
            ppo = learner.update(batch)
            records = [g.row for g in batch]
            updates.append(dict(games=receipt(records,queue,pool),ppo=ppo))
            rows.extend(records)
            del batch,driver,episodes
    write_rows(path/"games.jsonl.gz",rows)
    state = learner.pack()
    atomic(path/"state.json",state)
    return dict(**tag,updates=updates,seconds=perf_counter()-start,dir=path.name,files=files(path),after=digest(state))


def audit(folder,mark,tag,pool,before):
    require(all(mark[k]==v for k,v in tag.items()) and len(mark["updates"])==BLOCK and
            mark["seconds"]>0,"training identity or size changed")
    home = agreement(folder,mark)
    state = load(home/"state.json")
    require(state["epoch"]==tag["first"]+BLOCK and digest(state)==mark["after"],"incomplete update")
    rows = read_rows(home/"games.jsonl.gz")
    native = reconcile(home/"native/host-0.log",rows,MODE)
    d.c.verify_native(home,rows,[native])
    used = 0
    first = before["net"]["model"]
    steps = before["optimizer"]["steps"]
    for t,update in enumerate(mark["updates"],tag["first"]):
        queue = jobs(tag["room"],pool,t)
        lines = receipt(rows[used:used+len(queue)],queue,pool)
        used += len(queue)
        p = update["ppo"]
        counts = [sum(v[j] for v in lines) for j in (5,6)]
        require(set(p)==KEYS and lines==update["games"] and min(counts)>0,"invalid training history")
        first = metric(p,t,first,sum(counts))
        steps += p["updates"]
    require(len(rows)==used and first==state["net"]["model"] and p["ema"]==state["ema"]["model"]
            and state["optimizer"]["steps"]==steps,"wrong optimizer or actor")
    proof = dict(native=native,**{k:mark[k] for k in ("updates","before","after","seconds")})
    return state,proof


def exercise(root,identity,pi,learned,entries):
    from act_duel import initial
    until = max(next(i for i,e in enumerate(entries) if k in e["openings"]) for k in d.ROOMS)+1
    panel = d.tokens("train")[:until]
    for tag,heads in (("initial",{k:initial() for k in d.ROOMS}),("joint",learned)):
        actor = Agent(pi,heads,capture=True)
        raw,_,_,_ = d.c.block(root/tag,tag,identity,0,panel,"train",actor)
        require(len(actor.records)==len(raw) and {x[1] for group in actor.records for x in group}==set(d.ROOMS),
                "unexercised room")
        if tag=="initial":
            require([d.record(r) for r in raw]==entries[:until],"initial delta changed parent behavior")
    print("QA-only: zero residual matched full parent traces and both rooms were exercised",len(panel),"x 2")


def run(a,reg,assets,menu,nets,bank):
    qa = a.action=="qa"
    count = BLOCK if qa else a.until or EPOCHS
    require(0<count<=EPOCHS and count%BLOCK==0 and (not a.audit or count==EPOCHS) and
            (not qa or not (a.until or a.audit)),"invalid training budget")
    home = a.out/d.LOCAL
    root = home/("qa-"+uuid.uuid4().hex[:10] if qa else "learn")
    b.bind(a.out,assets[0])
    b.bind(home,dict(bank=reg["design"]["parent"]))
    b.bind(root,dict(id=reg["identity"]))
    headroom(home)
    with checksum(a.native):
        pools,entries = extract(home,reg,bank)
        print("Validated training openings",{k:len(v) for k,v in pools.items()},flush=True)
        pi = None
        if not a.audit:
            base = Fused(a.parent,assets[0])
            pi = d.f.policy(base,assets,a.out,d.PARENT,menu,nets)
        reports,learned = {},{}
        for room,pool in pools.items():
            folder = root/room
            learner = Learner()
            blocks,models = [],{}
            for t in range(0,count,BLOCK):
                for directory in (a.out,home,root):
                    headroom(directory)
                path = folder/f"done-{t//BLOCK:03}.json"
                before = learner.pack()
                tag = dict(study=reg["identity"],room=room,first=t,before=digest(before))
                new = not path.exists()
                if new:
                    require(pi is not None,"missing trained block")
                    mark = generate(folder,tag,pool,pi,learner)
                else:
                    mark = load(path)
                state,proof = audit(folder,mark,tag,pool,before)
                learner.restore(state)
                if new:
                    atomic(path,mark)
                blocks.append(proof)
                if t+BLOCK in (MID,EPOCHS):
                    models[str(t+BLOCK)] = state["ema"]
                lines = [v for u in proof["updates"] for v in u["games"]]
                if new or t+BLOCK==count:
                    print(now()[11:19],room,t+BLOCK,"/",count,"wins",sum(v[7] for v in lines),"of",len(lines),
                          "sampled",[sum(v[i] for v in lines) for i in (5,6)],
                          "sps",round(proof["native"]["decisions"]/proof["seconds"],1),flush=True)
            if qa:
                learned[room] = learner.ema.pack()
            if count==EPOCHS:
                report = dict(identity=reg["identity"],room=room,models=models,blocks=blocks)
                report["digest"] = digest(report)
                validate(report,reg,bank,room)
                d.m.written(root/(room+".json"),report,not a.audit)
                reports[room] = report
        if qa:
            exercise(root,reg["identity"],pi,learned,entries)
        if a.audit:
            for k,v in reports.items():
                dst = model_path(k)
                if dst.exists():
                    original = load(dst)
                    validate(original,reg,bank,k)
                    same_run(original,v)
                else:
                    d.m.written(dst,v,True)
        if pi:
            pi.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU")
        print("PASS",a.action,"verified optimizer chain, native outcomes, prefixes and contributions from both seats")
