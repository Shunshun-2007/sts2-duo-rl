"""Train five PPO residuals using real reset-to-terminal games on the menu training split only."""
from collections import Counter, defaultdict
from time import perf_counter
import uuid

import act_base as b
import act_choice as m
import act_confirm as c
from act_base import MODE,BATCH,require,now,atomic,load,digest,agreement,write_rows,read_rows,headroom
from act_encounter import (CUES,EPOCHS,BLOCK,RNG,REP,ROOTDIR,PAIRS,check_bank,exposed,
                           prefix_record,schedule,validate_run,contrast_start)
from act_encounter_actor import cue,prepare,policy
from act_model import SCALE,np,torch
from act_ppo import Learner
from act_credit import Baseline,PUBLIC,center,other_lanes,target_rows,episode_value
from act_roll import Start,Action,Game,Event,only,keys
from act_train import block_at
from act_host import Arenas
from act_merged import Fused
from shared_duo import G,LocalState
from platform_duo import DIST
from stock_cli import files
from checks import checksum
from venue import RunJob,reconcile

FIELDS = "first last ema grad kl actions updates clip epoch max_error".split()


def extract(out,source,group):
    """Keep only the verified opening and replay data, never an evaluation trajectory."""
    table = load(DIST/"vocab/vocab.json")["categories"]["monster"]["entries"]
    require(all(table[j]==k for k,(_,j) in CUES.items()),"different monster vocabulary")
    pools,records = {k:{} for k in CUES},{k:[] for k in CUES}
    seeds = m.partitions()["train"]
    folder = out/m.LOCAL/"train"/m.CONTROL
    require(len(group)==len(seeds),"training split size")
    for i in range(0,len(group),BATCH):
        headroom(out)
        rows,values,_,_ = c.block(folder,m.CONTROL,source,i,seeds[i:i+BATCH],"train",None)
        require(group[i:i+BATCH]==values,"training reference differs")
        for r in rows:
            for key,j,f in exposed(r,CUES):
                phase = CUES[key][0]
                records[key].append(prefix_record(r,j,phase))
                pools[key][r["index"]] = Start(r["index"],"train",r["moves"][:f["step"]],
                                                r["starts"][:j+1],phase,r["trace"])
        del rows
    for name,bank in records.items():
        require(set(check_bank(bank,group,name))==set(pools[name]),"incomplete training records")
    return pools,records


def jobs(name,pool,t):
    seeds = m.partitions()["train"]
    salt = RNG+list(CUES).index(name)*1000+t
    return [RunJob(seeds[i],i,"train","sample",salt,REP,lane,t) for i,lane in schedule(name,pool,t)]


def inspect(r,t,name,s):
    b.check(r)
    require(r["seed"]==t.seed==m.partitions()["train"][s.index] and r["index"]==s.index==t.index and
            r["priority"]==t.index%2 and r["split"]==s.split==t.split=="train" and
            r["method"]==t.method=="sample" and r["mode"]==MODE and r["ascension"]==10 and
            r["characters"]==b.PLAN["seats"] and r["result"] in ("win","loss") and not r["worker"] and
            all(r[k]==getattr(t,k) for k in ("replica","version","lane","age")) and not r["retry"] and
            r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]),"unmatched training job")
    require(r["source"]==s.source and r["prefix_actions"]==s.step and r["moves"][:s.step]==s.moves
            and r["starts"][:len(s.starts)]==s.starts and r["target"]==s.phase==CUES[name][0] and
            r["encounter"]==name,"changed accepted prefix or target observation")
    j = len(s.starts)-1
    f = r["fights"][j]
    require((name,j,f)==next(exposed(r,[name])) and f["step"]==s.step and f["end"]<=r["steps"],
            "different encounter")
    for field in ("randomized","missing","visible"):
        items = r[field]
        require(items==sorted(set(items)) and all(s.step<=i<f["end"] for i in items),"outside target fight")
    require(r["visible"] and r["visible"][0]==s.step and
            all(i in r["visible"] and r["moves"][i][-1]>1 for i in r["randomized"]),"off-cue randomization")
    return f


class Driver:
    """The scheduler can replay prefixes. The residual sees only current seat features."""
    def __init__(self,base,assets,out,name,learner,queue,pool):
        self.battle,self.pi = prepare(base,assets,out,{})
        self.name,self.net = name,learner.net
        self.queue,self.pool = queue,pool
        self.next = self.prefix = self.received = 0
        self.events = {keys(t):{} for t in queue}
        self.vis = {keys(t):[] for t in queue}
        self.pending = None

    def perceive(self,f,q,binding,choices,vocab):
        require(self.pending is None,"stale request")
        step = int(f.step_id)
        if not step:
            self.job = self.queue[self.next]
            self.next += 1
            self.start = self.pool[self.job.index]
        self.forced = self.part = None
        self.target = False
        s = self.start
        if step<s.step:
            self.battle.phase.read(f,q,vocab)
            native,seat,_,_,n = s.moves[step]
            require(q.seat==seat and native in binding and len(binding)==n,"cannot replay accepted move")
            self.forced = list(binding).index(native)
            self.pending = LocalState(q.view,q.stage,q.seat,q.kind,q.family,q.active,q.hist,
                                      mode=np.zeros(7,np.float32))
        else:
            self.pending = self.pi.perceive(f,q,binding,choices,vocab)
            self.target = self.battle.phase.start==s.step and self.battle.slot==s.phase
            if step==s.step:
                require(self.target and cue(self.battle.slot,self.pending)==self.name,"wrong visible opening")
            self.battle.nets = {self.name:self.net} if self.target else {}
        return self.pending

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"one training seat")
        if self.forced is not None:
            self.prefix += 1
            return [only(np.zeros(qs[0].view.n,np.float32),self.forced)]
        z = self.pi(qs)[0]
        self.part = self.battle.part
        if self.part is None:
            return [only(z,int(z.argmax()))]
        require(self.target and self.battle.used==self.name,"wrong sampling policy")
        return [z/SCALE]

    def audit(self,t,f,g,q,binding,j,z,choices,h,vocab):
        require(t is self.job and q is self.pending and g.step_id==f.step_id+1,"wrong training receipt")
        self.pending = None
        self.received += 1
        if self.part is None:
            require(j==int(z.argmax()),"unplanned sampling")
        step = int(f.step_id)
        if self.forced is not None:
            require(self.forced==j and h.moves[-1]==self.start.moves[step],"changed replay")
        if not self.target:
            return
        require(self.start.step==h.fights[-1]["step"] and q.view.public.shape==(24,),"misaligned event")
        if self.battle.used:
            require(self.battle.used==self.name,"another cue was active")
            self.vis[keys(t)].append(step)
        a = None
        if self.part is not None:
            ids,x,parent = self.part
            a = Action(ids,x,parent,z.astype(np.float32),int(j))
        self.events[keys(t)][step] = Event(step,int(f.gvals[G.COMBAT_ROUND]),q.view.public.copy(),a)

    def finish(self,episodes):
        require(len(self.queue)==self.next==len(episodes) and self.pending is None,"missing training team")
        out = []
        for t,g in zip(self.queue,episodes,strict=True):
            s,r = self.pool[t.index],g.row
            events = self.events.pop(keys(t))
            r.update(prefix_actions=s.step,source=s.source,target=s.phase,encounter=self.name,
                     visible=self.vis.pop(keys(t)),missing=[i for i,x in events.items() if hidden(x.public)],
                     randomized=[i for i,x in events.items() if x.action is not None])
            f = inspect(r,t,self.name,s)
            require(list(events)==list(range(s.step,f["end"])),"incomplete battle")
            out.append(Game(r,events))
        require(not self.events and not self.vis and self.prefix==sum(g.row["prefix_actions"] for g in out)
                and self.received==sum(g.row["accepted"] for g in out),"incomplete sampling")
        self.battle.nets = {}
        self.pi.fixed()
        return out


def hidden(p):
    return p[17]<0 or p[20]<0


def labels(game):
    """Use only the selected encounter for local returns, the actual run for onward credit."""
    r = game.row
    f = next(x for x in r["fights"] if x["step"]==r["prefix_actions"])
    restricted = dict(r,fights=[f])
    events = {}
    # A missing HP value must never look like a kill. These copies are for
    # credit only. They never change observations or the replayed game state.
    last = np.zeros(3,np.float32)
    for i,e in game.events.items():
        p = e.public.copy()
        if hidden(p):
            p[[17,20,21]] = last
        else:
            last = p[[17,20,21]]
        events[i] = Event(i,e.turn,p,e.action)
    terms,q = target_rows(Game(restricted,events))
    total = episode_value(r)
    for _,_,y in terms:
        y[2] = total
    return terms,q+.18*(total-episode_value(restricted))


class Critic(Baseline):
    def advantages(self,games):
        groups = defaultdict(list)
        quality,actions,x,y,owner = [],[],[],[],[]
        require(len({g.row["encounter"] for g in games})==1,"mixed encounter group")
        for i,g in enumerate(games):
            parts,q = labels(g)
            quality.append(q)
            groups[g.row["index"]].append(i)
            for action,state,targets in parts:
                actions.append(action)
                x.append(state)
                y.append(targets)
                owner.append(i)
        require(actions,"no eligible visible decisions")
        x,y = np.stack(x),np.asarray(y,np.float64)
        residual = y-x@np.linalg.solve(self.xx+8.*np.eye(PUBLIC),self.xy)
        self.xx = .94*self.xx+x.T@x
        self.xy = .94*self.xy+x.T@y
        short,fight,onward = (center(v) for v in residual.T)
        relative = center(other_lanes(quality,groups)[owner])
        adv = .46*short+.21*fight+.05*onward+.28*relative
        require(np.isfinite(adv).all(),"invalid paired credit")
        return actions,center(adv).astype(np.float32),{}


def receipt(rows,queue,pool,name):
    lines = []
    for r,t in zip(rows,queue,strict=True):
        f = inspect(r,t,name,pool[t.index])
        seats = Counter(r["moves"][i][1] for i in r["randomized"])
        early = [x["status"]=="won" for x in r["fights"] if x["act"]==2][:2]
        lines.append([t.index,t.lane,r["trace"],r["steps"],r["prefix_actions"],seats[0],seats[1],
                      int(f["status"]=="won"),int(r["highest_act"]>=2),int(early==[True,True]),
                      int(r["result"]=="win"),len(r["missing"])])
    return lines


def generate(folder,tag,out,name,pool,base,assets,learner):
    start = perf_counter()
    path = block_at(folder,tag["first"]//BLOCK)
    rows,updates = [],[]
    with Arenas(path/"native",1,None,MODE) as env:
        for t in range(tag["first"],tag["first"]+BLOCK):
            queue = jobs(name,pool,t)
            driver = Driver(base,assets,out,name,learner,queue,pool)
            env.hosts[0].features = driver.perceive
            before = base.calls
            episodes,stats = env.collect(queue,driver,keep=False,audit=driver.audit)
            env.hosts[0].features = None
            batch = driver.finish(episodes)
            require(base.calls-before+driver.prefix==driver.received==stats["events"],"missing actor call")
            ppo = learner.update(batch)
            records = [g.row for g in batch]
            lines = receipt(records,queue,pool,name)
            updates.append(dict(games=lines,ppo={k:ppo[k] for k in FIELDS}))
            rows.extend(records)
            del episodes,batch,driver
    base.fixed()
    write_rows(path/"games.jsonl.gz",rows)
    state = learner.pack()
    atomic(path/"state.json",state)
    return dict(**tag,updates=updates,seconds=perf_counter()-start,dir=path.name,files=files(path),
                after=digest(state))


def audit(folder,mark,tag,name,pool,first):
    require(all(mark[k]==v for k,v in tag.items()) and len(mark["updates"])==BLOCK and
            mark["seconds"]>0,"training identity or size changed")
    home = agreement(folder,mark)
    state = load(home/"state.json")
    require(state["epoch"]==tag["first"]+BLOCK and digest(state)==mark["after"],"incomplete update")
    rows = read_rows(home/"games.jsonl.gz")
    native = reconcile(home/"native/host-0.log",rows,MODE)
    c.verify_native(home,rows,[native])
    taken = 0
    for t,update in enumerate(mark["updates"],tag["first"]):
        queue = jobs(name,pool,t)
        lines = receipt(rows[taken:taken+len(queue)],queue,pool,name)
        taken += len(queue)
        p = update["ppo"]
        require(update["games"]==lines and p["first"]==first!=p["last"] and p["grad"]>0 and
                p["actions"]==sum(v[5]+v[6] for v in lines)>0 and p["epoch"]==t+1 and
                p["updates"]>0 and p["max_error"]<5.e-5,"invalid training history")
        first = p["last"]
    require(len(rows)==taken and p["last"]==state["net"]["model"] and p["ema"]==state["ema"]["model"],
            "different saved actor")
    proof = dict(native=native,**{k:mark[k] for k in ("updates","before","after","seconds")})
    return state,proof


def exercise(root,out,pools,group,assets,base,learned,menus):
    # Unscored dry run. Use the shortest contiguous training window containing
    # all five triggers. No activation is manufactured or supplied to the actor.
    start = min((i for i in range(len(group)) if all(any(j>=i for j in pool) for pool in pools.values())),
                key=lambda i:max(min(j for j in pool if j>=i) for pool in pools.values())-i)
    end = 1+max(min(j for j in pool if j>=start) for pool in pools.values())
    tokens = m.partitions()["train"][start:end]
    def rollout(label,key,coeff,heads):
        headroom(out)
        agent = policy(base,assets,out,key,coeff,heads)
        raw,v,_,_ = c.block(root/label,label,"qa",start,tokens,"train",agent)
        return raw,v
    original = {k:assets[3]["deck-E"]["heads"][s] for k,(s,_) in CUES.items()}
    left,rows = rollout("original","vs-early",{},original)
    require(rows==group[start:end],"routing changed the initial model")
    for _,y,phase,_ in PAIRS[1:]:
        right,_ = rollout(y,y,{},learned)
        for a,z in zip(left,right,strict=True):
            contrast_start(a,z,phase)
        left = right
    rollout("active-menus","vs-early",menus,learned)
    print("Verified QA-only deployment with and without fitted menus",len(tokens),"x 5",flush=True)


def run(a,reg,assets):
    qa = a.action=="qa"
    require(not qa or not (a.audit or a.until),"fixed QA size")
    count = BLOCK if qa else a.until or EPOCHS
    require(0<count<=EPOCHS and count%BLOCK==0,"use complete specialist blocks")
    root = a.out/ROOTDIR/("qa-"+uuid.uuid4().hex[:10] if qa else "learn")
    b.bind(a.out,assets[0])
    b.bind(root,dict(id=reg["identity"]))
    source = reg["design"]["source"]
    _,menus = m.deploy(source)
    group = load(m.file("train"))["groups"][m.CONTROL]["rows"]
    with checksum(a.native):
        pools,records = extract(a.out,source,group)
        print("Verified training-only starts",{k:len(v) for k,v in pools.items()},flush=True)
        base = None if a.audit else Fused(a.parent,assets[0])
        learned = {}
        for name,(phase,_) in CUES.items():
            pool,bank = pools[name],records[name]
            folder = root/name
            initial = assets[3]["deck-E"]["heads"][phase]
            learner = Learner(initial)
            learner.critic = Critic()
            blocks = []
            for t in range(0,count,BLOCK):
                headroom(a.out)
                headroom(root)
                path = folder/f"done-{t//BLOCK:03}.json"
                before = learner.pack()
                tag = dict(study=reg["identity"],name=name,bank=digest(bank),first=t,before=digest(before))
                new = not path.exists()
                if new:
                    require(base is not None,"missing registered update")
                    mark = generate(folder,tag,a.out,name,pool,base,assets,learner)
                else:
                    mark = load(path)
                state,proof = audit(folder,mark,tag,name,pool,before["net"]["model"])
                learner.restore(state)
                if new:
                    atomic(path,mark)
                blocks.append(proof)
                lines = [v for u in proof["updates"] for v in u["games"]]
                print(now()[11:19],name,t+BLOCK,"/",count,"target wins",sum(v[7] for v in lines),
                      "of",len(lines),"sampled",[sum(v[i] for v in lines) for i in (5,6)],
                      "sps",round(proof["native"]["decisions"]/proof["seconds"],1),flush=True)
            if count==EPOCHS:
                result = dict(study=reg["identity"],cue=name,bank=bank,initial=initial["model"],
                              actor=learner.ema.pack(),blocks=blocks)
                result["digest"] = digest(result)
                validate_run(result,reg,group,name)
                m.written(root/(name+".json"),result,not a.audit)
            if qa:
                require(all(sum(v[i] for v in lines)>0 for i in (5,6)),"neither seat may be omitted")
                learned[name] = learner.ema.pack()
        if qa:
            exercise(root,a.out,pools,group,assets,base,learned,menus)
        if base:
            base.fixed()
        require(not torch.cuda.is_initialized(),"unexpected GPU")
        print("PASS",a.action,"encounter logs, optimizer chain, prefix replays and both seats")
