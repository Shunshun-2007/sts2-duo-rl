"""Training only. Replay logged actions from a real reset and verify the entire target prefix."""
from collections import Counter
from dataclasses import dataclass
from act_base import MODE, PLAN, check, require, token
from act_controller import PHASES, Phase
from act_model import inputs, SCALE, np
from shared_duo import LocalState, G
from venue import RunJob, Arenas


def scope(f,number):
    if f["act"]==1:
        return "boss" if f["room"]=="Boss" else "climb"
    if f["act"]==2 and number<=2:
        return "early"
    return None


def battles(r):
    second = 0
    for f in r["fights"]:
        second += int(f["act"]==2)
        yield scope(f,second),f


@dataclass(slots=True)
class Start:
    index: int
    split: str
    moves: list
    starts: list
    phase: str
    source: str

    @property
    def step(self):
        return len(self.moves)

    @property
    def key(self):
        return self.starts[-1]["prefix"]


def source(r,goal,split="train"):
    require(split in ("qa","train") and r["split"]==split and r["seed"]==token(split,r["index"])
            and r["ascension"]==10 and r["mode"]==MODE and r["characters"]==PLAN["seats"]
            and r["result"] in ("win","loss") and r["accepted"]==r["steps"]
            and goal in ("boss","early"),"bad training source")
    check(r)
    for k,(name,f) in enumerate(battles(r)):
        if name==goal:
            require(r["starts"][k]["step"]==f["step"] and f["step"]>0,"missing battle start")
            return Start(r["index"],split,r["moves"][:f["step"]],r["starts"][:k+1],goal,r["trace"])
    return None


def keys(job):
    return job.index,job.lane


@dataclass(slots=True)
class Action:
    ids: object
    x: object
    parent: object
    old: object
    chosen: int


@dataclass(slots=True)
class Event:
    step: int
    turn: int
    public: object
    action: object


@dataclass(slots=True)
class Game:
    row: dict
    events: dict


def only(z,action):
    out = np.full_like(z,-1.e9,dtype=np.float32)
    out[action] = 0.
    return out


class Sampler:
    """Prefix bindings are accessible to the environment scheduler only, never to the model."""
    def __init__(self,base,goal,model,jobs,sources):
        self.base,self.goal,self.model = base,goal,model
        self.jobs,self.sources = jobs,sources
        require(goal in PHASES and base.arm=="merged" and len(jobs)==len(set(map(keys,jobs))) and
                (goal=="climb")== (not sources),"training queue")
        self.next = self.received = self.prefix = 0
        self.events = {keys(j):{} for j in jobs}
        self.pending = None
        self.clock = Phase()
        self.stage = None
        self.stats = Counter()

    def perceive(self,f,q,b,choices,vocab):
        require(self.pending is None,"pending request")
        step = int(f.step_id)
        if step==0:
            t = self.jobs[self.next]
            self.next += 1
            require(t.split in ("train","qa") and t.method=="sample" and t.seed==token(t.split,t.index)
                    and t.parent is None,"sampling outside training")
            self.job = t
            self.start = self.sources.get(t.index)
            if self.goal!="climb":
                s = self.start
                require(s and (s.index,s.split,s.phase)==(t.index,t.split,self.goal),"prefix source changed")
        self.stage = self.clock.read(f,q,vocab)
        self.forced = None
        self.data = None
        if self.start and step<self.start.step:
            native,seat,verb,joint,n = self.start.moves[step]
            require(q.seat==seat and native in b and len(b)==n,"training replay mismatch")
            self.forced = list(b).index(native)
            self.pending = LocalState(q.view,q.stage,q.seat,q.kind,q.family,q.active,q.hist,
                                      mode=np.zeros(7,np.float32))
        else:
            if self.start and step==self.start.step:
                require(self.goal==self.stage==self.start.phase and self.clock.start==step,"missed target")
            self.pending = self.base.perceive(f,q,b,choices,vocab)
        return self.pending

    def __call__(self,qs):
        require(len(qs)==1 and qs[0] is self.pending,"multiple requests")
        q = self.pending
        if self.forced is not None:
            self.prefix += 1
            return [only(np.zeros(q.view.n,np.float32),self.forced)]
        z = self.base.one(q)
        info = inputs(q) if self.goal==self.stage else None
        if info is None:
            return [only(z,int(z.argmax()))]
        self.data = (*info,z)
        return [self.model.scores(z,info)/SCALE]

    def audit(self,t,f,g,q,b,j,z,choices,h,vocab):
        require(t is self.job and q is self.pending and g.step_id==f.step_id+1,"wrong receipt")
        self.pending = None
        self.received += 1
        if self.data is None:
            require(j==int(z.argmax()),"randomized out of scope")
        if self.forced is not None:
            require(self.forced==j and h.moves[-1]==self.start.moves[int(f.step_id)],"changed replay")
            return
        if self.stage==self.goal:
            action = None
            if self.data is not None:
                ids,x,base = self.data
                action = Action(ids,x,base,z.astype(np.float32),int(j))
                self.stats["eligible"] += 1
                self.stats["seat"+str(q.seat)] += 1
                self.stats["changed"] += int(j!=int(base.argmax()))
                self.stats["greedy_changed"] += int(int(z.argmax())!=int(base.argmax()))
            step = int(f.step_id)
            # Public state only. No future labels or second hand is present.
            state = q.view.public.copy()
            require(state.shape==(24,) and self.clock.start==h.fights[-1]["step"],"fight alignment")
            self.events[keys(t)][step] = Event(step,int(f.gvals[G.COMBAT_ROUND]),state,action)
            self.stats["target_steps"] += 1

    def finish(self,games):
        out = []
        require(self.next==len(self.jobs)==len(games) and self.pending is None,"missing job")
        index = {keys(j):j for j in self.jobs}
        for g in games:
            r = g.row
            k = r["index"],r["lane"]
            s = self.sources.get(r["index"])
            r["prefix_actions"] = s.step if s else 0
            r["source"] = s.source if s else None
            r["target"] = self.goal
            rec = self.events.pop(k)
            r["randomized"] = [e.step for e in rec.values() if e.action is not None]
            inspect(r,index.pop(k),self.goal,s)
            expect = [j for name,f in battles(r) if name==self.goal for j in range(f["step"],f["end"])]
            require(list(rec)==expect,"wrong training segment")
            out.append(Game(r,rec))
        require(not index and not self.events and self.prefix==sum(x.row["prefix_actions"] for x in out)
                and self.received==sum(x.row["accepted"] for x in out),"incomplete training coverage")
        self.stats.update(prefix=self.prefix,received=self.received)
        return out


def inspect(r,t,goal,s):
    check(r)
    require(r["index"]==t.index and r["seed"]==token(t.split,t.index)==t.seed and
            r["split"]==t.split and t.split in ("qa","train") and r["target"]==goal and
            r["method"]==t.method=="sample" and r["mode"]==MODE and r["ascension"]==10 and
            r["characters"]==PLAN["seats"] and r["result"] in ("win","loss") and r["worker"]==0 and
            all(r[k]==getattr(t,k) for k in ("replica","version","lane","age")) and not r["retry"]
            and r["steps"]==r["accepted"]==len(r["moves"])==len(r["latency_us"]),"bad training game")
    if s:
        require(r["source"]==s.source and r["prefix_actions"]==s.step and r["moves"][:s.step]==s.moves
                and r["starts"][:len(s.starts)]==s.starts and s.phase==goal and s.split==t.split,
                "changed prefix, scheduler, legal set or target observation")
    else:
        require(goal=="climb" and not r["prefix_actions"] and r["source"] is None,"missing training start")
    wanted = {i for name,f in battles(r) if name==goal for i in range(f["step"],f["end"])}
    require((wanted or goal=="climb") and r["randomized"]==sorted(set(r["randomized"])) and
            all(i in wanted and r["moves"][i][4]>1 for i in r["randomized"]),"invalid randomized actions")


def play(env,base,goal,model,jobs,sources):
    before = base.calls
    sam = Sampler(base,goal,model,jobs,sources)
    require(len(env.hosts)==1,"one training host")
    env.hosts[0].features = sam.perceive
    games,stats = env.collect(jobs,sam,keep=False,audit=sam.audit)
    env.hosts[0].features = None
    out = sam.finish(games)
    require(sam.received==stats["events"]==base.calls-before+sam.prefix,"rollout and actor mismatch")
    return out,dict(sam.stats)
