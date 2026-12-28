"""One native episode per cell. Factorial coupling exists in the sampler only."""
from base import (require, FAMILIES, K, GATE, PICK, ROUTE, scope)
from dataclasses import dataclass, replace
import numpy as np
from pool import Pool
from rollout import Job, Request, Lane, proto, describe, Kind
from revisit import Memory

# Per seat: previous accepted actions at identical menu, total visits, most recent
# action at this menu, then local running counts and last-action one-hot.
NAMES = ("open","take","skip","travel","proceed","other")
HDIM = 3+2*len(NAMES)


def category(s):
    if s==GATE:
        return 0
    if s.startswith(PICK):
        return 1
    if s.endswith("/SKIP") or s=="SKIP":
        return 2
    if s.startswith(ROUTE):
        return 3
    if s=="PROCEED":
        return 4
    return 5


@dataclass(slots=True)
class Task(Job):
    cell: int = 0


@dataclass(slots=True)
class Local(Request):
    family: int
    active: object
    hist: object
    cached: object = None
    frozen: object = None


@dataclass(slots=True)
class Decision:
    family: int
    seat: int
    pick: int
    logp: float
    cache: tuple


class Diary:
    """Created at RESET. Each lookup and change concerns the acting seat only."""
    def __init__(self):
        self.mem = Memory()
        self.last = [{},{}]
        self.totals = np.zeros((2,len(NAMES)),np.float32)
        self.recent = np.zeros_like(self.totals)

    def before(self,r,choices):
        f,mask = scope(Kind(r.kind).name,choices)
        key,c = self.mem.lookup(r)
        require(key is not None and len(c)==len(choices),"menu projection")
        i = r.seat
        h = np.zeros((r.view.n,HDIM),np.float32)
        h[:,0] = c
        h[:,1] = np.log1p(c.sum())
        if key in self.last[i]:
            h[self.last[i][key],2] = 1
        w = 3+len(NAMES)
        h[:,3:w] = np.log1p(self.totals[i])
        h[:,w:] = self.recent[i]
        return key,Local(r.view,r.stage,i,r.kind,f,np.asarray(mask,bool),h)

    def ack(self,seat,key,pick,move):
        self.mem.accept(seat,key,pick)
        self.last[seat][key] = pick
        k = category(move)
        self.totals[seat,k]+=1
        self.recent[seat].fill(0)
        self.recent[seat,k]=1


class Noise:
    """One local RNG per seat x phase/family. Bits never appear in Local."""
    def __init__(self,t):
        require(t.method in ("greedy","sample") and 0<=t.cell<K,"bad task")
        self.t = t
        self.streams = {}

    def draw(self,q):
        if self.t.method=="greedy":
            return 0.
        # Other menus, battle one and battle two never consume a family's draws.
        f = q.family
        stream = 3+f if f>=0 else q.stage
        k = stream,q.seat
        if k not in self.streams:
            t = self.t
            bit = ((t.cell>>f)&1) if f>=0 else 0
            tag = {"train":1,"dev":2,"qa":3}[t.split]
            self.streams[k] = np.random.default_rng([t.root,tag,t.index,stream,q.seat,bit])
        return self.streams[k].gumbel(size=q.view.n)


class Run(Lane):
    def play(self,job,keep=False,audit=None):
        diary,noise = Diary(),Noise(job)
        actions,targets,repeats = [],[],[]
        binding = None
        def remember(frame,seat,v,b,_,stage,unused):
            nonlocal binding
            require(binding is None and frame is current and seat==q.seat and v is q.view,
                    "stale local binding")
            binding = b
            if stage==1:
                require(tuple(b)==tuple(range(len(choices))),"mixed menu action ids")
            if audit:
                audit(frame,seat,v,b,z,stage,job,q,choices)

        # Reuse the validated native adapter for RESET, schema, scheduling, legal
        # binding, terminal counts and all acknowledgements. It takes argmax of
        # our scores. A sampled action is argmax(raw logits + iid Gumbels).
        parent = super().play(replace(job,method="greedy"),keep=False,audit=remember)
        item = next(parent)
        menu_n = 0
        while True:
            if not isinstance(item,Request):
                current = yield item
                try:
                    item = parent.send(current)
                except StopIteration as tail:
                    trial = tail.value
                    break
                continue
            choices = None
            if item.stage==1:
                choices = describe(current,item.seat,range(item.view.n),0,self.vocab)["choices"]
                key,q = diary.before(item,choices)
            else:
                q = Local(item.view,item.stage,item.seat,item.kind,-1,None,None)
            z = np.asarray((yield q),np.float64)
            require(z.shape==(q.view.n,) and np.isfinite(z).all(),"bad actor logits")
            u = noise.draw(q)
            dispatch = z+u
            chosen = int(dispatch.argmax())
            cmd = parent.send(dispatch)
            require(binding is not None and
                    cmd==proto.encode_step(current.step_id,int(binding[chosen])),"binding changed")
            binding = None
            current = yield cmd
            final = None
            try:
                item = parent.send(current)
            except StopIteration as tail:
                final = tail.value
            # The adapter has validated the STEP response, including terminal STEP.
            if choices is not None:
                diary.ack(q.seat,key,chosen,choices[chosen])
                if q.hist[:,0].sum():
                    repeats.append([menu_n,int(q.hist[:,0].sum()),int(q.hist[chosen,0])])
                if q.family>=0:
                    lp = float(z[chosen]-np.logaddexp.reduce(z))
                    require(q.cached is not None and q.frozen is not None and
                            np.isfinite(lp),"missing action cache")
                    # The alternative here is a diagnostic of the current forward
                    # on the same observation. It never issues another action.
                    targets.append([menu_n,q.family,lp,int((q.frozen+u).argmax())])
                    if keep:
                        actions.append(Decision(q.family,q.seat,chosen,lp,q.cached))
                menu_n += 1
            if final is not None:
                trial = final
                break
        r = trial.row
        require(menu_n==len(r["menu"]) and (not keep or
                (len(targets)==len(actions) and r["result"]!="decision_cap")),"trace incomplete")
        r.update(method=job.method,cell=job.cell,targets=targets,repeats=repeats)
        trial.steps = actions
        return trial


class Hosts(Pool):
    def __init__(self,out,workers):
        super().__init__(out,workers)
        self.hosts = [Run(h.log,h.lane) for h in self.hosts]

    def collect(self,jobs,policy,**kw):
        games,timing = super().collect(jobs,policy,**kw)
        games.sort(key=lambda t:(t.row["index"],t.row["cell"]))
        timing["targets"] = sum(len(t.row["targets"]) for t in games)
        return games,timing
