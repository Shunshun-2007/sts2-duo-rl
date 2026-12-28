"""Native double Silent rollouts. First prompt through natural terminal, no forced shortcuts."""
from platform_duo import require,wire_id,FLAGS,EXE,DIST,HIDE,Path,Counter
import re,subprocess,threading
from time import perf_counter as clock
from episode import (History,Diary,decision,record_observation,proto,G,S,T,Kind,A,Verb,counters,
                     hp,fields,point,latest_action)
from rollout import Lane,Job,Trial
from pool import Pool
from dataclasses import dataclass
import numpy as np
import hashlib
from time import perf_counter_ns


@dataclass(slots=True)
class RunJob(Job):
    replica:int=0
    lane:int=0
    version:int=0
    # Training-only prefix. Never supplied to the policy or allowed for inference.
    parent:object=None
    age:int=0


@dataclass(slots=True)
class Step:
    local: object
    index: int
    logp: float
    fight: int
    floor: int
    act: int
    room: str
    move: str
    ready: bool


def reconcile(log,rows,mode):
    text = Path(log).read_text(encoding="utf-8-sig",errors="replace")
    match = re.search(r"serve done: exit 0, (\d+) episodes \((\d+) win, (\d+) loss, (\d+) truncated, "
                      r"(\d+) aborted, (\d+) abandoned\), (\d+) decisions, (\d+) errors, debug episodes (\d+), "
                      r"debug RESETs refused (\d+), .*?order violations (\d+), choice order (\d+), "
                      r"unmapped refs (\d+), overflows (\d+), UNK lookups (\d+)",text)
    require(match and "; manual gold; wire round trip" in text and ("DREAD MODE (--dread)" in text)==(mode=="Dread") and
            "DEBUG OPTIONS ALLOWED" not in text,"no clean service counters")
    fields = ("teams","wins","deaths","caps","aborts","abandoned","decisions","errors","debug",
              "refused","order","choice_order","unmapped","overflows","unknown")
    stats = dict(zip(fields,map(int,match.groups()),strict=True))
    c = Counter(r["result"] for r in rows)
    require(len(rows)==len({r["episode"] for r in rows})==stats["teams"] and
            [stats[k] for k in ("wins","deaths","caps","aborts")]==[c[k] for k in ("win","loss","cap","abort")]
            and stats["decisions"]==sum(r["steps"] for r in rows) and stats["abandoned"]==0
            and not any(stats[k] for k in fields[7:]),"native totals differ: "+str(stats))
    require(not stats["caps"] and not stats["aborts"],"nonterminal game")
    return dict(mode=mode,**stats)


def sane(f,who):
    require(f.is_obs and f.step_id==0 and f.n_seats==2 and f.gvals[G.ASCENSION]==10 and
            who.vocab.name("enum:GameMode",int(f.gvals[G.GAME_MODE]))==who.mode and
            all(int(s[S.CHARACTER_ID])==who.silent for s in f.table(T.SEATS)) and
            counters(f)==[0,0,0] and int(f.gvals[G.ACT_INDEX])==0,"expected requested A10 SILENT duo")


class RunLane(Lane):
    def __init__(self,log,worker,features,mode):
        super().__init__(log,worker)
        self.receipts=[]
        self.features=features
        self.mode=mode

    def __enter__(self):
        self.err = open(self.log, "xb")
        self.child = subprocess.Popen([str(EXE),"--serve","--manual-gold","--wire"]+(["--dread"] if self.mode=="Dread" else []),
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err,
                                      cwd=DIST, creationflags=HIDE)
        def watchdog():
            while not self.stop.wait(1):
                limit = self.deadline
                if limit and clock() > limit and self.child.poll() is None:
                    self.child.kill()
                    return
        self.timer = threading.Thread(target=watchdog, daemon=True)
        self.timer.start()
        return self



    def reconcile(self):
        return reconcile(self.log,self.receipts,self.mode)

    def play(self,task,keep=False,audit=None):
        require(task.method in ("greedy","sample") and (task.method=="greedy" or task.split in ("train","qa")),
                "no sampling from evaluation panels")
        parent=task.parent
        retry=None
        if parent is not None:
            require(task.split in ("train","qa") and task.method=="sample" and parent["split"]==task.split
                    and parent["seed"]==task.seed and parent["index"]==task.index and parent["mode"]==self.mode
                    and parent["priority"]==task.index%2 and parent["version"]==task.version
                    and parent["replica"]==task.replica and parent["lane"]!=task.lane and not parent["retry"]
                    and parent["reason"]=="DEATH" and parent["fights"][-1]["status"]=="loss",
                    "invalid SIL source")
            retry=parent["fights"][-1]
        self.n+=1
        self.last=dict(seed=task.seed,index=task.index,stage="RESET")
        f=yield proto.encode_reset(proto.ResetCmd((self.silent,self.silent),10,wire_id(task.seed),flags=FLAGS))
        sane(f,self)
        ep=int(f.episode_id)
        tracker,diary=History(self.vocab),Diary()
        rng=[np.random.default_rng([task.root,task.replica,task.index,task.lane,i]) for i in range(2)]
        preferred=task.index%2
        trace=hashlib.sha256()
        events=[]
        free=[[0,0],[0,0]]
        elapsed=[]
        starts=[]
        domains_seen=0
        mode_id=self.vocab.id("enum:GameMode",self.mode)
        while f.is_obs:
            tick=perf_counter_ns()
            i=int(f.step_id)
            require(i==len(tracker.moves) and int(f.episode_id)==ep and f.gvals[G.ASCENSION]==10
                    and int(f.gvals[G.GAME_MODE])==mode_id,
                    "stale frame or difficulty changed")
            p=tracker.arrive(f)
            self.last=dict(seed=task.seed,index=task.index,step=i,stage=Kind(f.kind).name,point=p,
                           recent=tracker.menu[-3:])
            record_observation(trace,f)
            if i==0:
                initial=trace.hexdigest()
            q,b,key,choices,joint=decision(f,preferred,diary,self.mend,self.vocab)
            if q.stage==0 and tracker.active is None:
                stamp=dict(step=i,seat=q.seat,preferred=preferred,joint=bool(joint),
                           legal=list(map(int,b)),prefix=trace.hexdigest())
                starts.append(stamp)
            if retry is not None and i==retry["step"]:
                require(len(starts)==len(parent["starts"]) and starts==parent["starts"]
                        and starts[-1]["step"]==i,"training prefix divergence")
            if self.features:
                q=self.features(f,q,b,choices,self.vocab)
                domains_seen+=int(bool(q.mode[1:].any()))
            if joint:
                preferred=1-q.seat
            z=np.asarray((yield q),np.float64)
            require(z.shape==(len(b),) and q.view.n==len(b) and np.isfinite(z).all(),"bad score")
            seat=q.seat
            j=int(np.argmax(z if task.method=="greedy" else z+rng[seat].gumbel(size=len(b))))
            if retry is not None and i<retry["step"]:
                native,seat0,verb0,joint0,count=parent["moves"][i]
                require(seat==seat0 and joint==joint0 and count==len(b) and native in b,"stale replay")
                j=list(b).index(native)
            native_idx=int(b[j])
            a=f.actions[native_idx]
            require(int(a[A.SEAT])==seat and int(a[A.VERB]) not in (Verb.INVALID,Verb.UNDO_END_TURN),
                    "cross-seat or illegal")
            elapsed.append(int((perf_counter_ns()-tick)//1000))
            trace.update(native_idx.to_bytes(4,"little"))
            nxt=yield proto.encode_step(i,native_idx)
            require(nxt.step_id==i+1 and nxt.episode_id==ep and (nxt.is_obs or nxt.is_terminal),
                    "missing STEP receipt")
            if choices is not None:
                diary.ack(seat,key,j,choices[j])
            tracker.accept(f,nxt,q,b,j,key,choices,joint,z,p)
            if choices is not None:
                tracker.menu[-1]["options"]=list(choices)
            if len(b)>1:
                free[q.stage][seat]+=1
            if keep:
                events.append(Step(q,j,float(z[j]-np.logaddexp.reduce(z)),len(tracker.fights),
                                   p["floor"],p["act"],p["room"],tracker.final_action["move"],len(b)>1))
            if audit:
                audit(task,f,nxt,q,b,j,z,choices,tracker,self.vocab)
            f=nxt
        require(f.is_terminal and f.step_id==f.gvals[G.POLICY_DECISIONS] and
                (not keep or len(events)==f.step_id),"native steps")
        record_observation(trace,f)
        info=tracker.finish(f)
        require(len(starts)==len(info["fights"]) and info["reason"] in ("WIN","DEATH")
                and int(f.gvals[G.GAME_MODE])==mode_id and int(f.gvals[G.ASCENSION])==10,
                "invalid terminal, cannot learn or score")
        if retry is not None:
            require(len(starts)>=len(parent["starts"]) and starts[:len(parent["starts"])]==parent["starts"],
                    "target battle never reached")
        self.receipts.append(dict(episode=ep,result=info["result"],steps=info["steps"]))
        row=dict(index=task.index,seed=task.seed,episode=ep,worker=self.lane,split=task.split,
                 initial=initial,domains_seen=domains_seen,
                 replica=task.replica,lane=task.lane,version=task.version,method=task.method,priority=task.index%2,
                 ascension=10,mode=self.mode,retry=retry is not None,age=task.age,starts=starts,characters=["SILENT","SILENT"],trace=trace.hexdigest(),
                 accepted=int(f.step_id),choices=free,prefix_actions=0,latency_us=elapsed,**info)
        return Trial(row,events)


class Arenas(Pool):
    def __init__(self,out,n,features,mode):
        require(mode in ("Standard","Dread"),"mode")
        super().__init__(out,n)
        self.hosts=[RunLane(h.log,h.lane,features,mode) for h in self.hosts]

    def collect(self,jobs,policy,**kw):
        games,stats=super().collect(jobs,policy,**kw)
        games.sort(key=lambda g:(g.row["index"],g.row["lane"]))
        require(len(games)==len({(g.row["index"],g.row["lane"]) for g in games}),"duplicate lane")
        return games,stats
