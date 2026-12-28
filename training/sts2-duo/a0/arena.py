"""Native double Silent rollouts. First prompt through natural terminal, no forced shortcuts."""
from common0 import require,wire_id,FLAGS,native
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


def sane(f,who):
    require(f.is_obs and f.step_id==0 and f.n_seats==2 and f.gvals[G.ASCENSION]==0 and
            who.vocab.name("enum:GameMode",int(f.gvals[G.GAME_MODE]))=="Standard" and
            all(int(s[S.CHARACTER_ID])==who.silent for s in f.table(T.SEATS)) and
            counters(f)==[0,0,0] and int(f.gvals[G.ACT_INDEX])==0,"expected Standard A0 SILENT duo")


class ZeroLane(Lane):
    def __init__(self,log,worker,features):
        super().__init__(log,worker)
        self.receipts=[]
        self.features=features

    def reconcile(self):
        return native(self.log,self.receipts)

    def play(self,task,keep=False,audit=None):
        require(task.method in ("greedy","sample") and (task.method=="greedy" or task.split in ("train","qa")),
                "no sampling from evaluation panels")
        self.n+=1
        self.last=dict(seed=task.seed,index=task.index,stage="RESET")
        f=yield proto.encode_reset(proto.ResetCmd((self.silent,self.silent),0,wire_id(task.seed),flags=FLAGS))
        sane(f,self)
        ep=int(f.episode_id)
        tracker,diary=History(self.vocab),Diary()
        rng=[np.random.default_rng([task.root,task.replica,task.index,task.lane,i]) for i in range(2)]
        preferred=task.index%2
        trace=hashlib.sha256()
        events=[]
        free=[[0,0],[0,0]]
        elapsed=[]
        while f.is_obs:
            tick=perf_counter_ns()
            i=int(f.step_id)
            require(i==len(tracker.moves) and int(f.episode_id)==ep and f.gvals[G.ASCENSION]==0,
                    "stale frame or difficulty changed")
            p=tracker.arrive(f)
            self.last=dict(seed=task.seed,index=task.index,step=i,stage=Kind(f.kind).name,point=p,
                           recent=tracker.menu[-3:])
            record_observation(trace,f)
            q,b,key,choices,joint=decision(f,preferred,diary,self.mend,self.vocab)
            if self.features:
                q=self.features(f,q,b,choices,self.vocab)
            if joint:
                preferred=1-q.seat
            z=np.asarray((yield q),np.float64)
            require(z.shape==(len(b),) and q.view.n==len(b) and np.isfinite(z).all(),"bad score")
            seat=q.seat
            j=int(np.argmax(z if task.method=="greedy" else z+rng[seat].gumbel(size=len(b))))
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
        self.receipts.append(dict(episode=ep,result=info["result"],steps=info["steps"]))
        row=dict(index=task.index,seed=task.seed,episode=ep,worker=self.lane,split=task.split,
                 replica=task.replica,lane=task.lane,version=task.version,method=task.method,priority=task.index%2,
                 ascension=0,mode="Standard",characters=["SILENT","SILENT"],trace=trace.hexdigest(),
                 accepted=int(f.step_id),choices=free,prefix_actions=0,latency_us=elapsed,**info)
        return Trial(row,events)


class Arenas(Pool):
    def __init__(self,out,n,features=None):
        super().__init__(out,n)
        self.hosts=[ZeroLane(h.log,h.lane,features) for h in self.hosts]
