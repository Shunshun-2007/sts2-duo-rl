"""Supplementary experiment: one learned, seat-local revisit feature.

A compact policy readout is trained by maximum likelihood on the last choice made
at a repeated local observation in successful sampled training episodes.
There are no hand-coded action preferences, no sign constraints and no changes to
the environment, legal set, scoring rule or the original baseline's parameters.
"""
from boot import BASE,HERE,sha,digest,dump,load,require,Path
from design import DESIGN,RUNS,config,validate
from rollout import Lane,Request,Job,proto
from pool import Pool
from checks import checksum
from stats_two import count,paired,outcome
from duo_eval import QA,label,make_panel
from collections import Counter,defaultdict
from dataclasses import dataclass
from datetime import datetime,timezone
import hashlib
import struct
import numpy as np
import argparse

PLAN=dict(schema="duo-revisit/1",source="cold",prefix="same as registered",
          fit_first=1024,fit_n=256,selection="all 256 train attempts, use only successful teams",
          fit_root=197421,loss="mean NLL of last choice in repeated local state + 0.001 * w^2 / 2",
          base_parameter_updates=0,coefficient_initial=0.,regularizer=.001,
          feature="count of this local action previously accepted in the identical own menu on this floor",
          method="one additional shared scalar w; add w*count to action scores in the same forward",
          fit_splits=["train"],check_primary="greedy, original development 32..287 vs unmodified cold",
          check_extra="new development namespace, paired greedy at same cap; no tests or tuning",
          fresh="sts2-115-duo-a10-two-revisit-01",fresh_n=128,
          cap=2048,sampler=DESIGN["evaluation"]["sampler"])


def local_key(v):
    # These are exactly the actor's projected arrays. No original frame, episode ID,
    # global lengths, action binding, future label, hidden state or partner-private data.
    h=hashlib.sha256()
    h.update(v.n.to_bytes(4,"little"))
    h.update(v.cats.tobytes())
    h.update(v.nums.tobytes())
    return h.digest()


class Memory:
    def __init__(self):
        self.own=[{},{}]

    def lookup(self,q):
        if q.stage!=1:
            return None,np.zeros(q.view.n,np.float32)
        key=local_key(q.view)
        d=self.own[q.seat]
        if key not in d:
            d[key]=np.zeros(q.view.n,np.float32)
        return key,d[key].copy()

    def accept(self,seat,key,index):
        if key is not None:
            self.own[seat][key][index]+=1


@dataclass(slots=True)
class LocalHistory(Request):
    counts: object


class HistoryLane(Lane):
    """The parent generator remains the sole RESET / STEP / terminal implementation."""
    def play(self,job,keep=False,audit=None):
        history=Memory()
        binding=None
        def observe(frame,seat,v,b,z,stage,task):
            nonlocal binding
            binding=b
            if audit:
                audit(frame,seat,v,b,z,stage,task)

        source=super().play(job,keep=keep,audit=observe)
        x=next(source)
        while True:
            if isinstance(x,Request):
                key,c=history.lookup(x)
                z=yield LocalHistory(x.view,x.stage,x.seat,x.kind,c)
                cmd=source.send(z)
                action=struct.unpack_from("<i",cmd,len(cmd)-4)[0]
                require(binding is not None and action in binding,"step binding")
                chosen=binding.index(action)
                ack=yield cmd
                require(cmd==proto.encode_step(int(ack.step_id)-1,action),"STEP mismatch")
                try:
                    nxt=source.send(ack)  # validation by the original adapter, before memory update
                except StopIteration as end:
                    return end.value
                history.accept(x.seat,key,chosen)
                binding=None
                x=nxt
            else:
                f=yield x
                try:
                    x=source.send(f)
                except StopIteration as end:
                    return end.value


class HistoryPool(Pool):
    def __init__(self,out,workers):
        super().__init__(out,workers)
        self.hosts=[HistoryLane(h.log,h.lane) for h in self.hosts]


class HistoryPolicy:
    """Frozen Transformer with one trainable linear history input on the action output."""
    def __init__(self,base,weight):
        self.base=base
        self.weight=np.float32(weight)
        self.revisits=self.calls=self.nonzero=0
        self.jumps=0

    def __call__(self,qs):
        # Every candidate is scored, including on previously seen and forced prompts.
        scores=self.base(qs)
        result=[]
        for z,q in zip(scores,qs,strict=True):
            raw=z+self.weight*q.counts
            self.calls+=1
            self.revisits+=int(np.any(q.counts))
            self.nonzero+=int(np.any(raw!=z))
            self.jumps+=int(raw.argmax()!=z.argmax())
            result.append(raw)
        return result


def samples(trials,actor):
    """Training labels use only past accepted training actions. Apply no trajectory edits."""
    all_examples=[]
    seen_total=0
    for trial in trials:
        require(trial.row["split"]=="train" and trial.row["method"]=="sample","not training data")
        if not outcome(trial.row):
            continue
        history=Memory()
        last={}
        for s in trial.steps:
            if s.stage!=1:
                continue
            key,x=history.lookup(s)
            if x.any() and s.view.n>1:
                last[(s.seat,key)]=(s,x)
                seen_total+=1
            history.accept(s.seat,key,s.index)
        # Post-collection forward only on the frozen training examples, never an action selector.
        if last:
            refs=list(last.values())
            pred=actor([s for s,x in refs])
            for (s,x),z in zip(refs,pred,strict=True):
                all_examples.append(dict(index=trial.row["index"],seat=s.seat,kind=s.kind,
                    logits=z.tolist(),counts=x.astype(int).tolist(),chosen=s.index,
                    view=local_key(s.view).hex()))
    return all_examples,seen_total


def fit_scalar(samples,ridge=.001):
    """One-dimensional, regularized convex MLE. No imposed sign or preference."""
    require(len(samples)>0,"no revisits in training set")
    width=max(len(e["logits"]) for e in samples)
    n=len(samples)
    z=np.full((n,width),-np.inf,np.float64)
    x=np.zeros_like(z)
    pick=np.array([e["chosen"] for e in samples],np.int32)
    for i,e in enumerate(samples):
        m=len(e["logits"])
        z[i,:m]=e["logits"]
        x[i,:m]=e["counts"]
    rows=np.arange(n)
    def value(w):
        logits=z+w*x
        a=logits-logits.max(axis=1,keepdims=True)
        p=np.exp(a)
        den=p.sum(axis=1,keepdims=True)
        p/=den
        nll=float((np.log(den[:,0])-a[rows,pick]).mean())
        mean=(p*x).sum(axis=1)
        d=float((mean-x[rows,pick]).mean()+ridge*w)
        dd=float((p*(x-mean[:,None])**2).sum(axis=1).mean()+ridge)
        return dict(nll=nll,weight=float(w),loss=nll+.5*ridge*w*w,gradient=d,hessian=dd)
    curve=[value(0.)]
    for iteration in range(60):
        prev=curve[-1]
        if abs(prev["gradient"])<1.e-9:
            break
        delta=prev["gradient"]/prev["hessian"]
        for j in range(40):
            trial=value(prev["weight"]-delta*2.**(-j))
            if trial["loss"]<=prev["loss"]+1.e-14:
                curve.append(trial)
                break
        else:
            raise RuntimeError("nonconvergence")
    require(abs(curve[-1]["gradient"])<1.e-6,"not fitted")
    return curve


def fresh_set():
    return make_panel(PLAN["fresh"],1,PLAN["fresh_n"],1)


def register(root,out):
    spec,parts=validate(out)
    panel=fresh_set()
    q=set(s for arr in panel["partitions"].values() for s in arr)
    panels=[make_panel(DESIGN["namespace"],DESIGN["train"],DESIGN["dev"],DESIGN["test"])]
    for k in (1701,1702,1703):
        panels.append(load(HERE/f"runs/pilot-{k}/panel.json"))
    for p in panels:
        require(not q.intersection(s for x in p["partitions"].values() for s in x),"overlap")
    tr=load(out/"train/cold/final.json")
    require(PLAN["fit_first"]>max(load(out/"train"/k/"final.json")["model"]["episodes"]
        for k in ("cold","warm1")),"training overlap")
    root.mkdir(parents=True,exist_ok=False)
    dump(root/"registration.json",dict(plan=PLAN,timestamp=datetime.now(timezone.utc).isoformat(),
         source=tr["model_sha"],interface=spec["interface"],panel=spec["panel"],
         fresh_panel=panel["sha256"],new_dev_overlap=0))
    print("registered",digest(PLAN),panel["sha256"],flush=True)


def training_jobs(parts):
    return [Job(parts["train"][i],i,"train","sample",PLAN["fit_root"])
            for i in range(PLAN["fit_first"],PLAN["fit_first"]+PLAN["fit_n"])]


def baseline(root,out):
    reg=load(root/"registration.json")
    spec,parts=validate(out)
    path=out/"train"/PLAN["source"]/"final-ema.pt"
    require(reg["plan"]==PLAN and reg["source"]==sha(path) and reg["interface"]==spec["interface"]
            and reg["fresh_panel"]==fresh_set()["sha256"] and reg["panel"]==spec["panel"],"study drift")
    from policy import load_weights
    actor,info=load_weights(path,reg["interface"])
    return actor,info,parts


def train(out,root,workers,native):
    from policy import torch, fingerprint
    actor,meta,parts=baseline(root,out)
    trials=training_jobs(parts)
    dest=root/"fit"
    dest.mkdir(exist_ok=False)
    examples=[]
    n=0
    with checksum(native) as c, Pool(dest/"hosts",workers) as pool:
        for i in range(0,len(trials),32):
            batch,time=pool.collect(trials[i:i+32],actor,keep=True)
            cases,seen=samples(batch,actor)
            examples.extend(cases)
            n+=seen
            rows=[t.row for t in batch]
            summary=count(rows)
            dump(dest/f"batch-{i//32:02d}.json",dict(timing=time,summary=summary,rows=rows,
                                                    examples=cases,revisit_events=seen))
            print("sample",i+len(batch),"wins",summary["wins"],"examples",len(examples),flush=True)
    require(len({(e["index"],e["seat"],e["view"]) for e in examples})==len(examples),"duplicate state")
    curve=fit_scalar(examples,PLAN["regularizer"])
    require(fingerprint(actor.net)==meta["actor_sha256"],"base weights changed")
    w=float(np.float32(curve[-1]["weight"]))
    cfg=dict(schema=PLAN["schema"],source=meta,weight=w,plan=digest(PLAN),
             source_code=sha(Path(__file__)),training_examples=len(examples))
    file=dest/"actor.pt"
    torch.save(dict(**cfg,base=actor.net.state_dict(),history=torch.tensor([w])),file)
    dump(dest/"fit.json",dict(meta=cfg,checksum=c,curve=curve,examples=len(examples),eligible=n,
                              file_sha256=sha(file),by_kind=Counter(str(e["kind"]) for e in examples)))
    print("fit",len(examples),curve[0],curve[-1],flush=True)


def reload_model(root,out):
    from policy import torch,Batched,fingerprint
    _,info,parts=baseline(root,out)
    path=root/"fit/actor.pt"
    summary=load(root/"fit/fit.json")
    require(sha(path)==summary["file_sha256"],"exported model drift")
    state=torch.load(path,map_location="cpu",weights_only=True)
    base=state.pop("base")
    w=float(state.pop("history").item())
    require(state==summary["meta"] and state["source"]==info and state["plan"]==digest(PLAN)
            and state["source_code"]==sha(Path(__file__)) and w==state["weight"],"revisit version")
    policy=Batched(info["config"],base)
    require(fingerprint(policy.net)==info["actor_sha256"],"unfrozen base")
    return HistoryPolicy(policy,w),parts


def jobs(block,parts):
    if block=="qa":
        return [Job(label(QA[i]),i,"qa","greedy",PLAN["sampler"]) for i in range(48,52)]
    if block=="transfer":
        return [Job(parts["dev"][i],i,"dev","greedy",PLAN["sampler"])
                for i in range(DESIGN["preview"],DESIGN["dev"])]
    if block in ("fresh","reference"):
        return [Job(s,i,"dev","greedy",PLAN["sampler"])
                for i,s in enumerate(fresh_set()["partitions"]["dev"])]
    raise ValueError(block)


def test_memory():
    from tokens import View
    q=Request(View(np.array([[1,0,0,0,0],[4,6,1,0,0],[4,6,2,0,0]],np.int32),
                   np.zeros((3,32),np.float32),np.zeros(24,np.float32),2),1,0,1)
    h=Memory()
    key,x=h.lookup(q)
    require(x.tolist()==[0.,0.],"empty history")
    h.accept(0,key,0)
    require(h.lookup(q)[1].tolist()==[1.,0.],"memory update")
    q.seat=1
    require(not h.lookup(q)[1].any(),"seat separation")
    h.accept(1,key,1)
    require(h.lookup(q)[1].tolist()==[0.,1.] and not Memory().lookup(q)[1].any(),"new episode")
    q.stage=2
    require(h.lookup(q)[0] is None and not h.lookup(q)[1].any(),"no combat change")
    for chosen,sign in [(0,1),(1,-1)]:
        data=[dict(counts=[1,0],logits=[0.,0.],chosen=chosen) for _ in range(8)]
        require(sign*fit_scalar(data)[-1]["weight"]>0,"parameter sign was constrained")


def control(out,root,workers,native):
    actor,parts=reload_model(root,out)
    test_memory()
    batch=jobs("qa",parts)
    base=root/"qa"
    base.mkdir(exist_ok=False)
    results={}
    with checksum(native) as c:
        for mode,P,agent in (("reference",Pool,actor.base),("zero",HistoryPool,HistoryPolicy(actor.base,0.)),
                            ("fitted",HistoryPool,actor)):
            with P(base/mode,workers) as p:
                trials,t=p.collect(batch,agent)
                rows=[x.row for x in trials]
                results[mode]=dict(traces=[r["trace"] for r in rows],first=[r["first"] for r in rows],
                    scores=count(rows),revisits=getattr(agent,"revisits",0),flips=getattr(agent,"jumps",0),
                    events=t["events"])
                print(mode,results[mode]["scores"]["wins"],results[mode]["scores"]["capped"],
                      results[mode]["revisits"],flush=True)
    require(results["reference"]["traces"]==results["zero"]["traces"] and
            results["zero"]["first"]==results["fitted"]["first"],"history isolation")
    dump(base/"qa.json",dict(variant=results,seat_and_reset=True,sign_unconstrained=True,
                             native=c,zero_identical=True))


def evaluate(block,out,root,workers,native):
    actor,parts=reload_model(root,out)
    require(load(root/"qa/qa.json")["zero_identical"],"QA required")
    queue=jobs(block,parts)
    dest=root/block
    dest.mkdir(parents=True,exist_ok=True)
    sessions=sorted(dest.glob("session-*"))
    todo=[]
    for i in range(0,len(queue),16):
        name=dest/f"batch-{i//16:02d}.json"
        if not name.exists():
            todo.append((queue[i:i+16],name))
    if not todo:
        print("already finished",block)
        return
    for s in sessions:
        require((s/"counters.json").is_file(),"inspect interrupted session")
    PoolClass=Pool if block=="reference" else HistoryPool
    agent=actor.base if block=="reference" else actor
    with checksum(native) as transport, PoolClass(dest/f"session-{len(sessions):02d}",workers) as p:
        for batch,path in todo:
            old=(actor.revisits,actor.jumps,actor.calls)
            trials,t=p.collect(batch,agent)
            rows=[v.row for v in trials]
            visits,flips,calls=(actor.revisits-old[0],actor.jumps-old[1],actor.calls-old[2])
            require(block=="reference" or calls==t["events"],"forward accounting")
            stats=count(rows)
            dump(path,dict(panel=block,session=len(sessions),timing=t,summary=stats,revisited=visits,
                            changed_argmax=flips,calls=calls,rows=rows,
                            model=digest(PLAN) if block=="reference" else sha(root/"fit/actor.pt")))
            print(block,batch[-1].index+1,stats["wins"],"/",len(rows),"cap",stats["capped"],
                  "changes",flips,"fps",round(t["events_s"],1),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("block",choices=["register","fit","qa","transfer","fresh","reference"])
    p.add_argument("--out",default=RUNS,type=Path)
    p.add_argument("--native",type=Path)
    p.add_argument("-w","--workers",type=int,default=2)
    a=p.parse_args()
    root=a.out/"revisit"
    if a.block=="register":
        register(root,a.out)
        return
    from policy import runtime
    runtime()
    if a.block=="fit":
        train(a.out,root,a.workers,a.native)
    elif a.block=="qa":
        control(a.out,root,a.workers,a.native)
    else:
        evaluate(a.block,a.out,root,a.workers,a.native)


if __name__=="__main__":
    main()

