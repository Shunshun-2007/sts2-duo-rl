"""Local, CPU-only training and evaluation of the predeclared experiment."""
from base import (PLAN,ARMS,REPS,FAMILIES,S,E,K,GB,OUT,Path,require,dump,load,
                  digest,sha,validated,cases)
from residual import (runtime,torch,frozen,fixed,Policy,save_ema,read_ema,fingerprint)
from streams import Task,Hosts
from assign import Learner,same_prefix,first_divergence,check_row
from stats_two import count
from audit_two import reconcile
from checks import checksum
from resources import sample,gpu,psutil
import time
import argparse
import threading
import numpy as np
from datetime import datetime,timezone


def now():
    return datetime.now(timezone.utc).isoformat()


class Meter:
    """Peak aggregate RSS is the sum of resident sets (shared pages may repeat)."""
    def __init__(self,pool):
        self.hosts = [psutil.Process(h.child.pid) for h in pool.hosts]
        self.proc = psutil.Process()
        self.handle = gpu()
        self.stop = threading.Event()
        self.samples = []

    def take(self):
        x = sample(self.handle,self.proc)
        x["hosts_rss"] = round(sum(h.memory_info().rss for h in self.hosts)/2**20,2)
        x["aggregate_rss"] = round(x["hosts_rss"]+x["python_rss"],2)
        self.samples.append(x)
        return x

    def __enter__(self):
        def loop():
            while not self.stop.wait(2):
                self.take()
        self.thread = threading.Thread(target=loop,daemon=True)
        self.take()
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.take()

    def summary(self):
        measures = {}
        for k in self.samples[0]:
            if k!="t":
                vals = [s[k] for s in self.samples if k in s]
                measures[k] = [min(vals),max(vals)]
        return dict(samples=len(self.samples),range=measures,device="cpu",
                    torch=str(torch.__version__),numpy=np.__version__,
                    initialized_cuda=torch.cuda.is_initialized())


def jobs(split,seeds,start,stop,method="sample"):
    cells = K if split=="train" else 1
    require(split in ("train","dev") and start>=0 and start<stop<=len(seeds),"panel range")
    root = S["sampler"] if split=="train" else E["sampler"]
    return [Task(seeds[i],i,split,method,root,c) for i in range(start,stop) for c in range(cells)]


def mode(arm):
    return "full" if ARMS[arm]["history"] else "none"


def path(root,arm,rep):
    return root/"train"/f"{arm}-{rep}"


def checkpoint(out,trainer,interface):
    tmp = out/"resume.partial"
    torch.save(dict(interface=interface,actor=fingerprint(trainer.net),
                    moving=fingerprint(trainer.ema),state=trainer.checkpoint()),tmp)
    tmp.replace(out/"resume.pt")


def restore(out,tr,interface):
    c = torch.load(out/"resume.pt",map_location="cpu",weights_only=True)
    require(c["interface"]==interface,"resume interface")
    tr.restore(c["state"])
    prev = load(out/f"epoch-{tr.epochs:02}.json")["update"]
    require(c["actor"]==fingerprint(tr.net)==prev["after"] and
            c["moving"]==fingerprint(tr.ema)==prev["ema"] and
            tr.counters()==prev["totals"],"resume drift")


def compare_train(root,arm,rep,epoch,rows):
    # If a matched arm has already run, check the entire first battle again.
    # This is a guard only. Never compare rewards to choose a policy.
    for other in ARMS:
        if other==arm:
            continue
        file = path(root,other,rep)/f"epoch-{epoch:02}.json"
        if file.is_file():
            ref = load(file)["rows"]
            for a,b in zip(rows,ref,strict=True):
                require(a["cell"]==b["cell"],"unmatched cells")
                same_prefix(a,b)
                if epoch==1 and mode(arm)==mode(other):
                    require(a["trace"]==b["trace"],"initial treatment mismatch")


def collect(pool,req,pi,keep=False):
    old = pi.calls
    trials,timing = pool.collect(req,pi,keep=keep)
    require(timing["events"]==pi.calls-old,"duplicate actor call")
    for t,r in zip(trials,req,strict=True):
        x = t.row
        require(all(getattr(r,k)==x[k] for k in ("method","seed","index","split","cell")),
                "wrong task executed")
        check_row(x)
    return trials,timing


def train(root,arm,rep,stop,prior,interface,panels,workers,ck):
    out = path(root,arm,rep)
    tr = Learner(arm,rep)
    if out.exists():
        if (out/"final.json").exists():
            f = load(out/"final.json")
            require(f["interface"]==interface and f["ema"]["sha256"]==sha(out/"final-ema.pt"),
                    "completed run drift")
            print("complete",arm,rep,flush=True)
            return
        for folder in sorted(out.glob("session-*")):
            require((folder/"done.json").is_file(),"incomplete session retained for inspection")
        restore(out,tr,interface)
    else:
        out.mkdir(parents=True)
        dump(out/"start.json",dict(arm=arm,rep=rep,interface=interface,utc=now(),
             prior=fingerprint(prior.net),init=fingerprint(tr.net),
             trainable=sum(p.numel() for p in tr.net.parameters()),
             frozen=sum(p.numel() for p in prior.net.parameters())))
    require(tr.epochs<stop<=S["epochs"],"stop must exceed last completed epoch")
    base = REPS.index(rep)*GB
    session = out/f"session-{tr.epochs:02}"
    collected = []
    tic = time.perf_counter()
    with Hosts(session/"hosts",workers) as pool, Meter(pool) as meter:
        def preview():
            pi = Policy(prior,tr.ema,mode(arm))
            req = jobs("dev",panels["dev"],0,PLAN["preview"],"greedy")
            test,speed = collect(pool,req,pi)
            rows = [t.row for t in test]
            collected.extend(rows)
            c = count(rows)
            dump(out/f"preview-{tr.epochs:02}.json",dict(epoch=tr.epochs,session=session.name,
                 ema=fingerprint(tr.ema),timing=speed,summary=c,rows=rows))
            print(arm,rep,"preview",tr.epochs,c["wins"],"/",len(rows),"cap",c["capped"],flush=True)

        if tr.epochs==0:
            preview()
        for e in range(tr.epochs+1,stop+1):
            start = time.perf_counter()
            j = base+(e-1)*S["groups"]
            req = jobs("train",panels["train"],j,j+S["groups"])
            pi = Policy(prior,tr.net,mode(arm))
            trials,speed = collect(pool,req,pi,True)
            rows = [t.row for t in trials]
            collected.extend(rows)
            compare_train(root,arm,rep,e,rows)
            step_start = time.perf_counter()
            update = tr.update(trials)
            step_s = time.perf_counter()-step_start
            fixed(prior)
            wall = time.perf_counter()-start
            cw = sum(r["wins"]==2 for r in rows)
            summary = update["credit"]
            dump(out/f"epoch-{e:02}.json",dict(epoch=e,session=session.name,arm=arm,rep=rep,
                 prior=fingerprint(prior.net),update=update,timing=speed,wins=cw,rows=rows,
                 loop_s=wall,optimizer_s=step_s,utc=now()))
            checkpoint(out,tr,interface)
            mem = meter.samples[-1]
            print(arm,rep,e,"Y",cw,"/",len(rows),"events/s",round(speed["events_s"],1),
                  "targets",speed["targets"],"discordant",summary["discordant"],
                  "mixed",summary["mixed"],"commit free",mem["commit_free"],flush=True)
            if e%S["preview_every"]==0:
                preview()
            if mem["commit_free"]<600 and e<stop:
                print("Pausing at checkpoint. System commit headroom below 600 MiB.",flush=True)
                break
    fixed(prior)
    dump(session/"done.json",dict(interface=interface,start_epoch=int(session.name[-2:]),
         end_epoch=tr.epochs,wall_s=time.perf_counter()-tic,utc=now(),telemetry=meter.summary(),
         checksum=ck,counters=reconcile(session/"hosts",collected)))
    require(tr.epochs==stop,"paused at the last complete update, use train to resume")
    if tr.epochs==S["epochs"]:
        meta = dict(arm=arm,rep=rep,epoch=tr.epochs,prior=PLAN["prior_actor"],interface=interface)
        ema = save_ema(out/"final-ema.pt",tr.ema,meta)
        loaded = read_ema(out/"final-ema.pt",interface,arm,rep)
        require(fingerprint(loaded)==fingerprint(tr.ema),"EMA reload")
        dump(out/"final.json",dict(**meta,ema=ema,totals=tr.counters(),resume=sha(out/"resume.pt"),
                                   utc=now(),actor=fingerprint(tr.net)))
        print("FINISHED",arm,rep,tr.counters(),flush=True)


def deployment(root,case,prior,interface):
    name,arm,rep,variant = case
    if arm is None:
        return Policy(prior,None,variant),None
    src = path(root,arm,rep)
    model = src/"final-ema.pt"
    q = load(src/"final.json")
    require(q["ema"]["sha256"]==sha(model),"deployment checkpoint drift")
    head = read_ema(model,interface,arm,rep)
    return Policy(prior,head,variant),fingerprint(head)


def evaluate(root,case,method,prior,interface,panels,workers,ck):
    name,arm,rep,variant = case
    out = root/"eval"/method/name
    result = out/"done.json"
    if result.is_file():
        doc = load(result)
        require(doc["interface"]==interface and doc["rows_sha256"]==sha(out/"rows.json"),
                "existing eval drift")
        return
    pi,weight = deployment(root,case,prior,interface)
    req = jobs("dev",panels["dev"],PLAN["preview"],PLAN["dev"],method)
    traces = []
    ticks = []
    tic = time.perf_counter()
    print("START eval",method,name,now(),flush=True)
    with Hosts(out/"hosts",workers) as pool, Meter(pool) as meter:
        for offset in range(0,len(req),32):
            trials,timing = collect(pool,req[offset:offset+32],pi)
            traces.extend(t.row for t in trials)
            ticks.append(timing)
            print(method,name,len(traces),"events/s",round(timing["events_s"],1),
                  "commit free",meter.samples[-1]["commit_free"],flush=True)
    fixed(prior)
    elapsed = time.perf_counter()-tic
    ref = root/"eval"/method/"frozen_0/rows.json"
    if name!="frozen_0" and ref.is_file():
        for a,b in zip(load(ref),traces,strict=True):
            same_prefix(a,b)
            first_divergence(a,b)
    c = count(traces)
    dump(out/"rows.json",traces)
    doc = dict(name=name,arm=arm,rep=rep,variant=variant,method=method,
               interface=interface,ema=weight,prior=fingerprint(prior.net),
               utc=now(),wall_s=elapsed,timings=ticks,summary=c,rows_sha256=sha(out/"rows.json"),
               checksum=ck,telemetry=meter.summary(),counters=reconcile(out/"hosts",traces))
    dump(result,doc)
    print("EVAL",method,name,c["wins"],"/",c["teams"],"caps",c["capped"],
          "picks",sum(c["decisions"]["picks"]),"forks",sum(c["decisions"]["forks"]),flush=True)


def main(a):
    interface,panels = validated(a.out)
    runtime()
    prior = frozen()
    require(not torch.cuda.is_initialized() and torch.is_grad_enabled(),"CPU training")
    print("START",now(),interface,str(torch.__version__),np.__version__,"workers",a.workers,flush=True)
    with checksum(a.native) as ck:
        for r in REPS:
            if a.rep and r!=a.rep:
                continue
            if a.action in ("train","all"):
                for arm in ARMS:
                    if a.arm and arm!=a.arm:
                        continue
                    train(a.out,arm,r,a.until,prior,interface,panels,a.workers,ck)
        if a.action in ("eval","all"):
            for method in E["modes"]:
                if a.method and a.method!=method:
                    continue
                for case in cases():
                    if a.case and case[0] not in a.case:
                        continue
                    if a.rep and case[2] not in (a.rep,None):
                        continue
                    if a.arm and case[1] not in (a.arm,None):
                        continue
                    evaluate(a.out,case,method,prior,interface,panels,a.workers,ck)
    fixed(prior)
    print("DONE",now(),flush=True)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action",choices=("train","eval","all"))
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--workers",type=int,choices=range(1,9),default=4)
    arg.add_argument("--native",type=Path)
    arg.add_argument("--arm",choices=ARMS)
    arg.add_argument("--rep",type=int,choices=REPS)
    arg.add_argument("--until",type=int,default=S["epochs"],choices=range(1,S["epochs"]+1))
    arg.add_argument("--case",action="append",choices=[c[0] for c in cases()])
    arg.add_argument("--method",choices=E["modes"])
    args = arg.parse_args()
    if (args.action!="train" and args.until!=S["epochs"]) or (args.action!="eval" and args.case):
        arg.error("use --until with train or --case with eval")
    main(args)
