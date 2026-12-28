"""Run the supplementary repeated-picker correction in a fresh namespace."""
from exit_fit import (CFG,ARM_NAMES,Extra,register,calibrate,validate,new_panel,OUT,Path,
                      REPS,require,dump,load,sha,digest,Counter,datetime,timezone)
from base import PLAN,validated
from assign import check_row,first_divergence,same_prefix
from audit import timing,session
from audit_two import reconcile
from stats_two import count
from records import read_rows
from effects import cluster,contrast,score
import argparse
import time


def replay_check(a,b,w):
    n = 0
    for x,y in zip(a,b,strict=True):
        same_prefix(x,y)
        f = first_divergence(x,y)
        if f is None:
            continue
        require(w!=0 and f==1,"changed outside calibrated picker")
        i = next(j for j,(m,p) in enumerate(zip(x["menu"],y["menu"])) if m!=p)
        old = next(t for t in x["repeats"] if t[0]==i)
        new = next(t for t in y["repeats"] if t[0]==i)
        require(old[1]==new[1] and old[1]>0 and (new[2]-old[2])*w>0,
                "first change inconsistent with signed correction")
        n+=1
    return n


def repeat_count(r):
    ids = {t[0] for t in r["targets"] if t[1]==1}
    return sum(t[0] in ids for t in r["repeats"])


def record_key(out,arm,rep):
    return out/"exit"/f"{arm}-{rep}"


def checked_fit(out,arm,rep,ema,interface):
    d = record_key(out,arm,rep)/"fit"
    doc = load(d/"done.json")
    require(doc["interface"]==interface and doc["arm"]==arm and doc["rep"]==rep and
            doc["ema"]==ema and doc["train_sha256"]==sha(d/"train.json"),"calibration fit drift")
    obj = load(d/"train.json")
    require(calibrate(obj["rows"],obj["observations"])==doc["fit"],"calibration value drift")
    return doc["fit"]


def execute(out,workers,native):
    from residual import runtime,frozen,read_ema,fixed,fingerprint,Policy
    from experiment import path,Meter,collect
    from streams import Hosts,Task
    from checks import checksum
    from revisit import local_key
    interface,_ = validated(out)
    key = validate(out)
    parts = new_panel()["partitions"]
    runtime()
    prior = frozen()
    with checksum(native) as ck:
        # Complete and persist all fits before opening the fresh dev games.
        for phase in ("fit","baseline","adjusted"):
            for arm in ARM_NAMES:
                for rep in REPS:
                    d = record_key(out,arm,rep)/phase
                    if (d/"done.json").exists():
                        continue
                    loc = path(out,arm,rep)
                    model = loc/"final-ema.pt"
                    require(sha(model)==load(loc/"final.json")["ema"]["sha256"],"wrong checkpoint")
                    head = read_ema(model,interface,arm,rep)
                    ema = fingerprint(head)
                    actor = Policy(prior,head,"full")
                    fitted = phase=="fit"
                    split = "train" if fitted else "dev"
                    length = CFG["train_n"] if fitted else CFG["dev_n"]
                    start = length*REPS.index(rep) if fitted else 0
                    w = 0.
                    if not fitted:
                        fit = checked_fit(out,arm,rep,ema,key)
                        if phase=="adjusted":
                            w = fit["delta"]
                            actor = Extra(actor,w)
                    tasks = [Task(parts[split][i],i,split,"greedy",CFG["sampler"])
                             for i in range(start,start+length)]
                    observed = [[] for _ in tasks]
                    seen = Counter()
                    def note(frame,seat,v,bind,z,stage,job,q,choices):
                        if stage!=1:
                            return
                        i = seen[job.index]
                        seen[job.index]+=1
                        if q.family==1:
                            observed[job.index-start].append(dict(i=i,key=local_key(v).hex(),
                               z=z.tolist(),counts=q.hist[:,0].astype(int).tolist()))
                    tic = time.perf_counter()
                    print("START",phase,arm,rep,flush=True)
                    with Hosts(d/"hosts",workers) as pool, Meter(pool) as meter:
                        if fitted:
                            games,speed = pool.collect(tasks,actor,audit=note)
                        else:
                            games,speed = collect(pool,tasks,actor)
                    fixed(prior)
                    rows = [g.row for g in games]
                    require(actor.calls==speed["events"],"wrong number of decisions")
                    doc = dict(arm=arm,rep=rep,ema=ema,prior=fingerprint(prior.net),phase=phase,
                               interface=key,telemetry=meter.summary(),checksum=ck,timing=speed,
                               counters=reconcile(d/"hosts",rows),summary=count(rows),
                               utc=datetime.now(timezone.utc).isoformat(),wall_s=time.perf_counter()-tic)
                    if fitted:
                        require(all(len(r["menu"])==seen[r["index"]] for r in rows),"incomplete history")
                        doc["fit"] = calibrate(rows,observed)
                        dump(d/"train.json",dict(rows=rows,observations=observed))
                        doc["train_sha256"] = sha(d/"train.json")
                    else:
                        doc["delta"]=w
                        dump(d/"rows.json",rows)
                        doc["rows_sha256"]=sha(d/"rows.json")
                        if phase=="adjusted":
                            doc["changed"]=replay_check(read_rows(d.parent/"baseline/rows.json"),rows,w)
                    dump(d/"done.json",doc)
                    print("DONE",phase,arm,rep,doc.get("fit",{}),doc["summary"]["wins"],
                          "repeated offers",sum(map(repeat_count,rows)),flush=True)


def summarize(out,dest=None):
    interface,_ = validated(out,live=False)
    key = validate(out)
    parts = new_panel()["partitions"]
    counters = Counter()
    summary = {}
    for arm in ARM_NAMES:
        replicas,groups = [],[]
        for rep in REPS:
            root = record_key(out,arm,rep)
            src = out/"train"/f"{arm}-{rep}/final.json"
            model = load(src)
            require(model["interface"]==interface,"experiment drift")
            ema = model["ema"]["fingerprint"]
            fit = checked_fit(out,arm,rep,ema,key)
            for phase in ("fit","baseline","adjusted"):
                d = root/phase
                doc = load(d/"done.json")
                require(doc["arm"]==arm and doc["rep"]==rep and doc["interface"]==key and
                        doc["ema"]==ema and doc["prior"]==PLAN["prior_actor"] and doc["phase"]==phase,
                        "session drift")
                fit_phase = phase=="fit"
                if fit_phase:
                    rows = load(d/"train.json")["rows"]
                else:
                    rows = read_rows(d/"rows.json")
                    require(doc["rows_sha256"]==sha(d/"rows.json") and
                            doc["delta"]==(0 if phase=="baseline" else fit["delta"]),"probe identity")
                mode = "train" if fit_phase else "dev"
                n = CFG["train_n"] if fit_phase else CFG["dev_n"]
                start = REPS.index(rep)*n if fit_phase else 0
                for i,r in enumerate(rows,start):
                    check_row(r)
                    require(r["index"]==i and r["split"]==mode and r["seed"]==parts[mode][i] and
                            r["cell"]==0 and r["method"]=="greedy","wrong supplementary panel")
                require(len(rows)==n and digest(doc["summary"])==digest(count(rows)),"count drift")
                timing(doc["timing"],rows)
                counters.update(session(d,doc,rows,key))
                if phase=="baseline":
                    left = rows
                if phase=="adjusted":
                    changed = replay_check(left,rows,fit["delta"])
                    require(doc["changed"]==changed,"first change drift")
                    groups.append((rep,left,rows))
                    replicas.append(dict(rep=rep,fit=fit,base=score(left),adjusted=score(rows),
                                         changed=changed,prior_repeat=sum(map(repeat_count,left)),
                                         new_repeat=sum(map(repeat_count,rows))))
        diff,_ = contrast(groups,"pick")
        repeat = cluster([[repeat_count(y)-repeat_count(x) for x,y in zip(a,b)] for r,a,b in groups])
        summary[arm]=dict(runs=replicas,win=diff,repeat=repeat)
    data = dict(interface=key,native=dict(counters),arms=summary,config=CFG)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"exit.json",data)
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run","audit"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--native",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    p.add_argument("--dest",type=Path)
    a = p.parse_args()
    if a.action=="register":
        register(a.out)
    elif a.action=="run":
        execute(a.out,a.workers,a.native)
    else:
        s = summarize(a.out,a.dest)
        print("Audited",s["native"])
        for k,v in s["arms"].items():
            print(k,v["repeat"],v["win"]["delta"])
