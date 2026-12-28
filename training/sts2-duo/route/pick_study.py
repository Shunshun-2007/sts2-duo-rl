"""Compare same-seed and independent baseline estimators without changing combat or route choice."""
from pick_report import (verify_train, weights, locked, model_id, verified_rows, build as report, verify)
from pick_plan import *
from pick_model import Dispatch, Delta, Fit, Shared, runtime, prior, sealed, torch, np, fingerprint
from trainer_duo import load_actor
from venue import Arenas, RunJob
from checks import checksum
from shared_duo import project
from time import perf_counter
import uuid
import argparse


def new_block(folder, start):
    d = folder/f"batch-{start:03}-{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True)
    return d


def files(d):
    return {f.relative_to(d).as_posix():sha(f) for f in d.rglob("*") if f.is_file()}


def collect(env, parent, delta, split, indices, rep=0, epoch=0):
    training = split in ("train","qa")
    panel = QA_SEEDS if split in ("qa","qa-reference") else partition()["partitions"][split]
    jobs = [RunJob(panel[i],i,"qa" if split=="qa-reference" else split,
                   "sample" if training else "greedy",STUDY["root"],rep,l,epoch)
            for i in indices for l in range(STUDY["lanes"] if training else 1)]
    pi = Dispatch(parent,delta.eval(),training)
    start = parent.calls
    # Use one observation per network call, including the within-seed training rollouts.
    def alone(qs):
        return [pi([q])[0] for q in qs]
    games,speed = env.collect(jobs,alone,keep=False,audit=pi.audit)
    rows = [t.row for t in games]
    require(not any(t.steps for t in games) and speed["events"]==parent.calls-start==
            sum(r["steps"] for r in rows),"decision accounting")
    batch = pi.finish(rows)
    if split!="qa-reference":
        validate(rows,split,rep,epoch,indices)
    return rows, batch, speed, pi.margin


def train(out,pi,identity,build,method,rep,workers,until):
    key = f"{method}-{rep}"
    require(key in NAMES and 0<until<=STUDY["epochs"] and until%STUDY["block"]==0, "training plan")
    root = out/"train"/key
    root.mkdir(exist_ok=True,parents=True)
    if (root/"final.json").exists():
        print("Complete",key,verify_train(out,key,identity)[0]["actor"]["model"],flush=True)
        return
    tr = Fit(method)
    origin = fingerprint(pi.net)
    marks = []
    for start in range(0,until,STUDY["block"]):
        initial = fingerprint(tr.net)
        mark = root/f"done-{start:03}.json"
        if mark.exists():
            old = load(mark)
            require(old["key"]==key and old["identity"]==identity and old["initial"]==initial, "wrong model chain")
            d = agreement(root,old)
            tr.restore(d/"resume.pt",identity)
            require(tr.epoch==start+STUDY["block"] and fingerprint(tr.net)==old["current"] and
                    fingerprint(tr.ema)==old["ema"], "bad resume")
            marks.append(old)
            continue
        t = perf_counter()
        d = new_block(root,start)
        records = []
        with Arenas(d/"native",workers,project,"Standard") as env:
            for e in range(start,start+STUDY["block"]):
                rows,batch,speed,margins = collect(env,pi,tr.net,"train",ids(rep,e),rep,e)
                info = tr.learn(rows,batch)
                b = brief(rows)
                info.update(batch=b, calls=speed["events"], rates=speed, mean_gap=mean(margins) if margins else None)
                write_rows(d/f"{e:03}.jsonl.gz",rows)
                dump(d/f"{e:03}.json",info)
                records.extend(rows)
                print(now()[11:19],key,tr.epoch,"choices",info["eligible"],"vary",info["varying"],
                      "four",b["four"],"A2",b["act2"],"floor",round(b["mean_floor"],2),
                      "rate",round(speed["events_s"]),"kl",round(info["kl"],5),flush=True)
        verify_native(d,records,env.summaries)
        sealed(pi.old)
        require(fingerprint(pi.net)==origin and not torch.cuda.is_initialized(),"parent drift or CUDA")
        tr.save(d/"resume.pt",identity)
        doc = dict(key=key,identity=identity,initial=initial,current=fingerprint(tr.net),ema=fingerprint(tr.ema),
                   dir=d.name,files=files(d),native=env.summaries,workers=workers,
                   dist=build["dist"],seconds=perf_counter()-t)
        atomic(mark,doc)
        marks.append(doc)
    if until==STUDY["epochs"]:
        blob = tr.ema.pack()
        Delta.load(blob)
        atomic(root/"final.json",dict(identity=identity,key=key,actor=blob,evidence=digest(marks)))
        _,steps = verify_train(out,key,identity)
        print("Completed",key,sum(t["teams"] for t in steps),"teams",blob["model"],flush=True)


def evaluate(out,pi,identity,key,split,workers):
    require(key in keys(split), "evaluation schedule")
    lock = locked(out,identity) if split=="test" else None
    delta = Delta() if key==BASELINE else Delta.load(weights(out,key,identity))
    model = model_id(out,key,identity)
    root = out/"eval"/split/key
    initial = fingerprint(pi.net)
    for start in range(0,STUDY[split],32):
        mark = root/f"done-{start:03}.json"
        if mark.exists():
            doc = load(mark)
            require(doc["identity"]==identity and doc["model"]==model and doc["lock"]==lock, "stale batch")
            agreement(root,doc)
            continue
        d = new_block(root,start)
        with Arenas(d/"native",workers,project,"Standard") as env:
            rows,_,speed,_ = collect(env,pi,delta,split,range(start,start+32))
        verify_native(d,rows,env.summaries)
        write_rows(d/"traces.jsonl.gz",rows)
        atomic(mark,dict(identity=identity,key=key,split=split,lock=lock,model=model,speed=speed,
                         calls=speed["events"],dir=d.name,files=files(d),native=env.summaries))
        print(now()[11:19],key,split,start+32,brief(rows),flush=True)
    require(fingerprint(pi.net)==initial, "parent updated")
    sealed(pi.old)
    scores = verified_rows(out,key,split,identity)
    print("PASS",key,split,len(scores),"games",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd",choices=("register","qa","train","dev","lock","test","report","verify","reproduce"))
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--reps",type=int,nargs="+",choices=STREAMS,default=[STREAMS[0]])
    parser.add_argument("--arms",nargs="+",choices=METHODS,default=list(METHODS))
    parser.add_argument("--until",type=int,default=STUDY["epochs"])
    parser.add_argument("--workers",type=int,choices=range(1,9),default=2)
    parser.add_argument("--split",choices=["dev","test"],default="dev")
    parser.add_argument("--models",nargs="+",choices=NAMES)
    a = parser.parse_args()
    if a.cmd=="verify":
        verify(a.result)
        return
    runtime()
    plan,build = design(a.parent.resolve())
    if a.cmd=="qa":
        from pick_test import validate_qa
        with checksum(a.native):
            validate_qa(a,plan)
        return
    out = a.out.resolve()
    if a.cmd=="reproduce":
        # Keep imports out of the training tree. Only accept finite numeric JSON and compare fixed dev scores.
        require(not out.exists(), "choose a fresh diagnostic folder")
        verify(a.result)
        data = load(a.result/"evidence.json")
        require(data["identity"]==digest(plan) and data["split"]=="dev", "unrecognized dev scores")
        require(a.models and all(k in keys("dev") for k in a.models), "select a dev model")
        out.mkdir(parents=True)
        for k in a.models:
            if k==BASELINE:
                continue
            doc = data["deltas"][k]
            Delta.load(doc["actor"])
            folder = out/"train"/k
            folder.mkdir(parents=True)
            atomic(folder/"final.json",doc)
        atomic(out/"imported.json",dict(identity=digest(plan),source=sha(a.result/"evidence.json")))
    elif (out/"imported.json").exists():
        raise RuntimeError("independent reproduction only, cannot resume or score imports as new models")
    identity = register(out,plan)
    if a.cmd=="register":
        print("Registered",identity)
        return
    if a.cmd=="report":
        report(out,identity,a.split,a.result)
        return
    if a.cmd=="lock":
        for k in keys("test")[1:]:
            doc,_ = verify_train(out,k,identity)
            Delta.load(doc["actor"])
        print("Locked",locked(out,identity,True))
        return
    old = prior()
    net,_ = load_actor(a.parent/"train"/BASELINE/"final-ema.pt",plan["campaign"],old,plan["parent"])
    pi = Shared(old,net)
    with checksum(a.native):
        if a.cmd=="train":
            for rep in a.reps:
                for method in a.arms:
                    train(out,pi,identity,build,method,rep,a.workers,a.until)
        else:
            split = "dev" if a.cmd=="reproduce" else a.cmd
            for key in a.models or keys(split):
                evaluate(out,pi,identity,key,split,a.workers)
                if a.cmd=="reproduce":
                    require(verified_rows(out,key,split,identity)==data["scores"][key], "local traces differ")
                    print("PASS against published dev",key,flush=True)


if __name__=="__main__":
    main()
