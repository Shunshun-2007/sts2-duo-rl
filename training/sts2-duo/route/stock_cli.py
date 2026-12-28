"""Local study commands: train, audit, lock, dev, test. Results live outside the code tree."""
from stock_spec import *
from stock_scoring import inspect,verify_eval,contrast,agreement,verify_native
from stock_actor import *
from stock_train import Ledger,Trainer
from stock_exchange import exchange,local_or_peer
from trainer_duo import load_actor
from platform_duo import brief,read_rows,write_rows
from checks import checksum
from experiment import Meter
from analyze import check
from venue import RunJob,Arenas
from time import perf_counter
import argparse,uuid,tempfile


def actor(parent,d,old):
    net,_=load_actor(parent/"train"/PARENT/"final-ema.pt",d["campaign"],old,d["parent"])
    return Shared(old,net)


def files(block):
    return {f.relative_to(block).as_posix():sha(f) for f in block.rglob("*") if f.is_file()}


def run(out,pi,identity,build,arm,rep,workers,until):
    name=f"{arm}-{rep}"
    require(name in KEYS and rep in RUNS and 0<until<=SPEC["epochs"] and until%SPEC["block"]==0,"training plan")
    folder=out/"train"/name
    folder.mkdir(exist_ok=True,parents=True)
    require(not (folder/"received.json").exists(),"cannot continue training from an inference-only import")
    tr=Trainer(rep,arm,identity)
    prior_hash=fingerprint(pi.net)
    committed=[]
    if (folder/"final.json").exists():
        print("Already trained",inspect(out,name,identity)["ema"])
        return
    for start in range(0,until,SPEC["block"]):
        mark=folder/f"done-{start:03}.json"
        init=fingerprint(tr.net)
        if mark.exists():
            d=load(mark)
            require(d["identity"]==identity and d["key"]==name and d["initial"]==init,"resume conflict")
            block=agreement(folder,d)
            tr.resume(block/"resume.pt")
            require(tr.epoch==start+SPEC["block"] and d["current"]==fingerprint(tr.net)
                    and d["ema"]==fingerprint(tr.ema),"restore mismatch")
            committed.append(d)
            continue
        begin=perf_counter()
        block=folder/f"batch-{start:03}-{uuid.uuid4().hex[:10]}"
        block.mkdir()
        records=[]
        with Arenas(block/"native",workers,perceive,"Standard") as env, Meter(env) as meter:
            for e in range(start,start+SPEC["block"]):
                require(tr.epoch==e,"version")
                jobs=[RunJob(seeds()["partitions"]["train"][i],i,"train","sample",SPEC["root"],rep,0,e)
                      for i in assignments(rep,e)]
                audit=Ledger()
                policy=Policy(pi,tr.net.eval())
                before=pi.calls
                games,speed=env.collect(jobs,policy,keep=True,audit=audit)
                games.sort(key=lambda t:t.row["index"])
                audit.attach(games)
                rows=[t.row for t in games]
                require(pi.calls-before==policy.calls==speed["events"]==sum(r["steps"] for r in rows),"calls")
                for r in rows:
                    check(r)
                t=tr.learn(games)
                t.update(rates=speed,batch=brief(rows),ledger=dict(audit.events))
                write_rows(block/f"{e:03}.jsonl.gz",rows)
                dump(block/f"{e:03}.json",t)
                records.extend(rows)
                v=t["batch"]
                print(now()[11:19],name,tr.epoch,"floor",round(v["mean_floor"],2),"four",v["four"],"act2",v["act2"],
                      "use",t["ledger"].get("removed_use",0),"discard",t["ledger"].get("menu_discard",0),
                      "valid",t["valid"],"rate",round(speed["events_s"]),"KL",round(t["kl"],5),flush=True)
                del games
        verify_native(block,records,env.summaries)
        sealed(pi.old)
        require(fingerprint(pi.net)==prior_hash and not torch.cuda.is_initialized(),"parent moved or unexpected CUDA")
        tr.save(block/"resume.pt")
        d=dict(key=name,identity=identity,initial=init,current=fingerprint(tr.net),ema=fingerprint(tr.ema),
               dir=block.name,files=files(block),native=env.summaries,workers=workers,hardware=meter.summary(),
               dist=build["dist"],seconds=perf_counter()-begin)
        atomic(mark,d)
        committed.append(d)
    if until==SPEC["epochs"]:
        code=encode(tr.ema)
        decode(code)
        atomic(folder/"final.json",dict(key=name,identity=identity,evidence=digest(committed),actor=code))
        result=inspect(out,name,identity)
        print("PASS",name,result["counts"],result["ema"],flush=True)


def residual(out,key,identity):
    if key==PARENT:
        return None
    require(key in KEYS,"unregistered model")
    doc=load(out/"train"/key/"final.json")
    require(doc["identity"]==identity and doc["key"]==key,"incompatible residual")
    return decode(doc["actor"])


def model_id(out,key,identity):
    a=residual(out,key,identity)
    return digest(dict(parent=PARENT,study=identity,model=fingerprint(a) if a else None))


def lock_test(out,identity,write):
    path=out/"lock.json"
    expected=dict(identity=identity,models={k:model_id(out,k,identity) for k in KEYS},split="test")
    if write and not path.exists():
        atomic(path,expected)
    require(load(path)==expected,"invalid test lock")
    return digest(expected)


def evaluate(out,pi,identity,build,key,split,workers):
    require(key in pick(split),"unregistered score")
    lock=lock_test(out,identity,False) if split=="test" else None
    policy=pi if key==PARENT else Policy(pi,residual(out,key,identity))
    parent=fingerprint(pi.net)
    model=model_id(out,key,identity)
    folder=out/"eval"/split/key
    folder.mkdir(exist_ok=True,parents=True)
    tokens=seeds()["partitions"][split]
    def single(qs):
        return [policy([q])[0] for q in qs]
    for i in range(0,len(tokens),32):
        mark=folder/f"done-{i:03}.json"
        if mark.is_file():
            d=load(mark)
            require(d["identity"]==identity and d["model"]==model and d["lock"]==lock,"stale evaluation")
            agreement(folder,d)
            continue
        block=folder/f"batch-{i:03}-{uuid.uuid4().hex[:10]}"
        block.mkdir()
        jobs=[RunJob(tokens[j],j,split,"greedy",0) for j in range(i,i+32)]
        audit=Ledger()
        calls=pi.calls
        with Arenas(block/"native",workers,perceive,"Standard") as env:
            games,speed=env.collect(jobs,single,keep=False,audit=audit)
        audit.attach(games)
        rows=[t.row for t in sorted(games,key=lambda t:t.row["index"])]
        del games
        require(pi.calls-calls==speed["events"]==sum(r["steps"] for r in rows),"call count")
        write_rows(block/"games.jsonl.gz",rows)
        verify_native(block,rows,env.summaries)
        atom=dict(key=key,split=split,identity=identity,model=model,lock=lock,dir=block.name,rate=speed,
                  files=files(block),dist=build["dist"],native=env.summaries)
        atomic(mark,atom)
        print(now()[11:19],split,key,i,brief(rows),flush=True)
    sealed(pi.old)
    require(fingerprint(pi.net)==parent,"inference weights changed")
    score=verify_eval(out,key,split,identity,model,lock)
    f=folder/"scores.json"
    if f.exists():
        require(load(f)==score,"score drift")
    else:
        atomic(f,score)
    print("VERIFIED",split,key,score["teams"],flush=True)


def report(out,identity,split,dest):
    require(dest and not dest.exists(),"use a new result directory")
    lock=lock_test(out,identity,False) if split=="test" else None
    results={}
    core={}
    for key in pick(split):
        if key!=PARENT:
            core[key]=local_or_peer(out,key,identity)
        score=verify_eval(out,key,split,identity,model_id(out,key,identity),lock)
        require(score==load(out/"eval"/split/key/"scores.json"),"score changed")
        results[key]=score
    dest.mkdir(exist_ok=False,parents=True)
    for key,value in results.items():
        dump(dest/(key+".json"),value)
    dump(dest/"training.json",core)
    comparison=contrast(results,split)
    dump(dest/"changes.json",comparison)
    for k,r in comparison.items():
        print(k,{m:(round(r[m]["change"],4),r[m]["ci95"]) for m in ("floor","four","bottle_battle","menu_discard")})


def main():
    p=argparse.ArgumentParser()
    p.add_argument("cmd",choices=("qa","register","train","dev","lock","test","report","audit","export","accept"))
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--reps",type=int,nargs="+",choices=RUNS,default=[RUNS[0]])
    p.add_argument("--arms",nargs="+",choices=ARMS_S,default=list(ARMS_S))
    p.add_argument("--models",nargs="+",choices=KEYS)
    p.add_argument("--until",type=int,default=SPEC["epochs"])
    p.add_argument("--native",type=Path)
    p.add_argument("--result",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--split",choices=("dev","test"),default="test")
    args=p.parse_args()
    out=args.out
    runtime()
    d,build=design(args.parent)
    if args.cmd=="qa":
        from stock_qa import qa
        with checksum(args.native):
            qa(out,actor(args.parent,d,prior()),args.workers)
        return
    identity=register(out,d)
    if args.cmd in ("export","accept"):
        require(args.models and len(args.models)==1 and args.result and
               (args.cmd=="export" or args.sha256),"model, JSON file, and digest required for imports")
        exchange(out,args.models[0],identity,args.result,args.sha256 if args.cmd=="accept" else None)
        return
    if args.cmd=="register":
        print("Registered",identity)
        return
    if args.cmd=="lock":
        print("Test lock",lock_test(out,identity,True))
        return
    if args.cmd=="report":
        report(out,identity,args.split,args.result)
        return
    if args.cmd=="audit":
        for key in args.models or KEYS[1:]:
            print(key,inspect(out,key,identity)["counts"])
        return
    pi=actor(args.parent,d,prior())
    with checksum(args.native):
        if args.cmd=="train":
            for rep in args.reps:
                for arm in args.arms:
                    run(out,pi,identity,build,arm,rep,args.workers,args.until)
        else:
            for key in args.models or pick(args.cmd):
                evaluate(out,pi,identity,build,key,args.cmd,args.workers)


if __name__=="__main__":
    main()
