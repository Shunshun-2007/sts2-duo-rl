"""Greedy@1, fresh RESET through native terminal. Exports small JSON-only shards."""
from campaign import *
from platform_duo import write_rows,read_rows,brief
from merge_duo import signature,slice_ids,shard,aggregate,validate
from shared_duo import Shared,project,runtime,prior,sealed,fingerprint
from trainer_duo import load_actor
from checks import checksum
from venue import RunJob,Arenas
from analyze import check
import argparse,uuid
from time import perf_counter


def policy_id(out,key,identity,old):
    doc=dict(menu=fingerprint(old.prior.net),head=fingerprint(old.head),prior=identity)
    if key!="prior":
        d=verify_ema(out/"train"/key,key,identity)
        doc.update(model=d["model"],gate=d["cfg"]["gate"])
    return digest(doc)


def actor(out,key,identity,old):
    if key=="prior":
        return old
    path=out/"train"/key
    d=verify_ema(path,key,identity)
    model,doc=load_actor(path/"final-ema.pt",identity,old,d["model"])
    require(all(d[k]==doc[k] for k in doc),"EMA metadata mismatch")
    return Shared(old,model)


def holdout(out,identity,old,write=False):
    path=out/"holdout.json"
    doc=dict(policies={key:policy_id(out,key,identity,old) for key in HOLDOUT},panel=panel()["sha256"],
             identity=identity,scoring=[normalized(BASE/k) for k in ("merge_duo.py","evaluate_duo.py")])
    if write and not path.exists():
        for key in HOLDOUT:
            actor(out,key,identity,old)
        dump(path,doc)
    require(load(path)==doc,"holdout should be locked before play")
    return digest(doc)


def evaluate(out,identity,build,old,mode,split,key,part,parts,workers,ck,lock):
    policy=policy_id(out,key,identity,old)
    s=signature(identity,digest(build["contract"]),key,policy,mode,split,lock)
    ids=slice_ids(split,part,parts)
    folder=out/"eval"/split/mode/key
    folder.mkdir(exist_ok=True,parents=True)
    stem=f"{key}-{mode}-{split}-{part:02}-of-{parts:02}"
    dest=folder/f"{stem}.json"
    if dest.exists():
        doc=load(dest)
        d=validate(doc)
        require(d["identity"]==s and d["part"]==part and d["parts"]==parts,"conflicting evaluation")
        print("Already accepted",dest,flush=True)
    else:
        pi=actor(out,key,identity,old)
        def single(qs):
            # Avoid batch-size-dependent rounding when jobs finish at different times.
            return [pi([q])[0] for q in qs]
        tokens=panel()["partitions"][split]
        counts=Counter()
        rows=[]
        begin=perf_counter()
        for offset in range(0,len(ids),32):
            indices=ids[offset:offset+32]
            jobs=[RunJob(tokens[i],i,split,"greedy",0) for i in indices]
            marker=folder/f"{stem}-{offset:03}.ok"
            if marker.is_file():
                saved=load(marker)
                require(saved["identity"]==s and saved["dist"]==build["dist"] and
                        Path(saved["dir"]).name==saved["dir"] and saved["dir"].startswith(stem+"-"),
                        "conflicting evaluation block")
                block=folder/saved["dir"]
                require(sha(block/"traces.jsonl.gz")==saved["traces"] and
                        sha(block/"native/counters.json")==saved["counts"],"block integrity")
                batch=read_rows(block/"traces.jsonl.gz")
                totals=load(block/"native/counters.json")
            else:
                block=folder/f"{stem}-{offset:03}-{uuid.uuid4().hex[:8]}"
                block.mkdir()
                before=pi.calls
                with Arenas(block/"native",min(workers,len(jobs)),project,mode) as env:
                    games,rate=env.collect(jobs,single)
                batch=[t.row for t in games]
                require(pi.calls-before==sum(r["steps"] for r in batch),"incorrect inference count")
                totals=env.summaries
                for r in batch:
                    check(r)
                sealed(old)
                write_rows(block/"traces.jsonl.gz",batch)
                dump(marker,dict(identity=s,dist=build["dist"],dir=block.name,checksum=ck,speed=rate,
                     traces=sha(block/"traces.jsonl.gz"),counts=sha(block/"native/counters.json")))
            require([r["index"] for r in batch]==indices and all(r["split"]==split and r["mode"]==mode
                and r["method"]=="greedy" and not r["retry"] and r["ascension"]==10 and
                r["characters"]==PLAN["seats"] and r["seed"]==tokens[r["index"]] for r in batch),
                "wrong episode metadata")
            for c in totals:
                require(c["mode"]==mode,"host mode")
                counts.update({k:v for k,v in c.items() if k!="mode"})
            rows.extend(batch)
            print(now()[11:19],stem,len(rows),"/",len(ids),brief(batch),flush=True)
        doc=shard(s,part,parts,build["dist"],rows,dict(counts))
        dump(dest,doc)
        print("SHARD",dest,round(perf_counter()-begin,1),"s",flush=True)
    if parts==1:
        result=aggregate([doc])
        dump(folder/"scores.json",result)
        print("SCORED",s["key"],mode,split,"wins",result["report"]["successful_seeds"],
              "floor",result["report"]["mean_floor"],"best",result["report"]["best_floor"],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["lock","dev","test"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--models",nargs="+",default=["prior"])
    p.add_argument("--mode",choices=MODES,default="Standard")
    p.add_argument("--part",type=int,default=0)
    p.add_argument("--parts",type=int,default=1)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--native",type=Path)
    a=p.parse_args()
    runtime()
    identity,spec,build=contract()
    out=a.out.resolve()
    old=prior()
    lock=None
    if a.command!="dev":
        lock=holdout(out,identity,old,a.command=="lock")
        print("Holdout",lock,flush=True)
        if a.command=="lock":
            return
    with checksum(a.native) as ck:
        for key in a.models:
            parse(key)
            evaluate(out,identity,build,old,a.mode,a.command,key,a.part,a.parts,a.workers,ck,lock)


if __name__=="__main__":
    main()
