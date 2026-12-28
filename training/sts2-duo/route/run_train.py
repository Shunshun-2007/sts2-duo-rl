"""Independent versioned runs for a trainer PC. One writer per (arm, replica, root)."""
from campaign import *
from platform_duo import write_rows,read_rows,brief
from shared_duo import prior,runtime,sealed,project,fingerprint,tensor_count,torch
from trainer_duo import Trainer,load_actor
from venue import Arenas,RunJob
from objectives import Receipts
from signal_duo import winning_slices
from experiment import Meter
from checks import checksum
from analyze import check
from contextlib import ExitStack
from time import perf_counter
import argparse,uuid,os


def tasks(cfg,rep,e,age):
    seeds=panel()["partitions"]["train"]
    out={}
    for mode,i,lane in assignment(cfg,rep,e):
        out.setdefault(mode,[]).append(RunJob(seeds[i],i,"train","sample",cfg["root"],rep,lane,e-age,age=age))
    return out


def take(pool,tasklist,pi):
    receipts=Receipts()
    games,t=pool.collect(tasklist,pi,keep=True,audit=receipts)
    receipts.attach(games)
    for g in games:
        check(g.row)
    return games,t


def retry(pool,games,pi,cfg,rep):
    # Never choose by winning counterfactual. Two independent retries at each of
    # the first eligible sources, bounded identically in the inactive control.
    rows=[g for g in games if g.row["reason"]=="DEATH" and g.row["fights"]
          and g.row["fights"][-1]["status"]=="loss"][:cfg["retry"]]
    jobs=[RunJob(g.row["seed"],g.row["index"],"train","sample",cfg["root"],rep,l,g.row["version"],
                 parent=g.row,age=g.row["age"]) for g in rows for l in (8,9)]
    if not jobs:
        return [],[],[],{}
    extra,speed=pool.collect(jobs,pi,keep=True)
    for g in extra:
        check(g.row)
    snips,audit=winning_slices(rows,extra)
    return extra,snips,audit,speed


def sample(env,tr,cfg,rep):
    batch=tasks(cfg,rep,tr.epoch,tr.age)
    pi=tr.deploy()
    games=[]
    rates={}
    for mode,jobs in batch.items():
        g,rates[mode]=take(env[mode],jobs,pi)
        games.extend(g)
    games.sort(key=lambda t:(t.row["index"],t.row["lane"]))
    extra,snips,audit=[],[],[]
    if cfg["retry"]:
        extra,snips,audit,rates["retry"]=retry(env["Standard"],games,pi,cfg,rep)
    require(pi.calls==sum(t.row["steps"] for t in games+extra),"missing policy decisions")
    stats=tr.learn(games,snips,sum(t.row["steps"] for t in extra))
    rows=[g.row for g in games]
    stats.update(rates=rates,batch={m:brief([r for r in rows if r["mode"]==m]) for m in batch},
                 successes=len(snips),attempts=audit,dominion_frames=sum(r["domains_seen"] for r in rows))
    return rows,[g.row for g in extra],stats


def audit_block(block,doc):
    require(block.is_dir() and block.parent.resolve()==block.resolve().parent,"invalid block")
    files={x.relative_to(block).as_posix():sha(x) for x in block.rglob("*") if x.is_file()}
    require(files==doc["files"],"changed files in committed block")


def block_train(dest,tr,key,workers,build,ck):
    cfg=tr.cfg
    start=tr.epoch
    idx=dest/f"completed-{start:03}.json"
    if idx.is_file():
        doc=load(idx)
        require(doc["key"]==key and doc["contract"]==tr.contract and doc["initial"]==fingerprint(tr.net)
                and Path(doc["dir"]).name==doc["dir"] and doc["dir"].startswith(f"block-{start:03}-"),
                "wrong training continuation")
        block=dest/doc["dir"]
        audit_block(block,doc)
        tr.restore(block/"resume.pt")
        require(tr.epoch==start+cfg["block"] and fingerprint(tr.ema)==doc["ema"]
                and fingerprint(tr.net)==doc["current"],"reloaded wrong state")
        return doc
    tic=perf_counter()
    init=fingerprint(tr.net)
    block=dest/f"block-{start:03}-{uuid.uuid4().hex[:10]}"
    block.mkdir()
    modes=tuple(tasks(cfg,tr.rep,start,tr.age))
    require(workers>=1 and workers<=12 and (len(modes)==1 or workers>=2),
            "mixed uses at least 2 host processes, one per mode")
    allocation={m:workers for m in modes}
    if len(modes)==2:
        std=max(1,workers//3)
        allocation={"Dread":workers-std,"Standard":std}
    reports=[]
    with ExitStack() as stack:
        env={m:stack.enter_context(Arenas(block/m,allocation[m],project,m)) for m in modes}
        meters={m:stack.enter_context(Meter(env[m])) for m in modes}
        for epoch in range(start,start+cfg["block"]):
            require(tr.epoch==epoch,"update sequence")
            rows,attempts,stats=sample(env,tr,cfg,tr.rep)
            sealed(tr.old)
            write_rows(block/f"{epoch:03}.jsonl.gz",rows+attempts)
            dump(block/f"{epoch:03}.json",stats)
            reports.append(stats)
            for m,summary in stats["batch"].items():
                print(now()[11:19],key,m,tr.epoch,"main",tr.steps,"extra",tr.retry_steps,
                      "free",tr.active_steps,"clear",summary["clears"],"floor",round(summary["mean_floor"],2),
                      "four",summary["four"],"elite",summary["elite"],"A2",summary["act2"],
                      "rate",round(stats["rates"][m]["events_s"]),"KL",round(stats["combat"]["kl"],5),
                      "ESS",round(stats["combat"]["ess_fraction"],3),"SIL",stats["successes"],flush=True)
    native={m:env[m].summaries for m in modes}
    nsteps=sum(s["decisions"] for counters in native.values() for s in counters)
    teams=sum(s["teams"] for counters in native.values() for s in counters)
    require(nsteps==sum(x["events"] for r in reports for x in r["rates"].values() if x)
            and teams==sum(cfg["teams"]+len(r["attempts"]) for r in reports) and not torch.cuda.is_initialized(),
            "native totals or unexpected GPU")
    tr.save(block/"resume.pt")
    files={x.relative_to(block).as_posix():sha(x) for x in block.rglob("*") if x.is_file()}
    doc=dict(key=key,contract=tr.contract,initial=init,current=fingerprint(tr.net),ema=fingerprint(tr.ema),
             utc=now(),dir=block.name,files=files,native=native,totals=tr.counts(),dist=build["dist"],
             workers=allocation,checksum=ck,hardware={m:k.summary() for m,k in meters.items()},
             seconds=perf_counter()-tic)
    dump(idx,doc)
    return doc


def train(folder,arm,rep,old,workers,identity,build,ck,until=None):
    cfg=config(arm)
    key=name(arm,rep)
    dest=folder/"train"/key
    target=cfg["epochs"] if until is None else until
    require(0<target<=cfg["epochs"] and target%cfg["block"]==0,"stop only after a complete block")
    if (dest/"final.json").exists():
        print("Already complete",key,verify_ema(dest,key,identity)["model"],flush=True)
        return
    source=None
    if cfg["parent"]:
        parent=name(cfg["parent"],rep)
        d=folder/"train"/parent
        verify_ema(d,parent,identity)
        source=d/"final-ema.pt"
    tr=Trainer(old,cfg,rep,identity,source)
    dest.mkdir(exist_ok=True,parents=True)
    init=dict(key=key,signature=tr.signature(),model=fingerprint(tr.net),params=tensor_count(tr.net),
              value=tensor_count(tr.critic))
    if (dest/"init.json").exists():
        require(load(dest/"init.json")==init,"initial weights changed")
    else:
        dump(dest/"init.json",init)
    records=[]
    while tr.epoch<target:
        records.append(block_train(dest,tr,key,workers,build,ck))
    if target==cfg["epochs"]:
        ema=tr.export(dest/"final-ema.pt")
        load_actor(dest/"final-ema.pt",identity,old,ema["model"])
        dump(dest/"final.json",dict(key=key,ema=ema,utc=now(),seconds=sum(r["seconds"] for r in records),
                                    evidence=digest(records)))
        verify_ema(dest,key,identity)
        print(now(),"FINAL",key,ema["model"],tr.counts(),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--arms",nargs="+",choices=ARMS,required=True)
    parser.add_argument("--reps",nargs="+",type=int,choices=REPS,default=[REPS[0]])
    parser.add_argument("--until",type=int)
    args=parser.parse_args()
    runtime()
    identity,spec,build=contract()
    root=args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    manifest=root/"schedule.json"
    if manifest.exists():
        require(load(manifest)==spec,"campaign changed, choose a new output folder")
    else:
        dump(manifest,spec)
    print("Schedule",identity,"CPU",args.workers,"host processes",flush=True)
    old=prior()
    with checksum(args.native) as ck:
        for rep in args.reps:
            for arm in args.arms:
                train(root,arm,rep,old,args.workers,identity,build,ck,args.until)


if __name__=="__main__":
    main()
