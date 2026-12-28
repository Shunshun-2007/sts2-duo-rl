"""Synchronous Standard A0 training. No test partition is sampled here."""
from registry import *
from arena import Arenas,RunJob
from visible import project0
from agent0 import prior,sealed,runtime,counters,fingerprint,torch
from learner0 import Learner
from pilot import sample
from experiment import Meter
from checks import checksum
import argparse
import time
import gc


def train(root,interface,panels,arm,rep,old,workers,ck,until=EP):
    label0=key(arm,rep)
    dest=root/"train"/label0
    tr=Learner(params(arm),rep,interface,old)
    if (dest/"final.json").exists():
        d=load(dest/"final.json")
        require(d["interface"]==interface and d["ema"]["sha256"]==sha(dest/"final-ema.pt")
                and d["epoch"]==EP,"final actor drift")
        print("Already complete",label0,flush=True)
        return
    dest.mkdir(parents=True,exist_ok=True)
    print(now(),"TRAIN",label0,workers,"hosts",flush=True)
    init=dict(combat=fingerprint(tr.net.combat),resources=fingerprint(tr.net.econ),
              actor=fingerprint(tr.net),counts=counters(tr.net))
    if (dest/"init.json").exists():
        require(load(dest/"init.json")==init,"initialization drift")
    else:
        dump(dest/"init.json",init)
    for start in groups():
        if start>=until:
            return
        block=dest/f"block-{start:02}"
        if block.exists():
            require((block/"done.json").exists(),"incomplete block archived: "+str(block))
            doc=read_chunk(block,interface)
            tr.restore(block/"resume.pt")
            require(tr.epoch==start+GROUP and fingerprint(tr.ema)==doc["fingerprint"],"checkpoint drift")
            continue
        require(tr.epoch==start,"wrong rollout version")
        block.mkdir()
        begin=time.perf_counter()
        with Arenas(block/"native",workers,project0) as env,Meter(env) as meter:
            for e in epochs(start):
                ids=train_range(rep,e)
                jobs=[RunJob(panels["train"][i],i,"train","sample",CFG["sample_stream"],rep,0,e)
                      for i in ids]
                tasks,speed=sample(env,jobs,tr)
                rows=[t.row for t in tasks]
                write_rows(block/f"e{e:02}.jsonl.gz",rows)
                require([r["index"] for r in rows]==list(ids) and all(r["result"] in ("win","loss") for r in rows),
                        "unexpected sample")
                m=tr.learn(tasks,EP)
                desc=brief(rows)
                dump(block/f"e{e:02}.json",dict(utc=now(),stats=m,timing=speed,brief=desc))
                print(now()[11:19],label0,e+1,"N",tr.teams,"steps",tr.steps,"won",desc["clears"],
                      "fights",round(desc["mean_wins"],2),"F4",desc["four"],"elite",desc["elite"],
                      "A2",desc["act2"],"rate",round(speed["events_s"]),"update",round(m["seconds"],1),
                      "KL",round(m["combat"]["kl"],4),round(m["menu"]["kl"],4),flush=True)
                del tasks,rows
            # A fixed QA window to monitor stability; never used to select the deployment.
            qa_jobs=[RunJob(label(QA[192+i]),i,"qa","greedy",0,rep,0,tr.epoch) for i in range(CFG["monitor"])]
            pi=tr.deploy(True)
            monitor,m_speed=env.collect(qa_jobs,lambda qs:[pi([q])[0] for q in qs])
            preview=[g.row for g in monitor]
            write_rows(block/"monitor.jsonl.gz",preview)
            print(now()[11:19],label0,"QA",tr.epoch,brief(preview),flush=True)
        sealed(old)
        tr.save(block/"resume.pt")
        tr.save_ema(block/"monitor.pt")
        allrows=[r for i in epochs(start) for r in read_rows(block/f"e{i:02}.jsonl.gz")]+preview
        host=host_counts(block/"native",allrows)
        require(not torch.cuda.is_initialized(),"unexpected GPU")
        files={f.relative_to(block).as_posix():sha(f) for f in block.rglob("*") if f.is_file()}
        dump(block/"done.json",dict(interface=interface,utc=now(),arm=arm,rep=rep,epoch=tr.epoch,
                checksum=ck,files=files,native=host,monitor=brief(preview),preview_speed=m_speed,
                fingerprint=fingerprint(tr.ema),hardware=meter.summary(),seconds=time.perf_counter()-begin))
        del allrows,preview,monitor
        gc.collect()
    require(tr.teams==COUNT and tr.epoch==EP,"budget mismatch")
    post=dict(combat=fingerprint(tr.net.combat),resources=fingerprint(tr.net.econ))
    for k in ("combat","resources"):
        if not tr.cfg[k]:
            require(post[k]==init[k],"frozen arm changed")
    final=tr.save_ema(dest/"final-ema.pt")
    dump(dest/"final.json",dict(utc=now(),ema=final,interface=interface,arm=arm,rep=rep,
                  epoch=tr.epoch,teams=tr.teams,steps=tr.steps,updates=tr.updates,post=post))
    print(now(),"FINISH",label0,final["fingerprint"],flush=True)


def train_all(root,out,proof,native_path,workers,arms,reps,until):
    interface,panels=verified0(root,out,proof,True)
    require(until in range(GROUP,EP+1,GROUP),"whole blocks only")
    runtime()
    old=prior()
    with checksum(native_path) as ck:
        for rep in reps:
            for arm in arms:
                train(root,interface,panels,arm,rep,old,workers,ck,until)
                gc.collect()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=("register","train"))
    a.add_argument("--out",type=Path,default=EVID)
    a.add_argument("--main",type=Path,default=OUT0)
    a.add_argument("--proof",type=Path,default=PROOF)
    a.add_argument("--arms",nargs="+",choices=list(ARMS),default=list(ARMS))
    a.add_argument("--reps",nargs="+",type=int,choices=R,default=R)
    a.add_argument("--until",type=int,default=EP)
    a.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    a.add_argument("--native",type=Path)
    args=a.parse_args()
    if args.action=="register":
        register0(args.main,args.out,args.proof)
    else:
        train_all(args.main,args.out,args.proof,args.native,args.workers,args.arms,args.reps,args.until)
