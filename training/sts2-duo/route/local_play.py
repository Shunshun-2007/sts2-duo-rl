"""Offline A10 diagnostics. Re-run sealed policies on custom seeds, outside all formal scoring."""
from local_review import SCHEMA, parameters, render, verify, summarize, validate_steps, csv_bytes
from campaign import MODES, Path, dump, now, sha, contract, require, normalized, BASE
from venue import Arenas, RunJob
from shared_duo import runtime, prior, sealed, project
from twin_probe import Client
from platform_duo import write_rows
from checks import checksum
from evaluate_duo import actor, policy_id
from replay0 import Trace
from contextlib import ExitStack
import argparse


def run(dest,jobs,mode,pi,trace=None):
    with Arenas(dest,1,project,mode) as env:
        games,speed=env.collect(jobs,pi,keep=False,audit=trace)
    require(not any(t.steps for t in games) and speed["events"]==sum(t.row["steps"] for t in games)
            and len(env.summaries)==1,"missing actions or policy data retained")
    return [t.row for t in games],env.summaries[0]


def play(a):
    parameters(a.mode,a.models,a.seeds,a.start)
    require(not a.dest.exists(),"choose a fresh output directory")
    if a.pck:
        require(a.pck.is_file() and a.pck.name.lower()=="slaythespire2.pck","use only the local base game package")
    runtime()
    identity,spec,host=contract()
    old=prior()
    jobs=[RunJob(s,i+a.start,"diagnostic","greedy",0) for i,s in enumerate(a.seeds)]
    settings={k:policy_id(a.out,k,identity,old) for k in a.models}
    d=a.dest.resolve()
    d.mkdir(parents=True,exist_ok=False)
    info=dict(schema=SCHEMA,campaign=identity,dist=host["dist"],models=a.models,seeds=a.seeds,
              mode=a.mode,twin=a.twin,start=a.start,diagnostic=True,live=False,runs={},utc=now(),
              scripts={k:normalized(BASE/k) for k in ("local_play.py","local_review.py","seat_worker.py","twin_probe.py")})
    records=[]
    rows=[]
    print("Local diagnostic",d,flush=True)
    with checksum(a.native):
        for key in a.models:
            folder=d/key
            policy=actor(a.out,key,identity,old)
            trace=Trace(key!="prior")
            ref,counts=run(folder/"reference",jobs,a.mode,policy,trace)
            games=[summarize(r,a.mode,s,i+a.start) for i,(r,s) in enumerate(zip(ref,a.seeds,strict=True))]
            meta=dict(policy=settings[key],games=games,reference=counts)
            cases=[]
            for r,g in zip(ref,games,strict=True):
                steps=trace.data[g["index"]]
                validate_steps(r,steps)
                cases.append(dict(model=key,title=key,tags=["双进程对照一致" if a.twin else "单进程"],
                                  split="diagnostic",game=g,steps=steps))
                rows.append(dict(model=key,mode=a.mode,**g))
                print(key,a.mode,g["seed"],g["reason"],"act",g["act"],"floor",g["floor"],
                      "won",g["wins"],"steps",g["steps"],flush=True)
            write_rows(folder/"reference.jsonl.gz",ref)
            if a.twin:
                with ExitStack() as stack:
                    clients=[stack.enter_context(Client(folder,a.out,i,key,identity,settings[key],spec["scripts"]))
                             for i in range(2)]
                    def dispatch(qs):
                        return [clients[q.seat].decide(q) for q in qs]
                    comparison,stats=run(folder/"two_process",jobs,a.mode,dispatch)
                require(stats==counts and all(x["moves"]==y["moves"] and x["trace"]==y["trace"]
                        for x,y in zip(ref,comparison,strict=True)),"twin and reference diverged")
                meta.update(clients=[c.summary() for c in clients],two_process=stats)
                write_rows(folder/"two_process.jsonl.gz",comparison)
                print("PASS",key,"two isolated processes",stats["decisions"],flush=True)
            write_rows(folder/"choices.jsonl.gz",cases)
            records.extend(cases)
            info["runs"][key]=meta
            sealed(old)
    (d/"games.csv").write_bytes(csv_bytes(rows))
    names={}
    if a.pck:
        from names0 import build_names
        local=build_names(a.pck,records,[])
        names=local["names"]
        info["localization"]=local["sha256"]
        print("Untranslated keys",{k:len(v) for k,v in local["unknown"].items() if v},flush=True)
    dump(d/"names.json",names)
    (d/"replay.html").write_text(render(records,names,a.mode,a.twin),encoding="utf-8",newline="\n")
    info["files"]={f.relative_to(d).as_posix():sha(f) for f in d.rglob("*") if f.is_file()}
    dump(d/"review.json",info)
    verify(d)
    print(d/"replay.html")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True,help="Directory with train/<model>/final-ema.pt")
    parser.add_argument("--dest",type=Path,required=True)
    parser.add_argument("--models",nargs="+",required=True)
    parser.add_argument("--mode",choices=MODES,required=True)
    parser.add_argument("--seeds",nargs="+",required=True)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--native",type=Path)
    parser.add_argument("--twin",action="store_true")
    parser.add_argument("--pck",type=Path)
    play(parser.parse_args())
