"""Frozen network dispatch for an isolated A10 rest-menu crossover."""
from rest_compare import (Path, QA_SEEDS, MODELS, CELLS, SPEC, eligible, compact, differences,
                          design, agreement, seeds, digest, sha, save, atomic, require, now,
                          verify_native, load)
from stock_spec import register
from shared_duo import (runtime, prior, Shared, sealed, fingerprint, project, Kind, T, S, torch)
from visible import ACTIONS
from trainer_duo import load_actor
from platform_duo import write_rows
from venue import Arenas, RunJob
from checks import checksum
from collections import Counter, defaultdict
import argparse
import uuid


def gate(q):
    return bool(q.stage and q.kind==Kind.REST and
                all((q.extra[:,ACTIONS.index(k)]>0).any() for k in ("HEAL","MEND")))


def run(folder,cell,models,indices,workers,qa=False):
    receipts=defaultdict(list)
    counts=Counter()
    before={k:v.calls for k,v in models.items()}
    def dispatch(qs):
        scores=[]
        for q in qs:
            who=cell[int(gate(q))]
            counts[who]+=1
            scores.append(models[who]([q])[0])
        return scores

    def audit(t,f,g,q,bind,j,z,options,h,vocab):
        # The tracker is read only after the original host has accepted this step.
        require(gate(q)==bool(q.stage and eligible(h.menu[-1])),"prompt routing mismatch")
        if gate(q):
            receipts[t.index].append(dict(step=int(f.step_id),seat=int(q.seat),move=options[j],
                before=[int(x[S.HP]) for x in f.table(T.SEATS)],
                after=[int(x[S.HP]) for x in g.table(T.SEATS)],
                prefix=digest([h.moves[:-1],int(q.seat),list(options)])))

    panel=QA_SEEDS if qa else seeds()
    jobs=[RunJob(panel[i],i,"diagnostic","greedy",0) for i in indices]
    with Arenas(folder/"native",workers,project,"Standard") as env:
        trials,speed=env.collect(jobs,dispatch,keep=False,audit=audit)
    require(not any(t.steps for t in trials),"unexpected learning data")
    rows=[t.row for t in trials]
    require([r["index"] for r in rows]==list(indices) and
            all(v.calls-before[k]==counts[k] for k,v in models.items()) and
            speed["events"]==sum(counts.values())==sum(r["steps"] for r in rows),"cost or coverage")
    verify_native(folder,rows,env.summaries)
    for r in rows:
        r["paired_rest"]=receipts[r["index"]]
        compact(r,qa)
    gated=sum(map(len,receipts.values()))
    require(cell[0]==cell[1] or counts[cell[1]]==gated,"unexpected donor call")
    write_rows(folder/"games.jsonl.gz",rows)
    return rows,dict(cell=cell,dir=folder.name,native=env.summaries,events=speed["events"],
                     calls=dict(counts),gated=gated,
                     files={f.relative_to(folder).as_posix():sha(f) for f in folder.rglob("*") if f.is_file()})


def smoke(out,models,workers):
    out.mkdir(parents=True,exist_ok=False)
    for base in MODELS:
        trials=[]
        for key in MODELS:
            cell=base+key
            rows,meta=run(out/cell,cell,models,(0,5,6,7,8,10,12,15),workers,True)
            print(cell,meta["events"],meta["calls"],meta["gated"],flush=True)
            trials.append(rows)
        changes=[differences(u,v) for u,v in zip(*trials,strict=True)]
        require(max(changes)>=0 and -1 in changes,"need changed and unchanged examples")
        bad=dict(trials[0][0],initial="corrupt")
        try:
            differences(bad,trials[1][0])
        except RuntimeError:
            pass
        else:
            raise RuntimeError("wrong reset accepted")
        print("PASS",base,"first divergences",changes,flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("cmd",choices=("register","qa","run","report"))
    ap.add_argument("--parent",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--result",type=Path)
    ap.add_argument("--native",type=Path)
    ap.add_argument("--workers",type=int,choices=range(1,9),default=1)
    ap.add_argument("--cells",nargs="+",choices=CELLS,default=list(CELLS))
    ap.add_argument("--until",type=int,choices=range(SPEC["chunk"],SPEC["n"]+1,SPEC["chunk"]),default=SPEC["n"])
    a=ap.parse_args()
    runtime()
    d=design(a.parent)
    out=a.out.resolve()
    if a.cmd!="qa":
        identity=register(out,d)
        print("Registered",identity,flush=True)
        if a.cmd=="register":
            return
        if a.cmd=="report":
            save(out,d,a.result)
            return
    old=prior()
    models={}
    for letter,key in MODELS.items():
        net,_=load_actor(a.parent/"train"/key/"final-ema.pt",d["campaign"],old,d["models"][letter])
        models[letter]=Shared(old,net)
    initial={k:fingerprint(v.net) for k,v in models.items()}
    with checksum(a.native):
        if a.cmd=="qa":
            smoke(out,models,a.workers)
        else:
            for cell in a.cells:
                root=out/cell
                for start in range(0,a.until,SPEC["chunk"]):
                    marker=root/f"done-{start:03}.json"
                    if marker.exists():
                        m=load(marker)
                        require(m["identity"]==identity and m["cell"]==cell,"stale trial")
                        agreement(root,m)
                        continue
                    folder=root/f"batch-{start:03}-{uuid.uuid4().hex[:10]}"
                    folder.mkdir(parents=True)
                    rows,meta=run(folder,cell,models,range(start,start+SPEC["chunk"]),a.workers)
                    atomic(marker,dict(identity=identity,**meta))
                    print(now()[11:19],cell,start+len(rows),"prompts",meta["gated"],
                          "decisions",meta["events"],flush=True)
    sealed(old)
    require(not torch.cuda.is_initialized() and all(fingerprint(v.net)==initial[k] for k,v in models.items()),
            "changed inference conditions")


if __name__=="__main__":
    main()
