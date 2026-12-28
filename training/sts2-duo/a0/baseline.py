"""Deploy prior unchanged on Standard A0. Reconcile each retained group independently."""
from common0 import (identity,register,checked,write_rows,read_rows,QA,label,EVID,Path,require,
                     sha,load,dump,now,digest,brief,native)
import argparse


def stripped(r):
    return {k:v for k,v in r.items() if k not in ("episode","worker","latency_us")}


def compare(first,second):
    require([stripped(r) for r in first]==[stripped(r) for r in second],"trajectory differs")


def receipts(folder,jobs,interface,policy):
    proof=load(folder/"done.json")
    file=folder/"traces.jsonl.gz"
    require(proof["interface"]==interface and proof["policy"]==policy and proof["data"]==sha(file),
            "rollout identity")
    rows=read_rows(file)
    require([(r["seed"],r["index"],r["split"]) for r in rows]==jobs,"bad rollout index")
    for j,h in enumerate(proof["hosts"]):
        log=folder/f"host-{j}.log"
        require(h==sha(log) and native(log,[r for r in rows if r["worker"]==j])==proof["counters"][j],
                "native mismatch")
    require(all(r["ascension"]==0 and r["steps"]==len(r["moves"])==len(r["latency_us"])
                and r["priority"]==r["index"]%2 and r["method"]=="greedy" and
                0<=r["worker"]<len(proof["hosts"]) for r in rows),"corrupt game")
    require(brief(rows)==proof["brief"] and all(r["result"] in ("win","loss") for r in rows),
            "unclean evaluation")
    return rows


def run(folder,jobs,policy,interface,signature,workers=1,features=None,audit=None):
    from arena import Arenas,RunJob
    ids=[RunJob(seed,i,part,"greedy",0) for seed,i,part in jobs]
    # Exactly one forward on an unpadded, single local frame for every evaluation decision.
    def single(queries):
        return [policy([q])[0] for q in queries]
    with Arenas(folder,workers,features) as env:
        games,timing=env.collect(ids,single,keep=False,audit=audit)
    rows=[g.row for g in games]
    file=folder/"traces.jsonl.gz"
    write_rows(file,rows)
    proof=dict(utc=now(),data=sha(file),policy=signature,interface=interface,
               timing=timing,counters=env.summaries,hosts=[sha(h.log) for h in env.hosts],brief=brief(rows))
    dump(folder/"done.json",proof)
    print(folder.name,brief(rows),round(timing["events_s"],1),"steps/s",flush=True)
    return receipts(folder,jobs,interface,signature)


def blocks(seq,split,bsize=32):
    for offset in range(0,len(seq),bsize):
        yield f"part-{offset:04}",[(seq[i],i,split) for i in range(offset,min(len(seq),offset+bsize))]


def main(a):
    if a.action=="register":
        register(a.out)
        return
    from episode import model,check
    from checks import checksum
    from residual import fingerprint
    doc,parts=checked(a.out,live=True)
    pi=model()
    policy=digest(doc["identity"]["init"])
    key=doc["interface"]
    with checksum(a.native) as ck:
        if a.action=="qa":
            jobs=[(label(QA[192+i]),i,"qa") for i in range(12)]
            root=a.out/"baseline-qa"
            rows=run(root/"first",jobs,pi,key,policy,1)
            dup=run(root/"repeat",jobs[:4],pi,key,policy,2)
            compare(rows[:4],dup)
            dump(root/"verified.json",dict(key=key,checksum=ck,qa=brief(rows),repeat=4))
        else:
            require(load(a.out/"baseline-qa/verified.json")["key"]==key,"need valid QA")
            dst=a.out/"baseline"/a.action
            rows=[]
            for name,jobs in blocks(parts[a.action],a.action):
                d=dst/name
                if not d.exists():
                    run(d,jobs,pi,key,policy,a.workers)
                rows.extend(receipts(d,jobs,key,policy))
            dump(dst/"summary.json",dict(utc=now(),key=key,checksum=ck,**brief(rows)))
            print("DONE",brief(rows),flush=True)
        check(pi)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","qa","dev","test"))
    parser.add_argument("--native",type=Path)
    parser.add_argument("--out",type=Path,default=EVID)
    parser.add_argument("--workers",type=int,default=2)
    main(parser.parse_args())
