"""Hidden local hosts. Native terminal games only. Commit disjoint blocks atomically."""
from protocol import (HOME,OUT,PLAN,QA_IDS,QA,label,CASE,Path,require,sha,digest,dump,load,
                      now,contract,verified,HIDE,sys,append)
from collections import Counter
from datetime import datetime,timezone
import argparse
import gzip
import json
import re
import subprocess
import time


def read(path):
    with gzip.open(path,"rt",encoding="utf-8") as fp:
        return [json.loads(x) for x in fp]


def native(log,rows):
    text = Path(log).read_text(encoding="utf-8-sig",errors="replace")
    match = re.search(r"serve done: exit 0, (\d+) episodes \((\d+) win, (\d+) loss, (\d+) truncated, "
                      r"(\d+) aborted, (\d+) abandoned\), (\d+) decisions, (\d+) errors, debug episodes (\d+), "
                      r"debug RESETs refused (\d+), .*?order violations (\d+), choice order (\d+), "
                      r"unmapped refs (\d+), overflows (\d+), UNK lookups (\d+)",text)
    require(match and "; manual gold; wire round trip" in text and "DREAD MODE" not in text and
            "DEBUG OPTIONS ALLOWED" not in text,"no clean service counters")
    fields = ("teams","wins","deaths","caps","aborts","abandoned","decisions","errors","debug",
              "refused","order","choice_order","unmapped","overflows","unknown")
    stats = dict(zip(fields,map(int,match.groups()),strict=True))
    c = Counter(r["result"] for r in rows)
    require(len(rows)==len({r["episode"] for r in rows})==stats["teams"] and
            [stats[k] for k in ("wins","deaths","caps","aborts")]==[c[k] for k in ("win","loss","cap","abort")]
            and stats["decisions"]==sum(r["steps"] for r in rows) and stats["abandoned"]==0
            and not any(stats[k] for k in fields[7:]),"native totals differ: "+str(stats))
    return stats


def clean_game(row):
    return {k:v for k,v in row.items() if k not in ("episode","wall_s")}


def play(folder,jobs,pi,key,checksum):
    from episode import FullHost,check
    folder.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    ctx = FullHost(folder/"host.log")
    rows = []
    times = Counter()
    before = pi.calls
    file = folder/"games.jsonl.gz"
    try:
        with gzip.open(file,"wt",encoding="utf-8",compresslevel=3) as fp,ctx:
            for token,index,split in jobs:
                r = ctx.game(token,index,pi,times,split)
                fp.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
                fp.flush()
                rows.append(r)
                if len(rows)%10==0:
                    print(folder.name,"games",len(rows),"deepest",max(x["highest_floor"] for x in rows),
                          "wins",sum(x["result"]=="win" for x in rows),flush=True)
        check(pi)
        stats = native(folder/"host.log",rows)
        require(pi.calls-before==sum(times.values())==stats["decisions"],"missing or duplicated actor call")
        summary = dict(interface=key,utc=now(),counts=stats,checksum=checksum,
                       latency_us=dict(sorted(times.items())),wall_s=time.perf_counter()-start,
                       games_sha256=sha(file),log_sha256=sha(folder/"host.log"))
        dump(folder/"done.json",summary)
    except BaseException as e:
        dump(folder/"incident.json",dict(error=repr(e),last=ctx.last,complete=len(rows),utc=now(),interface=key))
        raise
    return rows,summary


def review(folder,key,jobs):
    doc = load(folder/"done.json")
    p = folder/"games.jsonl.gz"
    require(doc["interface"]==key and doc["games_sha256"]==sha(p) and
            doc["log_sha256"]==sha(folder/"host.log") and doc["checksum"]["checks"] in (0,128),
            "source identity change")
    rows = read(p)
    require([(r["seed"],r["index"],r["split"]) for r in rows]==jobs,"seed or ordering mismatch")
    stats = native(folder/"host.log",rows)
    require(stats==doc["counts"] and stats["decisions"]==sum(doc["latency_us"].values()) and
            doc["wall_s"]>0,"work accounting mismatch")
    return rows,doc


def qa(folder,native_path):
    from episode import model
    from checks import checksum
    key = digest(contract())
    folder.mkdir(parents=True,exist_ok=False)
    pi = model()
    first = [(label(QA[i]),i,"qa") for i in QA_IDS]
    repeat = first[:4]
    with checksum(native_path) as ck:
        base,doc = play(folder/"initial",first,pi,key,ck)
        again,duplicate = play(folder/"repeat",repeat,pi,key,ck)
    require(all(clean_game(a)==clean_game(b) for a,b in zip(base[:len(repeat)],again,strict=True)),
            "reset or cross-episode contamination")
    clean = all(r["result"] in ("win","loss") for r in base)
    extra = dict(identity=key,utc=now(),seeds=len(first),clean=clean,replayed=len(repeat),
                 before=doc["counts"],repeat=duplicate["counts"],max_floor=max(x["highest_floor"] for x in base),
                 outcomes=dict(Counter(x["result"] for x in base)),max_wins=max(x["fights_won"] for x in base))
    dump(folder/"summary.json",extra)
    print(extra,flush=True)
    require(clean,"unclean QA")


def blocks(p):
    seeds = p["partitions"][PLAN["split"]]
    return [(f"block-{i:04}",[(seeds[j],j,PLAN["split"]) for j in range(i,min(i+PLAN["group"],len(seeds)))])
            for i in range(0,len(seeds),PLAN["group"])]


def worker(out,w,n,native_path):
    from episode import model
    from checks import checksum
    doc,p = verified(out,live=True)
    key = doc["interface"]
    pi = model()
    with checksum(native_path) as ck:
        for name,jobs in blocks(p)[w::n]:
            d = out/"games"/name
            if d.exists():
                require((d/"done.json").exists(),"incomplete block retained, investigate before continuing")
                review(d,key,jobs)
                continue
            rows,summary = play(d,jobs,pi,key,ck)
            print("COMMIT",name,summary["counts"],round(summary["wall_s"],2),flush=True)


def launch(out,workers,native_path):
    doc,p = verified(out,live=True)
    stamp = datetime.now(timezone.utc).strftime("session-%Y%m%d-%H%M%S")
    folder = out/stamp
    folder.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    print("START",workers,"CPU lanes",now(),doc["interface"],flush=True)
    tasks = []
    for w in range(workers):
        command = [sys.executable,"-u","-B",str(Path(__file__).resolve()),"worker","--out",str(out.resolve()),
                   "--workers",str(workers),"--slot",str(w)]
        if native_path:
            command+=["--native",str(native_path.resolve())]
        with (folder/f"worker-{w}.log").open("xb") as fp:
            proc = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT,
                                    cwd=HOME,creationflags=HIDE)
        tasks.append(proc)
    printed = -1
    while True:
        state = [t.poll() for t in tasks]
        logs = list((out/"games").glob("*/done.json"))
        if len(logs)!=printed:
            counts = Counter()
            for f in logs:
                counts.update(load(f)["counts"])
            printed = len(logs)
            print(now(),"blocks",printed,"teams",counts["teams"],"wins",counts["wins"],
                  "deaths",counts["deaths"],"caps",counts["caps"],"aborts",counts["aborts"],flush=True)
        if all(x is not None for x in state):
            break
        time.sleep(3)
    data = dict(utc=now(),interface=doc["interface"],workers=workers,exits=state,
                complete_blocks=printed,wall_s=time.perf_counter()-start)
    dump(folder/"done.json",data)
    require(all(x==0 for x in state) and printed==len(blocks(p)),"inspect worker logs in "+str(folder))
    print("COMPLETED",data,flush=True)


def replay(out,dest,indices,native_path):
    from episode import model
    from checks import checksum
    doc,p = verified(out,live=True)
    require(indices and len(set(indices))==len(indices) and all(0<=i<PLAN["n"] for i in indices),"index")
    jobs = [(p["partitions"]["dev"][i],i,"dev") for i in indices]
    originals = {}
    for name,tasks in blocks(p):
        if any(j in indices for _,j,_ in tasks):
            rows,_ = review(out/"games"/name,doc["interface"],tasks)
            originals.update({r["index"]:r for r in rows if r["index"] in indices})
    with checksum(native_path) as ck:
        actual,_ = play(dest,jobs,model(),doc["interface"],ck)
    for r in actual:
        require(clean_game(r)==clean_game(originals[r["index"]]),"replay drift")
        print("Reproduced",r["index"],r["seed"],r["result"],r["highest_floor"],r["trace"])


if __name__=="__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("action",choices=("qa","run","worker","replay"))
    a.add_argument("--out",type=Path,default=OUT)
    a.add_argument("--dest",type=Path,default=HOME/"qa")
    a.add_argument("--workers",type=int,default=2,choices=range(1,5))
    a.add_argument("--slot",type=int)
    a.add_argument("--native",type=Path)
    a.add_argument("--indices",type=int,nargs="+")
    args = a.parse_args()
    if args.action=="qa":
        qa(args.dest,args.native)
    if args.action=="run":
        launch(args.out,args.workers,args.native)
    if args.action=="worker":
        require(args.slot is not None and 0<=args.slot<args.workers,"worker index")
        worker(args.out,args.slot,args.workers,args.native)
    if args.action=="replay":
        replay(args.out,args.dest,args.indices,args.native)
