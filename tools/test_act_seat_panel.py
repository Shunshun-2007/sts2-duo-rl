"""Check offline panel coverage, ordering, local resume, allowed fields and worker totals."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from act_base import require,atomic
from act_scores import clean
from act_seat_panel import N,BATCH,SCHEMA,blocks,read_block,local,verify,report,in_fresh_process


def once(path):
    global initialized
    require("initialized" not in globals(),"process initialization repeated")
    initialized = True
    with path.open("a") as file:
        file.write("one\n")


def reject(fn):
    try:
        fn()
    except RuntimeError:
        return
    raise RuntimeError("accepted invalid receipt")


def test():
    rows = [dict(index=i,trace=str(i),steps=5,boss=1,enter=int(i%2==1),both2=0,win=0) for i in range(N)]
    tag = dict(model="ready-both",indices=[0,1],live=False)
    proof = []
    for j,ref,g in blocks(tag,rows,N):
        clients = [dict(seat=i,calls=(2+i)*BATCH,projection_bytes=100,latency_ms_p50_p95_p99=[1,2,3])
                   for i in (0,1)]
        games = [dict(index=x["index"],trace=x["trace"],seats=[2,3]) for x in g]
        proof.append(dict(binding=ref,games=games,clients=clients,native=[clean(g)]))
    doc = dict(schema=SCHEMA,model=tag["model"],source="unittest",blocks=proof)
    def run(v):
        return verify(v,tag,rows,"unittest")
    stats = run(doc)
    require(stats==dict(calls=[2*N,3*N],ms=[(2,2)]*2,boss=N,enter=N//2,both=0),"aggregate counters")
    require(b"640/640" in report({tag["model"]:stats}),"display")
    from act_seat_report import compare,metrics,report as followup,LABELS
    starts = dict(zip(LABELS,([0,1],[2,3],[2,3]),strict=True))
    require(compare(starts)==4,"double counted replay")
    reject(lambda:compare(dict(starts,joint=[0,3])))
    reject(lambda:compare(dict(starts,**{"rest-combat":[3,2]})))
    summary = metrics(rows,stats["calls"],proof)
    require(summary["latency"]==[[1,2,3,2]]*2 and
            "9,600 步" in followup({k:summary for k in LABELS},2*N).decode(),"wrong follow-up latency")
    reject(lambda:metrics(rows,stats["calls"][::-1],proof))
    reject(lambda:list(blocks(tag,rows,1)))
    reject(lambda:list(blocks(tag,rows[::-1],N)))
    reject(lambda:run(dict(doc,blocks=proof[:-1])))
    reject(lambda:run(dict(doc,blocks=[proof[0],*proof[:-1]])))
    reject(lambda:run(dict(doc,source="other")))
    def tamper(name,key,value):
        bad = deepcopy(doc)
        bad["blocks"][-1][name][0][key] = value
        reject(lambda:run(bad))
    tamper("games","seats",[3,2])
    tamper("games","trace","wrong")
    tamper("games","index",3)
    tamper("clients","path","private")
    tamper("clients","seat",1)
    tamper("clients","latency_ms_p50_p95_p99",[1,2,float("inf")])
    tamper("native","teams",0)
    with TemporaryDirectory() as tmp:
        path = Path(tmp)/"started.txt"
        for _ in range(2):
            in_fresh_process(once,path)
        require(path.read_text().splitlines()==["one","one"] and "initialized" not in globals(),
                "reused parent interpreter")
        a = SimpleNamespace(out=Path(tmp),until=BATCH,action="run")
        base = a.out/"seat-panel"/tag["model"]/"block-000"
        for code in ("a","b"):
            folder = base/("twin-"+code)
            folder.mkdir(parents=True)
            atomic(folder/"proof.json",proof[0])
            if code=="a":
                require(local(a,tag,None,rows,None)==proof[:1],"did not resume checked block")
        reject(lambda:read_block(base,proof[0]["binding"],rows[:BATCH]))
    print("PASS seat coverage, resume, duplicate proofs, reordering, latencies and private fields")


if __name__=="__main__":
    test()
