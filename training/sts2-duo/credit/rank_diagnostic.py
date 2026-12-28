"""Reproduce the rejected rank group with the same workers and preserve the raw rows
before asking why a native action index changed. Never substitute a game outcome."""
from base import OUT,Path,PLAN,validated,load,dump,cases,require,sha
from audit_two import reconcile
from collections import Counter
from datetime import datetime,timezone
import argparse


def replay(out,library):
    from rank_probe import Reorder,rank_coupling,validate
    from experiment import deployment,Meter,jobs
    from residual import runtime,frozen,fixed
    from streams import Hosts
    from checks import checksum
    from batch_trace import run as ordinary
    from battle import record_observation
    from revisit import local_key
    from menu import T,A,C,Verb
    import hashlib,time
    interface,panels = validated(out)
    identity = validate(out)
    runtime()
    prior = frozen()
    name = "paired_h-4803"
    case = next(x for x in cases() if x[0]==name)
    folder = out/"rank-check"
    rejected = out/"rank/greedy"/name
    old = load(out/"eval/greedy"/name/"rows.json")
    req = jobs("dev",panels["dev"],PLAN["preview"],PLAN["dev"],"greedy")
    actor,ema = deployment(out,case,prior,interface)
    re = Reorder(actor)
    positions = {}
    def policy(qs):
        positions.clear()
        for i,q in enumerate(qs):
            positions[id(q)]=[len(qs),max(len(r.view.cats) for r in qs),i]
        return re(qs)
    marks = []
    def note(frame,seat,v,bind,z,stage,job,q,choices):
        if stage!=2 or job.index!=77:
            return
        h = hashlib.sha256()
        record_observation(h,frame)
        opts = []
        for ix in bind:
            a = frame.actions[ix]
            t,r = int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
            option = dict(verb=Verb(int(a[A.VERB])).name,target=int(a[A.TGT_ROW]),native=int(ix),source=[t,r])
            if t==T.CARDS and r>=0:
                c = frame.table(t)[r]
                option.update(card=pool.hosts[0].vocab.name("card",int(c[C.CARD_ID])),
                              upgrade=int(c[C.UPGRADE_LEVEL]),pos=int(c[C.POS]))
            opts.append(option)
        marks.append(dict(step=int(frame.step_id),seat=int(seat),view=local_key(v).hex(),
              frame=h.hexdigest(),batch=positions[id(q)],selected=int(z.argmax()),choices=opts,
              logits=z.tolist(),kind=int(frame.kind)))
    print("Reproducing",name,flush=True)
    start = time.perf_counter()
    with checksum(library) as ck,rank_coupling(re.probes),Hosts(folder/"hosts",4) as pool,Meter(pool) as meter:
        games,speed = pool.collect(req,policy,audit=note)
    fixed(prior)
    rows = [g.row for g in games]
    require(re.calls==speed["events"],"duplicated decision")
    dump(folder/"rows.json",rows)
    dump(folder/"marks.json",marks)
    discrepancies = [(x["index"],x["trace"],y["trace"],x["result"],y["result"]) for x,y in
        zip(rows,old,strict=True) if x["menu"]==y["menu"] and x["trace"]!=y["trace"]]
    print("Divergences",discrepancies,flush=True)
    counts = reconcile(folder/"hosts",rows)
    first = reconcile(rejected/"hosts",rows)
    require(counts==first,"cannot reproduce per-lane native counters")
    from stats_two import count
    doc = dict(name=name,method="greedy",ema=ema,prior=PLAN["prior_actor"],interface=identity["interface"],
            utc=datetime.now(timezone.utc).isoformat(),checksum=ck,wall_s=time.perf_counter()-start,
            timing=speed,telemetry=meter.summary(),summary=count(rows),probes=dict(re.probes),
            counters=counts,rejected_counts=first,discrepancies=discrepancies,rows_sha256=sha(folder/"rows.json"),
            marks_sha256=sha(folder/"marks.json"))
    dump(folder/"done.json",doc)
    print("Matched both sets of native counters",counts,doc["summary"]["wins"],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--native",type=Path)
    a = p.parse_args()
    replay(a.out,a.native)
