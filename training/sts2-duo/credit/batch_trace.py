"""Reproduce a greedy dev batch without changing the registered policy or sampler.
The annotation callback reads scores only after the policy has made its decision."""
from base import OUT,HOME,PLAN,Path,require,dump,load,validated,cases,sha
from records import read_rows
from audit_two import reconcile
import argparse
import hashlib


def run(out,dest,names,i,native):
    from experiment import deployment,jobs,collect
    from streams import Hosts
    from residual import runtime,frozen,fixed,fingerprint
    from checks import checksum
    from battle import record_observation
    from revisit import local_key
    from menu import A,T,C,Verb
    from play import compare
    import numpy as np
    interface,parts = validated(out)
    runtime()
    base = frozen()
    j = (i//32)*32
    require(PLAN["preview"]<=j<PLAN["dev"],"index")
    tasks = jobs("dev",parts["dev"],j,j+32,"greedy")
    dest.mkdir(parents=True,exist_ok=False)
    with checksum(native) as ck:
        for name in names:
            src = out/"eval"/"greedy"/name
            doc = load(src/"done.json")
            where = dest/name
            orig = read_rows(src/"rows.json")[j-PLAN["preview"]:j+32-PLAN["preview"]]
            spec = next(x for x in cases() if x[0]==name)
            actor,model = deployment(out,spec,base,interface)
            n = doc["counters"]["hosts"]
            require(doc["rows_sha256"]==sha(src/"rows.json") and model==doc["ema"]
                    and doc["interface"]==interface,"source drift")
            marks,context = [],{}
            def policy(qs):
                context.clear()
                width = max(len(q.view.cats) for q in qs)
                for slot,q in enumerate(qs):
                    context[id(q)]=(len(qs),width,slot)
                return actor(qs)
            def note(frame,seat,v,bind,z,stage,job,q,choices):
                if job.index!=i or stage!=2:
                    return
                h = hashlib.sha256()
                record_observation(h,frame)
                selected = int(z.argmax())
                opts = []
                for ix in bind:
                    a = frame.actions[ix]
                    t,r = int(a[A.SRC_TABLE]),int(a[A.SRC_ROW])
                    option = dict(verb=Verb(int(a[A.VERB])).name,target=int(a[A.TGT_ROW]),
                                  native=int(ix),source=[t,r])
                    if t==T.CARDS and r>=0:
                        c = frame.table(t)[r]
                        option.update(card=pool.hosts[0].vocab.name("card",int(c[C.CARD_ID])),
                                      upgrade=int(c[C.UPGRADE_LEVEL]),pos=int(c[C.POS]))
                    opts.append(option)
                marks.append(dict(step=int(frame.step_id),seat=int(seat),view=local_key(v).hex(),
                                  frame=h.hexdigest(),batch=list(context[id(q)]),selected=selected,
                                  choices=opts,logits=z.tolist(),kind=int(frame.kind)))
            print("Replay batch",name,j,j+32,n,"hosts",flush=True)
            with Hosts(where/"hosts",n) as pool:
                trials,speed = pool.collect(tasks,policy,audit=note)
            fixed(base)
            rows = [t.row for t in trials]
            require(actor.calls==speed["events"],"extra inference")
            ok = all(x["trace"]==y["trace"] for x,y in zip(orig,rows,strict=True))
            dump(where/"replay.json",dict(interface=interface,prior=fingerprint(base.net),actor=model,
                 case=name,method="greedy",index=i,range=[j,j+32],marks=marks,match=ok,rows=rows,
                 timing=speed,checksum=ck,counters=reconcile(where/"hosts",rows)))
            require(ok,"did not reproduce original batch")
            err = max(compare(y,x) for x,y in zip(orig,rows,strict=True))
            print("Reproduced",name,len(rows),len(marks),"max menu error",err,flush=True)
    a,b = [load(dest/n/"replay.json")["marks"] for n in names]
    for x,y in zip(a,b):
        if x["selected"]!=y["selected"] or x["frame"]!=y["frame"]:
            for m in (x,y):
                print(m,flush=True)
            break


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--dest",type=Path,required=True)
    ap.add_argument("--native",type=Path)
    ap.add_argument("--index",type=int,default=77)
    ap.add_argument("--cases",nargs=2,default=["count_only-4803","paired_h-4803"])
    opt = ap.parse_args()
    run(opt.out,opt.dest,opt.cases,opt.index,opt.native)
