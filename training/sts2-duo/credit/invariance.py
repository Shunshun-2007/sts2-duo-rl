"""Post-fit QA of all final checkpoints on identical legal, held-out observations.
Alternate networks are scored only after the emitting run is complete."""
from base import (PLAN,REPS,ARMS,OUT,FAMILIES,Path,load,dump,require,validated,QA,label,sha)
from experiment import path,mode
from residual import Policy,runtime,frozen,fixed,read_ema,fingerprint
from streams import Hosts,Task,Local
from audit_two import reconcile
from checks import checksum
from qa_two import redacted,swap,project,project_menu
from collections import Counter,defaultdict
import numpy as np
import argparse


def run(out,dest,native,workers):
    key,_ = validated(out)
    runtime()
    prior = frozen()
    dest.mkdir(parents=True,exist_ok=False)
    # Collect one native trajectory per QA seed with a frozen actor.
    # QA indices are never in training, validation or test panels.
    tasks = [Task(label(QA[i]),i,"qa","sample",63555) for i in range(48,64)]
    probes,seen = [],Counter()
    def observe(f,seat,v,b,z,stage,job,q,choices):
        tag = (stage,q.family,seat)
        if seen[tag]>=6:
            return
        seen[tag]+=1
        def project_for(g,i):
            return project_menu(g,i,mend) if stage==1 else project(g,i)
        variants = []
        for frame,s in ((f,seat),(redacted(f,seat),seat),(swap(f),1-seat)):
            local,bind = project_for(frame,s)
            require(len(bind)==len(b) and all(np.array_equal(getattr(v,k),getattr(local,k))
                    for k in ("cats","nums","public")),"projection changed")
            variants.append(Local(local,stage,s,q.kind,q.family,q.active,q.hist))
        probes.append(variants)

    with checksum(native) as ck,Hosts(dest/"hosts",workers) as pool:
        mend = pool.hosts[0].mend
        games,speed = pool.collect(tasks,Policy(prior,None,"full"),audit=observe)
    rows = [g.row for g in games]
    counts = reconcile(dest/"hosts",rows)
    require(all(seen[(s,-1,j)] for s in (0,2) for j in (0,1)) and
            all(seen[(1,f,j)] for f in range(3) for j in (0,1)),"missing QA coverage")
    tests = {}
    for arm in ARMS:
        for rep in REPS:
            src = path(out,arm,rep)
            require(sha(src/"final-ema.pt")==load(src/"final.json")["ema"]["sha256"],
                    "wrong final model")
            head = read_ema(src/"final-ema.pt",key,arm,rep)
            actor = Policy(prior,head,mode(arm))
            frozen_menu = Policy(prior,None,mode(arm))
            checks = Counter()
            max_err = 0.
            for group in probes:
                q = group[0]
                single = actor([q])[0]
                old = frozen_menu([q])[0]
                for variant in group[1:]:
                    require(np.array_equal(single,actor([variant])[0]),"hidden field or seat drift")
                    checks["mutations"]+=1
                if q.stage!=1:
                    require(np.array_equal(single,prior([q])[0]),"frozen combat mismatch")
                    checks["battle1" if q.stage==0 else "battle2"]+=1
                elif q.family<0:
                    require(np.array_equal(single,old),"non-target menu changed")
                    checks["other"]+=1
                else:
                    require(np.array_equal(single[~q.active],old[~q.active]),"non-target score moved")
                    family = FAMILIES[q.family]
                    restored = Policy(prior,head,"no_"+family if ARMS[arm]["history"] else "none")
                    if ARMS[arm]["history"]:
                        require(np.array_equal(restored([q])[0],old),"head removal")
                    checks[family+"_tested"]+=1
                    checks[family+"_changed"]+=int(not np.array_equal(single,old))
                    zero = Local(q.view,1,q.seat,q.kind,q.family,q.active,np.zeros_like(q.hist))
                    if not ARMS[arm]["history"]:
                        require(np.array_equal(single,actor([zero])[0]),"no-history dependence")
                    else:
                        rich = Policy(prior,head,"count_only")
                        checks["rich_changes"]+=int(not np.array_equal(single,rich([q])[0]))
                batched = actor([q,probes[-1][0],probes[0][0]])[0]
                max_err = max(max_err,float(np.abs(single-batched).max()))
            require(max_err<4.e-5 and all(checks[f+"_changed"]>0 for f in FAMILIES),
                    "inactive residual or batch sensitivity")
            if ARMS[arm]["history"]:
                require(checks["rich_changes"]>0,"new history input inactive")
            fixed(prior)
            name = f"{arm}-{rep}"
            tests[name]=dict(prior=fingerprint(prior.net),ema=fingerprint(head),
                             checks=dict(checks),max_batch_error=max_err)
            print(name,checks["battle1"],checks["battle2"],checks["rich_changes"],max_err,flush=True)
    dump(dest/"invariance.json",dict(interface=key,tests=tests,rows=rows,counters=counts,
                                  speed=speed,checksum=ck))
    print("Verified",len(tests),"models on",len(probes),"QA prompts",counts)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,default=OUT)
    arg.add_argument("--dest",type=Path,required=True)
    arg.add_argument("--native",type=Path)
    arg.add_argument("--workers",type=int,default=2,choices=range(1,9))
    run(**vars(arg.parse_args()))
