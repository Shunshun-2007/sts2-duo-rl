"""Replay a registered decision trace or run a fresh, explicitly unscored demo."""
from base import (validated,cases,OUT,PLAN,E,FAMILIES,Path,require,dump,load,
                  panel,prior_panel,HERE,OLD,make_panel,QA,REPS,sha)
from duo_eval import wire_id
from residual import runtime,frozen,fixed,fingerprint
from experiment import deployment,collect
from streams import Task,Hosts
from checks import checksum
from audit_two import reconcile
from records import read_rows
from exit_fit import ARM_NAMES,Extra,validate as validate_delta,new_panel
from exit_study import checked_fit
from loop_correction import delta_for,panel as loop_panel
from crossover import panel as cross_panel
from behavior_two import move,features
import argparse
import numpy as np


def fresh(seed):
    code = wire_id(seed)
    require(code not in QA,"QA reserved")
    old = load(OLD/"revisit/registration.json")["plan"]
    panels = [panel(),prior_panel(),make_panel(old["fresh"],1,old["fresh_n"],1),
              new_panel(),loop_panel(),cross_panel()]
    panels.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    for p in panels:
        require(not any(seed in q for q in p["partitions"].values()),"reserved panel seed")


def compare(row,record):
    # Single-row CPU and padded CPU matrices can differ in the last floating
    # bits. Require identical events, action selections and native trace.
    ignore = {"wall_s","opening_s","lane","episode","targets"}
    require(row.keys()==record.keys() and all(row[k]==record[k] for k in row if k not in ignore),
            "trace or action mismatch")
    worst = 0.
    for a,b in zip(row["targets"],record["targets"],strict=True):
        require(a[:2]==b[:2] and a[3]==b[3],"changed target or prior action")
        worst = max(worst,abs(a[2]-b[2]))
    require(worst<3.e-5,"log probability drift")
    return worst


def play(args):
    interface,parts = validated(args.out)
    runtime()
    prior = frozen()
    spec = next(k for k in cases() if k[0]==args.case)
    pi,ema = deployment(args.out,spec,prior,interface)
    delta = None
    if args.calibrated or args.loop_erased:
        require(args.seed is not None and spec[1] in ARM_NAMES and spec[3]=="full",
                "use the calibrated variant only for fresh paired_h or mc_h demos")
        fit = checked_fit(args.out,spec[1],spec[2],ema,validate_delta(args.out))
        delta = delta_for(args.out,args.case) if args.loop_erased else fit["delta"]
        pi = Extra(pi,delta)
    record = None
    if args.seed is None:
        i = args.index
        require(PLAN["preview"]<=i<PLAN["dev"],"index must be from the matched dev panel")
        folder = args.out/"eval"/args.method/args.case
        doc = load(folder/"done.json")
        require(doc["rows_sha256"]==sha(folder/"rows.json") and doc["ema"]==ema and
                doc["interface"]==interface,"archived deployment drift")
        record = read_rows(folder/"rows.json")[i-PLAN["preview"]]
        job = Task(parts["dev"][i],i,"dev",args.method,E["sampler"])
    else:
        fresh(args.seed)
        job = Task(args.seed,args.priority,"qa",args.method,88291)

    args.dest.mkdir(parents=True,exist_ok=False)
    observed = []
    def trace(frame,seat,v,b,z,stage,task,q,choices):
        if stage!=1 or q.family<0:
            return
        x = z-np.logaddexp.reduce(z)
        observed.append(dict(family=FAMILIES[q.family],seat=seat,choices=choices,
                         repeats=q.hist[:,0].tolist(),local_history=q.hist[0,3:].tolist(),
                         prior_with_count=q.frozen.tolist(),residual=(z-q.frozen).tolist(),
                         softmax=np.exp(x).tolist()))

    with checksum(args.native) as native, Hosts(args.dest/"hosts",1) as pool:
        trial,timing = pool.collect([job],pi,audit=trace)
    fixed(prior)
    r = trial[0].row
    require(pi.calls==r["accepted"] and len(observed)==len(r["targets"]),"inference count")
    for o,(i,f,lp,ref) in zip(observed,r["targets"],strict=True):
        m = r["menu"][i]
        require(o["seat"]==m["seat"] and o["choices"]==m["choices"],"stale observation")
        o.update(menu=i,selected=m["selected"],unchanged_head=ref)
    error = compare(r,record) if record is not None else None
    typ = "replay" if record is not None else "unscored-demo"
    data = dict(type=typ,case=args.case,method=args.method,interface=interface,ema=ema,calibrated_delta=delta,
                calibration="erased" if args.loop_erased else ("last" if args.calibrated else None),
                prior=fingerprint(prior.net),counters=reconcile(args.dest/"hosts",[r]),
                checksum=native,timing=timing,max_logp_difference=error,row=r,details=observed)
    dump(args.dest/"game.json",data)
    print(typ,args.case,args.method,r["seed"],"trace",r["trace"])
    for j,b in enumerate(r["starts"]):
        print("Battle",j+1,"floor",b["floor"],"HP",b["hp"],b["enemies"])
    for m in r["menu"][:48]:
        print("Floor",m["floor"],"seat",m["seat"]+1,m["kind"],move(m))
    if len(r["menu"])>48:
        print("Remaining decisions in game.json")
    print("Result",r["result"],"end HP",r["end_hp"],"max logp difference",error)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,default=OUT)
    arg.add_argument("--case",choices=[x[0] for x in cases()],default="paired_h-4801")
    arg.add_argument("--method",choices=E["modes"],default="greedy")
    arg.add_argument("--dest",type=Path,required=True)
    arg.add_argument("--native",type=Path)
    arg.add_argument("--priority",type=int,choices=(0,1),default=0)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--calibrated",action="store_true")
    mode.add_argument("--loop-erased",action="store_true")
    group = arg.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed")
    group.add_argument("--index",type=int)
    play(arg.parse_args())
