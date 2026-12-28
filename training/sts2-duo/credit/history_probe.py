"""Greedy diagnosis. Add only the existing count coefficient to no-history checkpoints."""
from base import OUT,PLAN,REPS,E,Path,require,load,dump,sha,digest,cases,validated,GATE
from audit import session,row_ids,eval_dir,timing
from records import read_rows
from assign import first_divergence,same_prefix
from effects import score,contrast
from stats_two import count,outcome
from behavior_two import move
from datetime import datetime,timezone
from collections import Counter
import argparse
import time

ARMS = ("paired_0","mc_0")
SPEC = dict(schema="credit-history-rescue/1",mode="greedy",arms=list(ARMS),reps=REPS,
    dev=[PLAN["preview"],PLAN["dev"]],weight=PLAN["revisit_weight"],training_updates=0,
    reason="Post-preview diagnostic. paired_0/4801 repeatedly opened and skipped in all 32 preview games.",
    intervention="At inference restore only w*prior local action count to no-history checkpoints. Rich history input stays zero.",
    rule="Run all registered greedy games including those that did not previously cap. Check first divergence is a repeated local menu.",
    cap=E["cap"],labels="Report resolved/unfinished transitions separately from deaths and confirmed wins.")


def plan(out):
    return dict(interface=load(out/"registration.json")["interface"],spec=SPEC,source=sha(__file__))


def register(out):
    validated(out,live=False)
    require(not list((out/"eval").glob("*/*/done.json")),"supplement must precede main evaluation")
    p = plan(out)
    (out/"history").mkdir(parents=True,exist_ok=False)
    dump(out/"history/registration.json",dict(utc=datetime.now(timezone.utc).isoformat(),
                                            identity=p,interface=digest(p)))
    print("Registered local history intervention",digest(p))


def validate(out):
    d = load(out/"history/registration.json")
    require(d["identity"]==plan(out) and d["interface"]==digest(d["identity"]),"history diagnostic drift")
    return d["interface"]


def cycle(r):
    if r["result"]!="decision_cap":
        return "complete"
    m = r["menu"]
    if len(m)<20:
        return "other_cap"
    tail = [move(t) for t in m[-20:]]
    # Count a loop only if the last 20 decisions alternate exactly between
    # opening and skip AND both screens match previous local tensor keys.
    history = {i:(n,c) for i,n,c in r["repeats"]}
    if (all(tail[i]==tail[i%2] for i in range(len(tail))) and
        GATE in tail[:2] and any(t.endswith("/SKIP") or t=="SKIP" for t in tail[:2]) and
        len({x["seat"] for x in m[-20:]})==1 and
        all(history.get(i,(0,0))[1]>0 for i in range(len(m)-20,len(m)))):
        return "open_skip_loop"
    return "other_cap"


def classify(base,augmented):
    totals = Counter()
    incidents = []
    for a,b in zip(base,augmented,strict=True):
        same_prefix(a,b)
        x,y = outcome(a),outcome(b)
        totals[f"{a['result']}_to_{b['result']}"]+=1
        totals["base_"+cycle(a)]+=1
        totals["new_"+cycle(b)]+=1
        totals["base_accepted"]+=a["accepted"]
        totals["new_accepted"]+=b["accepted"]
        f = first_divergence(a,b)
        if f is not None:
            i = next(i for i,(m,n) in enumerate(zip(a["menu"],b["menu"])) if m!=n)
            ra = next(t for t in a["repeats"] if t[0]==i)
            rb = next(t for t in b["repeats"] if t[0]==i)
            require(ra[1]==rb[1] and ra[1]>0 and ra[2]>rb[2],
                    "first change did not reduce previously accepted count")
            totals["verified_revisit"]+=1
            if x is None or y is None:
                incidents.append(dict(index=a["index"],seed=a["seed"],first=a["first"],step=i,
                    before=a["result"],after=b["result"],cycle=cycle(a),
                    prompt=a["menu"][i]["kind"],seat=a["menu"][i]["seat"],
                    a=move(a["menu"][i]),b=move(b["menu"][i]),old=ra[2],new=rb[2]))
    return dict(counts=dict(totals),incidents=incidents)


def run(out,workers,native):
    from experiment import collect,jobs,Meter,path
    from streams import Hosts
    from checks import checksum
    from audit_two import reconcile
    from residual import runtime,frozen,fixed,read_ema,Policy,fingerprint
    interface,panels = validated(out)
    key = validate(out)
    runtime()
    prior = frozen()
    with checksum(native) as ck:
        for arm in ARMS:
            for rep in REPS:
                name = f"{arm}-{rep}"
                d = out/"history"/name
                if (d/"done.json").is_file():
                    continue
                ref = eval_dir(out,name,"greedy")
                expected = load(ref/"done.json")
                model = path(out,arm,rep)/"final-ema.pt"
                require(sha(model)==load(model.with_name("final.json"))["ema"]["sha256"]
                        and sha(ref/"rows.json")==expected["rows_sha256"],"input drift")
                head = read_ema(model,interface,arm,rep)
                require(expected["ema"]==fingerprint(head),"history model drift")
                pi = Policy(prior,head,"count_only")
                req = jobs("dev",panels["dev"],PLAN["preview"],PLAN["dev"],"greedy")
                print("START",name,flush=True)
                tic = time.perf_counter()
                with Hosts(d/"hosts",workers) as pool, Meter(pool) as meter:
                    trials,speed = collect(pool,req,pi)
                fixed(prior)
                rows = [t.row for t in trials]
                delta = classify(read_rows(ref/"rows.json"),rows)
                dump(d/"rows.json",rows)
                doc = dict(interface=key,prior=fingerprint(prior.net),ema=fingerprint(head),
                           name=name,weight=PLAN["revisit_weight"],method="greedy",checksum=ck,
                           telemetry=meter.summary(),timing=speed,wall_s=time.perf_counter()-tic,
                           rows_sha256=sha(d/"rows.json"),summary=count(rows),change=delta,
                           utc=datetime.now(timezone.utc).isoformat(),counters=reconcile(d/"hosts",rows))
                dump(d/"done.json",doc)
                print("DONE",name,delta["counts"],flush=True)


def summarize(out,dest=None):
    key = validate(out)
    interface,panels = validated(out,live=False)
    totals,arms = Counter(),{}
    for arm in ARMS:
        groups,replicas,combined = [],[],Counter()
        for rep in REPS:
            name = f"{arm}-{rep}"
            ref = eval_dir(out,name,"greedy")
            d = out/"history"/name
            before,doc = load(ref/"done.json"),load(d/"done.json")
            require(doc["name"]==name and doc["method"]=="greedy" and
                    doc["interface"]==key and before["interface"]==interface and
                    doc["prior"]==PLAN["prior_actor"] and doc["ema"]==before["ema"] and
                    doc["weight"]==PLAN["revisit_weight"] and
                    doc["rows_sha256"]==sha(d/"rows.json") and before["rows_sha256"]==sha(ref/"rows.json"),
                    "history run metadata")
            a,b = read_rows(ref/"rows.json"),read_rows(d/"rows.json")
            row_ids(b,panels["dev"],PLAN["preview"],PLAN["dev"]-PLAN["preview"],"dev","greedy")
            timing(doc["timing"],b)
            totals.update(session(d,doc,b,key))
            changes = classify(a,b)
            require(digest(count(b))==digest(doc["summary"]) and changes==doc["change"],"summary mismatch")
            combined.update(changes["counts"])
            groups.append((rep,a,b))
            replicas.append(dict(rep=rep,original=score(a),restored=score(b),**changes))
        stat,_ = contrast(groups,"count")
        arms[arm]=dict(contrast=stat,total=dict(combined),runs=replicas)
    result = dict(interface=key,native=dict(totals),arms=arms)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"history.json",result)
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("register","run","audit"))
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--native",type=Path)
    cli.add_argument("--dest",type=Path)
    cli.add_argument("--workers",type=int,default=4,choices=range(1,9))
    a = cli.parse_args()
    if a.action=="register":
        register(a.out)
    elif a.action=="run":
        run(a.out,a.workers,a.native)
    else:
        x = summarize(a.out,a.dest)
        print(x["native"])
        for k,v in x["arms"].items():
            print(k,v["total"])
