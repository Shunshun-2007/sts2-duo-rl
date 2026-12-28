"""Check sensitivity to float32 batching. Re-evaluate all primary conditions,
route removal and new-history removal without padding or cross-lane inference."""
from base import OUT,HOME,PLAN,REPS,E,Path,load,dump,require,cases,digest,sha,validated
from assign import same_prefix,first_divergence
from audit import session,row_ids,timing
from audit_two import reconcile
from stats_two import count
from effects import contrast,score,table
from records import read_rows
from datetime import datetime,timezone
from collections import Counter
import time
import argparse

PAIRS = {"credit_h":("mc_h","paired_h"),"learn_h":("frozen_h","paired_h"),
         "rich_history":("count_only","paired_h"),"route":("no_route","paired_h")}
CASES = [x for x in cases() if x[0]=="frozen_h" or x[0].rsplit("-",1)[0] in
         ("mc_h","paired_h","count_only","no_route")]
SPEC = dict(schema="duo-canonical-shape/1",
     trigger="One count_only vs paired_h native action-index mismatch in greedy dev at 77.",
     purpose="Post-run numerical sensitivity check. Never overwrite, discard, repair or select primary episodes.",
     mode="greedy",conditions=[x[0] for x in CASES],comparisons={k:list(v) for k,v in PAIRS.items()},
     dev=[PLAN["preview"],PLAN["dev"]],policy="One unpadded query per CPU forward at every step. Parallel host IO only.",
     outcome="Report every native hash change, decision changes, team outcome changes and full paired contrasts.")


def spec(out):
    parent,_ = validated(out,live=False)
    refs = {}
    for name,*_ in CASES:
        d = out/"eval/greedy"/name
        log = load(d/"done.json")
        require(log["interface"]==parent and sha(d/"rows.json")==log["rows_sha256"],"reference drift")
        refs[name]=dict(ema=log["ema"],rows=log["rows_sha256"])
    return dict(parent=parent,source=sha(__file__),spec=SPEC,reference=refs)


def register(out):
    q = spec(out)
    d = out/"single"
    d.mkdir(parents=True,exist_ok=False)
    dump(d/"registration.json",dict(identity=q,interface=digest(q),utc=datetime.now(timezone.utc).isoformat()))
    print("Registered",digest(q),len(CASES))


def registry(out):
    doc = load(out/"single/registration.json")
    require(doc["identity"]==spec(out) and doc["interface"]==digest(doc["identity"]),"single check drift")
    return doc["interface"],doc["identity"]


class Single:
    """No padding, no dummy choices, no repeated evaluation of ambiguous scores."""
    def __init__(self,policy):
        self.model = policy
        self.forwards = 0

    @property
    def calls(self):
        return self.model.calls

    def __call__(self,qs):
        output = []
        for q in qs:
            z, = self.model([q])
            self.forwards+=1
            output.append(z)
        return output


def compare(previous,rows):
    changes = []
    for x,y in zip(previous,rows,strict=True):
        require(all(x[k]==y[k] for k in ("index","seed","priority","split","opening","method")),"start drift")
        if x["trace"]!=y["trace"]:
            changes.append(dict(seed=x["seed"],index=x["index"],old=x["trace"],new=y["trace"],
                     battle1=x["first"]!=y["first"],menu=x["menu"]!=y["menu"],
                     result=x["result"]!=y["result"],hp=x["end_hp"]!=y["end_hp"],
                     old_result=x["result"],new_result=y["result"]))
        else:
            require(all(x[k]==y[k] for k in ("first","result","menu","end_hp","counts","b2_decks")),
                    "same native hash with different outcome")
    return changes


def run(out,workers,native):
    from experiment import deployment,Meter,collect,jobs
    from residual import runtime,frozen,fixed,fingerprint
    from streams import Hosts
    from checks import checksum
    key,s = registry(out)
    parent,panels = validated(out)
    runtime()
    prior = frozen()
    req = jobs("dev",panels["dev"],*SPEC["dev"],"greedy")
    with checksum(native) as ck:
        for case in CASES:
            name = case[0]
            d = out/"single"/name
            if (d/"done.json").exists():
                continue
            old = read_rows(out/"eval/greedy"/name/"rows.json")
            policy,ema = deployment(out,case,prior,parent)
            require(ema==s["reference"][name]["ema"],"weight drift")
            actor = Single(policy)
            print("START",name,flush=True)
            start = time.perf_counter()
            with Hosts(d/"hosts",workers) as pool, Meter(pool) as meter:
                games,speed = collect(pool,req,actor)
            fixed(prior)
            rows = [g.row for g in games]
            require(speed["events"]==actor.calls==actor.forwards,"wrong call count")
            changes = compare(old,rows)
            dump(d/"rows.json",rows)
            obj = dict(interface=key,name=name,ema=ema,prior=fingerprint(prior.net),forwards=actor.forwards,
                       checksum=ck,timing=speed,telemetry=meter.summary(),counters=reconcile(d/"hosts",rows),
                       summary=count(rows),changes=changes,wall_s=time.perf_counter()-start,
                       utc=datetime.now(timezone.utc).isoformat(),rows_sha256=sha(d/"rows.json"))
            dump(d/"done.json",obj)
            print("DONE",name,obj["summary"]["wins"],"hash changes",len(changes),
                  "result changes",sum(m["result"] for m in changes),flush=True)


def summarize(out,dest=None):
    key,s = registry(out)
    _,panels = validated(out,live=False)
    data,summary = {},{}
    diffs = []
    counters = Counter()
    for case in CASES:
        name = case[0]
        d = out/"single"/name
        doc = load(d/"done.json")
        require(doc["rows_sha256"]==sha(d/"rows.json") and doc["name"]==name and
                doc["prior"]==PLAN["prior_actor"] and doc["ema"]==s["reference"][name]["ema"]
                and doc["forwards"]==doc["timing"]["events"],"deployment drift")
        rows = read_rows(d/"rows.json")
        old = read_rows(out/"eval/greedy"/name/"rows.json")
        row_ids(rows,panels["dev"],SPEC["dev"][0],SPEC["dev"][1]-SPEC["dev"][0],"dev","greedy")
        timing(doc["timing"],rows)
        counters.update(session(d,doc,rows,key))
        changes = compare(old,rows)
        require(changes==doc["changes"] and digest(count(rows))==digest(doc["summary"]),"sensitivity drift")
        diffs.extend(dict(case=name,**m) for m in changes)
        summary[name] = dict(old=count(old)["wins"],new=doc["summary"]["wins"],caps=doc["summary"]["capped"],
                             different_hashes=len(changes),changed_results=sum(m["result"] for m in changes),
                             forwards=doc["forwards"],sampling_s=doc["timing"]["wall_s"])
        data[name]=rows
    comparisons = {}
    for k,(left,right) in PAIRS.items():
        groups = [(rep,data[left if left=="frozen_h" else f"{left}-{rep}"],
                   data[f"{right}-{rep}"]) for rep in REPS]
        for rep,a,b in groups:
            for x,y in zip(a,b,strict=True):
                same_prefix(x,y)
                first_divergence(x,y)  # Strict. No exception for any unpadded comparison.
        comparisons[k]=contrast(groups,k)[0]
    result = dict(native=dict(counters),interface=key,config=SPEC,changes=diffs,contrasts=comparisons,summary=summary)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"single.json",result)
        table(dest/"single.csv",[dict(case=k,**v) for k,v in summary.items()])
    return result


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("register","run","audit"))
    ap.add_argument("--native",type=Path)
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--dest",type=Path)
    ap.add_argument("--workers",type=int,choices=range(1,9),default=2)
    opt = ap.parse_args()
    if opt.action=="register":
        register(opt.out)
    elif opt.action=="run":
        run(opt.out,opt.workers,opt.native)
    else:
        obj = summarize(opt.out,opt.dest)
        print(obj["native"],"hash changes",len(obj["changes"]))
        for k,c in obj["contrasts"].items():
            print(k,c["delta"])
