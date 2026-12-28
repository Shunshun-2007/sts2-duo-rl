"""Exploratory 2x2 exchange of frozen heads on a separate development panel.
The loading order is fixed. The two card-related heads always move together."""
from base import (OUT,HOME,REPS,PLAN,Path,require,digest,load,dump,sha,validated,
                  make_panel,panel as main_panel,prior_panel,QA,label,OLD,HERE)
from exit_fit import new_panel as exit_panel
from loop_correction import panel as loop_panel
from audit import session,row_ids,timing
from assign import first_divergence,same_prefix
from stats_two import count
from effects import score,contrast,cluster,table
from records import read_rows
from audit_two import reconcile
from collections import Counter
from datetime import datetime,timezone
import time
import argparse

SOURCES = {"m":"mc_h","p":"paired_h"}
CELLS = ("mm","mp","pm","pp")
EDGES = {"cards_at_m":("mm","pm"),"cards_at_p":("mp","pp"),
         "route_at_m":("mm","mp"),"route_at_p":("pm","pp"),"total":("mm","pp")}
DESIGN = dict(schema="silent-duo-card-route-cross/1",namespace="sts2-115-duo-a10-crossover-01",
    origin="Post-primary greedy mechanism check. Designed after seeing route-head and training-credit contrasts. All EMA tensors locked before accessing new games.",
    source=SOURCES,conditions=list(CELLS),split="dev",start=PLAN["dev"],n=256,replicas=REPS,
    columns=["gate+pick","route"],method="greedy",root=831799,history="full",
    replication="Compare paired_h minus mc_h again using all 256 fresh development seeds, separate from initial evaluation.",
    attribution="Paired-policy minus MC-policy rates. Average each component change across both backgrounds. Disclose the two conditional changes, interaction, cap transitions, and per-replica means.",
    primary_test_episodes=0,selection="None. No cross-replica mixing, no fitting, no choosing models from this check.")


def panel():
    obj = make_panel(DESIGN["namespace"],1,DESIGN["n"],1)
    seeds = {s for seq in obj["partitions"].values() for s in seq}
    prev = load(OLD/"revisit/registration.json")["plan"]
    other = [main_panel(),prior_panel(),exit_panel(),loop_panel(),
             make_panel(prev["fresh"],1,prev["fresh_n"],1)]
    other.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    for a in other:
        require(seeds.isdisjoint(s for seq in a["partitions"].values() for s in seq),"overlap")
    require(len(seeds)==DESIGN["n"]+2 and seeds.isdisjoint(label(x) for x in QA)
            and "9CRED1T28A10" not in seeds,"unexpected seed overlap")
    return obj


def seeds():
    # This deliberately advances the prefix and seat scheduler beyond dev 0:288.
    return [None]*DESIGN["start"]+panel()["partitions"]["dev"]


def spec(out):
    interface,_ = validated(out,live=False)
    models = {}
    for rep in REPS:
        for src in SOURCES.values():
            name = f"{src}-{rep}"
            d = out/"train"/name
            f = load(d/"final.json")
            ema = f["ema"]
            require(f["interface"]==interface and ema["sha256"]==sha(d/"final-ema.pt"),"model drift")
            models[name] = dict(sha=ema["sha256"],ema=ema["fingerprint"])
    return dict(parent=interface,plan=DESIGN,models=models,panel=panel()["sha256"],source=sha(__file__))


def register(out):
    identity = spec(out)
    d = out/"cross"
    d.mkdir(parents=True,exist_ok=False)
    dump(d/"registration.json",dict(identity=identity,interface=digest(identity),
                                    utc=datetime.now(timezone.utc).isoformat()))
    print("Registered",digest(identity),identity["panel"])


def registry(out):
    d = load(out/"cross/registration.json")
    require(d["identity"]==spec(out) and d["interface"]==digest(d["identity"]),"cross study drift")
    return d["interface"],d["identity"]


def origins(cell,rep):
    require(cell in CELLS and rep in REPS,"unknown configuration")
    return [f"{SOURCES[x]}-{rep}" for x in (cell[0],cell[0],cell[1])]


def combination(out,identity,cell,rep):
    from residual import read_ema,fingerprint,Adapter
    names = origins(cell,rep)
    source = {}
    for name in sorted(set(names)):
        src = name.rsplit("-",1)[0]
        source[name] = read_ema(out/"train"/name/"final-ema.pt",identity["parent"],src,rep)
        require(fingerprint(source[name])==identity["models"][name]["ema"],"source drift")
    net = Adapter(rep)
    for i,key in enumerate(names):
        net.heads[i].load_state_dict(source[key].heads[i].state_dict(),strict=True)
    net.eval().requires_grad_(False)
    actual = [fingerprint(h) for h in net.heads]
    expected = [fingerprint(source[k].heads[i]) for i,k in enumerate(names)]
    require(actual==expected,"bad weight splice")
    fp = fingerprint(net)
    if cell[0]==cell[1]:
        require(fp==identity["models"][names[0]]["ema"],"same-source actor mismatch")
    return net,dict(sources=names,parts=actual,actor=fp)


def run(out,workers,native):
    from experiment import Meter,collect
    from residual import runtime,frozen,fixed,Policy,fingerprint
    from streams import Task,Hosts
    from checks import checksum
    validated(out)
    key,identity = registry(out)
    runtime()
    prior = frozen()
    tasks = [Task(s,i,"dev","greedy",DESIGN["root"])
             for i,s in enumerate(panel()["partitions"]["dev"],DESIGN["start"])]
    with checksum(native) as ck:
        for rep in REPS:
            for cell in CELLS:
                d = out/"cross"/f"{cell}-{rep}"
                if (d/"done.json").exists():
                    continue
                net,source = combination(out,identity,cell,rep)
                actor = Policy(prior,net,"full")
                start = time.perf_counter()
                print("START",rep,cell,flush=True)
                with Hosts(d/"hosts",workers) as pool, Meter(pool) as meter:
                    games,speed = collect(pool,tasks,actor)
                fixed(prior)
                rows = [g.row for g in games]
                require(fingerprint(net)==source["actor"] and actor.calls==speed["events"],"actor drift")
                dump(d/"rows.json",rows)
                obj = dict(interface=key,cell=cell,rep=rep,weights=source,prior=fingerprint(prior.net),
                           checksum=ck,timing=speed,telemetry=meter.summary(),counters=reconcile(d/"hosts",rows),
                           summary=count(rows),wall_s=time.perf_counter()-start,
                           utc=datetime.now(timezone.utc).isoformat(),rows_sha256=sha(d/"rows.json"))
                dump(d/"done.json",obj)
                print("DONE",rep,cell,obj["summary"]["wins"],"caps",obj["summary"]["capped"],flush=True)


def terms(mm,mp,pm,pp):
    route = .5*((mp-mm)+(pp-pm))
    cards = .5*((pm-mm)+(pp-mp))
    total = pp-mm
    require(route+cards==total,"attribution accounting")
    return dict(cards=cards,route=route,interaction=pp-pm-mp+mm,total=total)


def summarize(out,dest=None):
    key,identity = registry(out)
    deck = seeds()
    counters,stats = Counter(),{}
    effects = {k:[] for k in EDGES}
    groups = {k:[] for k in ("cards","route","interaction","total")}
    ledger = []
    for rep in REPS:
        maps,weights = {},{}
        for cell in CELLS:
            d = out/"cross"/f"{cell}-{rep}"
            doc = load(d/"done.json")
            rows = read_rows(d/"rows.json")
            w = doc["weights"]
            require(doc["prior"]==PLAN["prior_actor"] and doc["cell"]==cell and doc["rep"]==rep and
                    doc["rows_sha256"]==sha(d/"rows.json") and w["sources"]==origins(cell,rep),"cell drift")
            if cell[0]==cell[1]:
                require(w["actor"]==identity["models"][w["sources"][0]]["ema"],"actor drift")
            weights[cell]=w
            row_ids(rows,deck,DESIGN["start"],DESIGN["n"],"dev","greedy")
            timing(doc["timing"],rows)
            counters.update(session(d,doc,rows,key))
            require(digest(doc["summary"])==digest(count(rows)),"counts drift")
            stats[f"{cell}-{rep}"] = score(rows)
            maps[cell] = rows
        for cell in CELLS:
            require(weights[cell]["parts"]==weights[cell[0]*2]["parts"][:2]+weights[cell[1]*2]["parts"][2:],
                    "source assignment drift")
        for k,(x,y) in EDGES.items():
            for a,b in zip(maps[x],maps[y],strict=True):
                same_prefix(a,b)
                f = first_divergence(a,b)
                if k.startswith("route"):
                    require(f in (2,None),"non-route first change")
                elif k.startswith("cards"):
                    require(f in (0,1,None),"non-card first change")
                else:
                    require(f in (0,1,2,None),"changed nontarget")
            effects[k].append((rep,maps[x],maps[y]))
        local = []
        for team in zip(*(maps[c] for c in CELLS),strict=True):
            y = {k:int(r["wins"]==2) for k,r in zip(CELLS,team)}
            t = terms(**y)
            local.append(t)
            ledger.append(dict(rep=rep,index=team[0]["index"],seed=team[0]["seed"],**y,**t,
                  **{k+"_result":r["result"] for k,r in zip(CELLS,team)}))
        for k in groups:
            groups[k].append([v[k] for v in local])
    comp = {k:contrast(g,"route" if k.startswith("route") else "cards")[0] for k,g in effects.items()}
    estimates = {k:cluster(v) for k,v in groups.items()}
    require(estimates["total"]==comp["total"]["delta"],"direct contrast drift")
    result = dict(interface=key,native=dict(counters),config=DESIGN,scores=stats,
                  direct=comp,estimates=estimates)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        table(dest/"cross.csv",ledger)
        dump(dest/"cross.json",result)
    return result


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("register","run","audit","weights"))
    ap.add_argument("--out",type=Path,default=OUT)
    ap.add_argument("--native",type=Path)
    ap.add_argument("--workers",type=int,choices=range(1,9),default=4)
    ap.add_argument("--dest",type=Path)
    opt = ap.parse_args()
    if opt.action=="register":
        register(opt.out)
    elif opt.action=="run":
        run(opt.out,opt.workers,opt.native)
    elif opt.action=="audit":
        obj = summarize(opt.out,opt.dest)
        print("Audited",obj["native"])
        for k,v in obj["estimates"].items():
            print(k,v["mean"],v["lo"],v["hi"])
    else:
        _,specification = registry(opt.out)
        for rep in REPS:
            for cell in CELLS:
                _,weights = combination(opt.out,specification,cell,rep)
                doc = opt.out/"cross"/f"{cell}-{rep}"/"done.json"
                if doc.exists():
                    require(load(doc)["weights"]==weights,"registered composition drift")
                print(cell,rep,weights["actor"])
