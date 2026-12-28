"""Auxiliary target ablation on exactly the same train games. Compute an
offline chronologically loop-erased path per seat over projected menu states.
The evaluation actor is the original model plus one fitted count coefficient."""
from base import (OUT,HOME,PLAN,REPS,Path,require,sha,digest,load,dump,make_panel,
                  validated,QA,label)
from exit_fit import (CFG,ARM_NAMES,disjoint,loss_grad,examples as raw_labels,
                      validate as fit_id,Extra)
from exit_study import record_key,checked_fit,replay_check,repeat_count
from datetime import datetime,timezone
from collections import Counter
from records import read_rows
from audit import timing,session
from audit_two import reconcile
from assign import check_row
from stats_two import count
from effects import score,contrast,cluster
import argparse
import math
import time


PLAN2 = dict(schema="silent-erase/1",namespace="sts2-115-duo-a10-erased-cycles-01",
    origin="Post-hoc label diagnosis after the signed count fit. No checkpoint selection on the new panel.",
    scope="Only previous calibration checkpoints with eligible repeated successful training screens. Others necessarily retain a zero correction.",
    training="Replay exactly the previous 64 train traces per eligible checkpoint to identify all local menu keys. Retain their original logits and counts. No new training seeds.",
    filter="Chronological loop erasure per seat over maximal contiguous runs of own menu prompts. Erase only supervision inside a closed visible loop. Keep original accepted steps and full reward.",
    model="Same unconstrained shared scalar, same regularizer and equal weighting as exit_fit. Frozen combat and opening gate. No runtime loop detection or option suppression.",
    evaluation="Greedy, new 128 seed paired development panel. Compare original, last-choice fit, loop-erased fit. Assess repeated picker visits per attempt and report two-win rates and censoring.",
    n=128,root=98321,conditions=["original","last","erased"])


def panel():
    p = make_panel(PLAN2["namespace"],1,PLAN2["n"],1)
    s = {x for seq in p["partitions"].values() for x in seq}
    from base import panel as first,prior_panel,OLD,HERE
    from exit_fit import new_panel
    prev = load(OLD/"revisit/registration.json")["plan"]
    olds = [first(),prior_panel(),new_panel(),make_panel(prev["fresh"],1,prev["fresh_n"],1)]
    for k in (1701,1702,1703):
        olds.append(load(HERE/f"runs/pilot-{k}/panel.json"))
    for a in olds:
        require(s.isdisjoint(x for seq in a["partitions"].values() for x in seq),"overlap")
    require(s.isdisjoint(label(q) for q in QA) and "9CRED1T28A10" not in s,"diagnostic collision")
    return p


def identity(out):
    previous = fit_id(out)
    active = {}
    for arm in ARM_NAMES:
        for rep in REPS:
            root = record_key(out,arm,rep)
            d = load(root/"fit/done.json")
            fit = checked_fit(out,arm,rep,d["ema"],previous)
            if fit["eligible"]:
                active[root.name] = dict(arm=arm,rep=rep,ema=d["ema"],train=d["train_sha256"],
                                         total=fit["screens"],previous=fit["delta"])
    return dict(parent=previous,source=sha(__file__),panel=panel()["sha256"],config=PLAN2,active=active)


def register(out):
    validated(out,live=False)
    q = identity(out)
    require(q["active"],"no eligible calibration screens")
    folder = out/"loops"
    folder.mkdir(parents=True,exist_ok=False)
    dump(folder/"registration.json",dict(identity=q,interface=digest(q),
                                        utc=datetime.now(timezone.utc).isoformat()))
    print("Registered",digest(q),list(q["active"]))


def valid(out):
    obj = load(out/"loops/registration.json")
    require(obj["identity"]==identity(out) and obj["interface"]==digest(obj["identity"]),"loop spec drift")
    return obj["interface"],obj["identity"]["active"]


def keep_indices(keys,seats):
    """Retain the last outgoing edge at an exact return, dropping all edges
    taken since the earlier visit. Never bridge a different player's turn."""
    active = {}
    path = []
    kept = set()
    actor = None
    for j,(key,seat) in enumerate(zip(keys,seats,strict=True)):
        if seat!=actor:
            kept.update(path)
            active.clear()
            path.clear()
            actor = seat
        if key in active:
            cut = active[key]
            while len(path)>cut:
                del active[keys[path.pop()]]
        active[key]=len(path)
        path.append(j)
    kept.update(path)
    return kept


def fit_model(source,keys):
    rows = source["rows"]
    obs = source["observations"]
    raw = raw_labels(rows,obs)
    teams = []
    meta = Counter()
    for r,series,actions in zip(rows,keys,obs,strict=True):
        menus = r["menu"]
        require(len(series)==len(menus),"key sequence alignment")
        owners = [m["seat"] for m in menus]
        seen = {}
        rebuilt = []
        for i,(actor,key,m) in enumerate(zip(owners,series,menus,strict=True)):
            hist = seen.setdefault((actor,key),[0]*len(m["choices"]))
            if sum(hist):
                rebuilt.append([i,sum(hist),hist[m["selected"]]])
            hist[m["selected"]]+=1
        require(rebuilt==r["repeats"],"revisit history mismatch")
        alive = keep_indices(series,owners)
        if r["wins"]!=2:
            continue
        last = {}
        for item in actions:
            i = item["i"]
            require(item["key"]==series[i],"picker keys mismatch")
            if sum(item["counts"])>0:
                last[owners[i],series[i]]=item
        group = []
        for item in last.values():
            i = item["i"]
            j = menus[i]["selected"]
            # The membership test has no action names or numerical thresholds.
            flag = "kept" if i in alive else "erased"
            meta[flag]+=1
            if i in alive:
                group.append((item["z"],item["counts"],j))
            # These names describe the label composition, never the selection rule.
            move = menus[i]["choices"][j]
            meta[flag+"_skips"]+=int(move.endswith("/SKIP") or move=="SKIP")
        if group:
            teams.append(group)
    require(meta["kept"]+meta["erased"]==sum(len(g) for g in raw),"sample accounting")
    lo,hi = -1.,1.
    while loss_grad(teams,lo)[1]>0:
        lo*=2
    while loss_grad(teams,hi)[1]<0:
        hi*=2
    for _ in range(80):
        w = .5*(lo+hi)
        if loss_grad(teams,w)[1]<0:
            lo=w
        else:
            hi=w
    w = (lo+hi)*.5 if teams else 0.
    if abs(w)<1.e-12:
        w=0.
    old = loss_grad(teams,0.)[0]
    new,g = loss_grad(teams,w)
    require(math.isfinite(w) and new<=old+1.e-10 and abs(g)<1.e-8,"calibration")
    return dict(eligible=len(teams),labels=dict(meta),delta=w,objective_before=old,
                objective_after=new,gradient=g)


def source_and_fit(out,name):
    obj = load(out/"exit"/name/"fit/train.json")
    d = out/"loops"/name/"replay"
    log = load(d/"done.json")
    require(log["keys_sha256"]==sha(d/"keys.json"),"key drift")
    q = fit_model(obj,load(d/"keys.json"))
    require(q==log["fit"],"target selection drift")
    return obj,q


def delta_for(out,name):
    _,active = valid(out)
    if name not in active:
        require(name in {f"{a}-{r}" for a in ARM_NAMES for r in REPS},"unsupported checkpoint")
        return 0.
    return source_and_fit(out,name)[1]["delta"]


def aligned(obj,rows):
    for old,new in zip(obj["rows"],rows,strict=True):
        for k in ("index","seed","trace","opening","first","menu","repeats","result","wins"):
            require(old[k]==new[k],f"calibration replay diverged at {k}")


def execute(out,workers,native):
    from experiment import path,Meter,collect
    from residual import runtime,frozen,read_ema,fixed,fingerprint,Policy
    from streams import Hosts,Task
    from checks import checksum
    from revisit import local_key
    interface,_ = validated(out)
    key,active = valid(out)
    runtime()
    prior = frozen()
    with checksum(native) as ck:
        for phase in ("replay",*PLAN2["conditions"]):
            for name,s in active.items():
                d = out/"loops"/name/phase
                if (d/"done.json").exists():
                    continue
                arm,rep = s["arm"],s["rep"]
                loc = path(out,arm,rep)
                model = loc/"final-ema.pt"
                require(sha(model)==load(loc/"final.json")["ema"]["sha256"],"EMA file drift")
                head = read_ema(model,interface,arm,rep)
                ema = fingerprint(head)
                require(ema==s["ema"],"EMA tensors drift")
                actor = Policy(prior,head,"full")
                obj = load(out/"exit"/name/"fit/train.json")
                w = 0.
                if phase=="replay":
                    tasks = [Task(r["seed"],r["index"],"train","greedy",CFG["sampler"])
                             for r in obj["rows"]]
                else:
                    _,fit = source_and_fit(out,name)
                    w = {"original":0.,"last":s["previous"],"erased":fit["delta"]}[phase]
                    if w:
                        actor = Extra(actor,w)
                    tasks = [Task(v,i,"dev","greedy",PLAN2["root"])
                             for i,v in enumerate(panel()["partitions"]["dev"])]
                keys = {t.index:[] for t in tasks}
                def note(frame,seat,v,bind,z,stage,job,q,choices):
                    if stage==1:
                        keys[job.index].append(local_key(v).hex())
                print("START",phase,name,flush=True)
                tic = time.perf_counter()
                with Hosts(d/"hosts",workers) as pool, Meter(pool) as meter:
                    if phase=="replay":
                        games,speed = pool.collect(tasks,actor,audit=note)
                    else:
                        games,speed = collect(pool,tasks,actor)
                fixed(prior)
                rows = [g.row for g in games]
                require(actor.calls==speed["events"],"decision count")
                doc = dict(interface=key,name=name,phase=phase,delta=w,ema=ema,prior=fingerprint(prior.net),
                           checksum=ck,timing=speed,telemetry=meter.summary(),counters=reconcile(d/"hosts",rows),
                           summary=count(rows),wall_s=time.perf_counter()-tic,
                           utc=datetime.now(timezone.utc).isoformat())
                if phase=="replay":
                    aligned(obj,rows)
                    series = [keys[r["index"]] for r in rows]
                    doc["fit"] = fit_model(obj,series)
                    dump(d/"keys.json",series)
                    doc["keys_sha256"] = sha(d/"keys.json")
                elif phase!="original":
                    doc["changed"] = replay_check(read_rows(d.parent/"original/rows.json"),rows,w)
                dump(d/"rows.json",rows)
                doc["rows_sha256"] = sha(d/"rows.json")
                dump(d/"done.json",doc)
                print("DONE",phase,name,doc.get("fit",{}),"wins",doc["summary"]["wins"],
                      "repeated offers",sum(map(repeat_count,rows)),flush=True)


def summarize(out,dest=None):
    from audit import row_ids
    from exit_fit import new_panel
    interface,_ = validated(out,live=False)
    key,active = valid(out)
    counters = Counter()
    summary = {}
    for name,s in active.items():
        f = load(out/"train"/name/"final.json")
        require(f["interface"]==interface and f["ema"]["fingerprint"]==s["ema"],"parent actor mismatch")
        obj,fit = source_and_fit(out,name)
        data = {}
        modes = {}
        weights = {"replay":0.,"original":0.,"last":s["previous"],"erased":fit["delta"]}
        for phase,w in weights.items():
            d = out/"loops"/name/phase
            doc = load(d/"done.json")
            require(doc["name"]==name and doc["phase"]==phase and doc["ema"]==s["ema"] and
                    doc["prior"]==PLAN["prior_actor"] and doc["delta"]==w and
                    doc["rows_sha256"]==sha(d/"rows.json"),"probe drift")
            rows = read_rows(d/"rows.json")
            require(digest(doc["summary"])==digest(count(rows)),"totals mismatch")
            timing(doc["timing"],rows)
            counters.update(session(d,doc,rows,key))
            if phase=="replay":
                aligned(obj,rows)
                seeds = new_panel()["partitions"]["train"]
                start = REPS.index(s["rep"])*CFG["train_n"]
                require(len(rows)==CFG["train_n"],"incomplete replay")
                for i,r in enumerate(rows,start):
                    check_row(r)
                    require(r["index"]==i and r["seed"]==seeds[i] and r["method"]=="greedy"
                            and r["cell"]==0 and r["split"]=="train","replay task drift")
            else:
                row_ids(rows,panel()["partitions"]["dev"],0,PLAN2["n"],"dev","greedy")
                data[phase]=rows
                changed = replay_check(data["original"],rows,w)
                require(doc.get("changed",0)==changed,"unexpected first change")
                modes[phase]=dict(delta=w,score=score(rows),changed=changed,
                                  repeats=sum(map(repeat_count,rows)))
        changes = {}
        for a,b in (("original","last"),("original","erased"),("last","erased")):
            left,right = data[a],data[b]
            diff,_ = contrast([(s["rep"],left,right)],"pick")
            repeats = cluster([[repeat_count(v)-repeat_count(u) for u,v in zip(left,right,strict=True)]])
            changes[a+"_to_"+b] = dict(win=diff,repeat=repeats)
        summary[name]=dict(fit=fit,conditions=modes,changes=changes)
    result = dict(interface=key,native=dict(counters),models=summary,config=PLAN2)
    if dest:
        dest.mkdir(parents=True,exist_ok=True)
        dump(dest/"loops.json",result)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run","audit"))
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--native",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,9),default=4)
    p.add_argument("--dest",type=Path)
    a = p.parse_args()
    if a.action=="register":
        register(a.out)
    elif a.action=="run":
        execute(a.out,a.workers,a.native)
    else:
        s = summarize(a.out,a.dest)
        print("Audited",s["native"])
        for k,v in s["models"].items():
            print(k,v["fit"],[(m,c["repeats"],c["score"]["wins"]) for m,c in v["conditions"].items()])
