"""Standard-library evidence verifier. Fails closed on incomplete or changed runs."""
from base import (ARMS,REPS,E,S,PLAN,K,GB,OUT,TWO,OLD,HOME,HERE,SKILL,FAMILIES,Path,
                  digest,sha,require,load,dump,validated,cases,scope)
from audit_two import reconcile
from records import read_rows
from trace_guard import observed
from assign import labels,same_prefix,first_divergence,check_row
from stats_two import count
from collections import Counter,defaultdict
import math
import argparse


def check_files():
    for name,want in load(OLD/"registration.json")["contract"]["files"].items():
        if name in ("proto.py","schema.py"):
            continue  # examined again with the actual checkout by live validation
        require(any((p/name).is_file() and sha(p/name)==want for p in (TWO,HERE,SKILL/"scripts")),
                "parent code drift: "+name)


def timing(t,rows):
    e = sum(r["accepted"] for r in rows)
    n = sum(sum(map(sum,r["choices"])) for r in rows)
    c = sum(len(r["targets"]) for r in rows)
    require(t["episodes"]==len(rows) and t["events"]==e and t["eligible"]==n and
            t["targets"]==c and t["with_prefix"]==e+sum(r["prefix_actions"] for r in rows)
            and sum(int(k)*v for k,v in t["batches"].items())==e
            and t["wall_s"]>0 and abs(e/t["wall_s"]-t["events_s"])<1e-7 and
            0<=t["infer_s"]<t["wall_s"],"sampler work mismatch")


def row_ids(rows,seeds,start,length,split,method):
    cells = K if split=="train" else 1
    require(len(rows)==length*cells,"expected full denominator")
    for k,r in enumerate(rows):
        check_row(r)
        i = start+k//cells
        require(r["seed"]==seeds[i] and r["index"]==i and r["split"]==split and
                r["method"]==method and r["cell"]==k%cells and
                r["wins"]==int(r["first"] is not None)+int(r["result"]=="two_wins") and
                (r["first"] is None)==(r["first_hp"] is None) and
                (r["b2_decks"] is not None)==(len(r["starts"])==2),"wrong job")
        if split=="train":
            require(r["result"]!="decision_cap","censored training label")
        if method=="greedy":
            # Logged quantity is the raw softmax log probability of the chosen
            # action, even for argmax. A maximum has probability at least 1/N.
            require(all(lp>=-math.log(len(r["menu"][i]["choices"]))-1.e-7
                        for i,_,lp,_ in r["targets"]),"greedy is not a maximum")
        else:
            require(all(lp<=0 and math.isfinite(lp) for _,_,lp,_ in r["targets"]),"sample logp")


def session(path,doc,rows,interface):
    stats = reconcile(path/"hosts",rows)
    tel = doc["telemetry"]
    require(doc["interface"]==interface and doc["counters"]==stats and tel["device"]=="cpu" and
            not tel["initialized_cuda"] and tel["samples"]>=2 and
            doc["checksum"]["checks"] in (0,128) and doc["wall_s"]>0,"session drift")
    return stats


def check_train(out,arm,rep,interface,panels,partial=False):
    directory = out/"train"/f"{arm}-{rep}"
    start = load(directory/"start.json")
    require(start["prior"]==PLAN["prior_actor"] and start["arm"]==arm and start["rep"]==rep and
            start["interface"]==interface and start["trainable"]==40131 and start["frozen"]==996096,
            "training start")
    actor = start["init"]
    base = REPS.index(rep)*GB
    bysession = defaultdict(list)
    totals = dict(epochs=0,teams=0,wins=0,updates=0,events=0,targets=0)
    seen_grads = [False]*3
    ema = actor
    previews = []
    matched = next((out/"train"/f"{other}-{rep}" for other in ARMS if other!=arm and
                    (out/"train"/f"{other}-{rep}/final.json").exists()),None)
    for ep in range(S["epochs"]+1):
        if ep:
            file = directory/f"epoch-{ep:02}.json"
            if partial and not file.is_file():
                break
            doc = load(file)
            upd = doc["update"]
            rows = doc["rows"]
            row_ids(rows,panels["train"],base+(ep-1)*S["groups"],S["groups"],"train","sample")
            bysession[doc["session"]].extend(rows)
            timing(doc["timing"],rows)
            y = sum(r["wins"]==2 for r in rows)
            require(doc["prior"]==PLAN["prior_actor"] and upd["before"]==actor and
                    doc["epoch"]==ep and doc["rep"]==rep and doc["arm"]==arm and doc["wins"]==y and
                    0<doc["optimizer_s"]<doc["loop_s"] and doc["timing"]["wall_s"]<=doc["loop_s"],
                    "checkpoint order")
            _,credit = labels(rows,totals["wins"],totals["teams"],arm)
            require(credit==upd["credit"],"advantage or edge drift")
            if matched:
                for r,t in zip(rows,load(matched/file.name)["rows"],strict=True):
                    same_prefix(r,t)
            if ep==1:
                for other in ARMS:
                    peer = out/"train"/f"{other}-{rep}"/file.name
                    if (peer.exists() and ARMS[arm]["history"]==ARMS[other]["history"]):
                        require([r["trace"] for r in rows]==[r["trace"] for r in load(peer)["rows"]],
                                "unequal initial credit comparison")
            if upd["initial"] is not None:
                require(0<=upd["initial"]["max_ratio_error"]<1.e-5 and
                        1<=len(upd["steps"])<=S["ppo_epochs"] and
                        (len(upd["steps"])==S["ppo_epochs"] or upd["steps"][-1]["kl"]>S["kl_stop"]) and
                        all(m["kl"]<=S["kl_stop"] for m in upd["steps"][:-1]),"PPO guard")
            for step in upd["steps"]:
                require(all(math.isfinite(v) for v in step.values()) and 0<=step["clipped"]<=1 and
                        step["gradient"]>=0 and step["kl"]>=-1.e-6,"nonfinite statistic")
            for f,g in enumerate(upd["grad"]):
                require(g>=0 and math.isfinite(g),"invalid gradient")
                seen_grads[f] |= g>0
            totals.update(epochs=ep,teams=totals["teams"]+len(rows),wins=totals["wins"]+y,
                          updates=totals["updates"]+len(upd["steps"]),
                          events=totals["events"]+doc["timing"]["events"],
                          targets=totals["targets"]+doc["timing"]["targets"])
            require(totals==upd["totals"],"training work")
            actor,ema = upd["after"],upd["ema"]
        if ep%S["preview_every"]==0:
            f = directory/f"preview-{ep:02}.json"
            if partial and not f.exists():
                break
            prev = load(f)
            require(prev["ema"]==ema and prev["epoch"]==ep,"preview drift")
            rows = prev["rows"]
            row_ids(rows,panels["dev"],0,PLAN["preview"],"dev","greedy")
            timing(prev["timing"],rows)
            require(digest(count(rows))==digest(prev["summary"]),"preview count")
            bysession[prev["session"]].extend(rows)
            previews.append(prev["summary"]["wins"])
    sessions = []
    through = 0
    for name,group in sorted(bysession.items()):
        d = directory/name
        if partial and not (d/"done.json").exists():
            continue
        doc = load(d/"done.json")
        require(doc["start_epoch"]==through and doc["end_epoch"]>through,"session order")
        through = doc["end_epoch"]
        sessions.append(session(d,doc,group,interface))
    if not partial:
        final = load(directory/"final.json")
        weight = final["ema"]
        require(through==S["epochs"] and totals["teams"]==GB*K and all(seen_grads) and
                totals==final["totals"] and final["actor"]==actor and final["interface"]==interface and
                weight["fingerprint"]==ema and weight["sha256"]==sha(directory/"final-ema.pt") and
                final["resume"]==sha(directory/"resume.pt") and
                all(weight[k]==final[k] for k in ("arm","rep","interface","prior","epoch")) and
                weight["prior"]==PLAN["prior_actor"] and weight["arm"]==arm and weight["rep"]==rep and
                weight["epoch"]==through and set(bysession)=={d.name for d in directory.glob("session-*")},
                "final checkpoint or missing gradient")
    return dict(**totals,previews=previews,ema=ema,init=start["init"],sessions=sessions)


def eval_dir(out,name,method):
    return out/"eval"/method/name


def check_eval(out,case,method,interface,panels,train):
    name,arm,rep,variant = case
    directory = eval_dir(out,name,method)
    doc = load(directory/"done.json")
    rows = read_rows(directory/"rows.json")
    ema = train[f"{arm}-{rep}"]["ema"] if arm else None
    require((name,arm,rep,variant)==tuple(doc[k] for k in ("name","arm","rep","variant")) and
            doc["method"]==method and doc["ema"]==ema and doc["prior"]==PLAN["prior_actor"] and
            doc["rows_sha256"]==sha(directory/"rows.json"),"eval identity")
    row_ids(rows,panels["dev"],PLAN["preview"],PLAN["dev"]-PLAN["preview"],"dev",method)
    require(digest(count(rows))==digest(doc["summary"]),"result drift")
    require(len(doc["timings"])==math.ceil(len(rows)/32),"eval chunks")
    for i,t in enumerate(doc["timings"]):
        timing(t,rows[i*32:(i+1)*32])
    stats = session(directory,doc,rows,interface)
    # With a head disabled its chosen index must equal the frozen index,
    # including the same Gumbel variates, on every encountered target prompt.
    for r in rows:
        for i,f,lp,base in r["targets"]:
            if arm is None or variant=="no_"+FAMILIES[f]:
                require(r["menu"][i]["selected"]==base,"disabled head changed action")
    return rows,stats


def check_qa(out):
    doc = load(out/"qa/validation.json")
    require(doc["schema"]=="live-credit-qa/1" and doc["host"]==load(out/"registration.json")["host"]
            and not doc["cuda"] and doc["resume_exact"] and doc["max_abs_padding"]<3e-5 and
            doc["math"]["max_accumulation_error"]<2e-6 and
            doc["actor"]==PLAN["prior_actor"] and doc["prior_parameter_updates"]==0,
            "QA failure")
    from duo_eval import QA,label
    for r in doc["rows"]:
        check_row(r)
        require(r["split"]=="qa" and r["seed"]==label(QA[r["index"]]),"not a QA trajectory")
    for f in FAMILIES:
        g = doc["math"]["grad"]
        x,y = g["fd-"+f]
        require(abs(x-y)<1e-6 and all(g[f+"-"+j][1]>0 for j in ("0","1")),"QA gradients")
    a,b = doc["math"]["overfit_surrogate"]
    require(b>a and doc["counters"]==reconcile(out/"qa/hosts",doc["rows"]),"QA counters")
    return doc["counters"]


def audit(out=OUT,*,partial=False,with_qa=True):
    interface,panels = validated(out,live=False)
    check_files()
    train,results = {},{}
    qa = check_qa(out) if with_qa else None
    native = Counter()
    for rep in REPS:
        for arm in ARMS:
            name = f"{arm}-{rep}"
            if partial and not (out/"train"/name/"start.json").is_file():
                continue
            incomplete = partial and not (out/"train"/name/"final.json").is_file()
            row = check_train(out,arm,rep,interface,panels,incomplete)
            train[name]=row
            for v in row["sessions"]:
                native.update(v)
        require(len({v["init"] for n,v in train.items() if n.endswith("-"+str(rep))})<=1,
                "different initialization inside a replica")
    if not partial:
        require(len(set(v["init"] for v in train.values()))==len(REPS) and
                {p.name for p in (out/"train").iterdir() if p.is_dir()}==set(train),
                "bad training replicates")
    for method in E["modes"]:
        ref = None
        results[method] = {}
        primary = {}
        for case in cases():
            name,arm,rep,variant = case
            if partial and not (eval_dir(out,name,method)/"done.json").exists():
                continue
            rows,stats = check_eval(out,case,method,interface,panels,train)
            native.update(stats)
            if ref is None:
                ref = rows
            for a,b in zip(rows,ref,strict=True):
                same_prefix(a,b)
                first_divergence(a,b)
            if name==f"paired_h-{rep}":
                primary[rep]=rows
            if variant in E["ablations"] and rep in primary:
                for a,b in zip(rows,primary[rep],strict=True):
                    f = observed(a,b,out) if variant=="count_only" else first_divergence(a,b)
                    if variant in ("no_gate","no_pick","no_route"):
                        target = FAMILIES.index(variant[3:])
                        require(f in (None,target),"changed decision outside ablated head")
                        require(any(t[1]==target for t in a["targets"])==
                                any(t[1]==target for t in b["targets"]),"pre-treatment support drift")
                    if variant=="count_only":
                        require(f!=-1,"history features affected frozen option")
            results[method][name] = dict(wins=sum(x["wins"]==2 for x in rows),
                                           cap=sum(x["result"]=="decision_cap" for x in rows))
        if not partial:
            require(len(results[method])==len(list(cases())) and
                    set(results[method])=={d.name for d in (out/"eval"/method).iterdir() if d.is_dir()},
                    "incomplete evaluation")
    if not partial:
        require(not list(out.rglob("incident.json")) and not list(out.rglob("*.partial")),
                "unexpected interruption")
        require(native["episodes"]==len(train)*(GB*K+PLAN["preview"]*(1+S["epochs"]//S["preview_every"]))+
                len(list(cases()))*len(E["modes"])*(PLAN["dev"]-PLAN["preview"]),"total team budget")
    return dict(interface=interface,partial=partial,qa=qa,train=train,eval=results,
                train_eval_native=dict(native),test_episodes=0)


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,default=OUT)
    arg.add_argument("--partial",action="store_true")
    arg.add_argument("--skip-qa",action="store_true")
    arg.add_argument("--write",type=Path)
    a = arg.parse_args()
    data = audit(a.out,partial=a.partial,with_qa=not a.skip_qa)
    if a.write:
        dump(a.write,data)
    print("Partial checks" if a.partial else "Verified",data["interface"],data["train_eval_native"])
    for name,t in data["train"].items():
        print(name,t["epochs"],t["teams"],t["events"],t["targets"],t["previews"])
    print("Evaluation", {k:len(x) for k,x in data["eval"].items()},"tests",data["test_episodes"])
