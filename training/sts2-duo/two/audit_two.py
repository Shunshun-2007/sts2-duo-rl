"""Offline stdlib-only re-audit. No game process, DLLs, torch or device required."""
from boot import BASE,HERE,SKILL,Path,sha,digest,require,load,dump
from design import RUNS,DESIGN,panel,config
from stats_two import count,paired,outcome
from duo_eval import QA,label,read_rows,verify_panel
from collections import Counter,defaultdict
import argparse
import re
import math
import json


def registry(out):
    doc=load(out/"registration.json")
    require(doc["registration"]==digest(DESIGN) and doc["experiment"]==DESIGN and
            doc["interface"]==digest(doc["contract"]),"changed design")
    current=panel()
    require(current["sha256"]==doc["panel"] and not doc["qa_overlap"] and
            not doc["previous_overlap"] and doc["test_episodes"]==0,"seed drift")
    all_seeds=set(s for rows in current["partitions"].values() for s in rows)
    search=(BASE,HERE,SKILL/"scripts")
    for file,want in doc["contract"]["files"].items():
        if file in ("schema.py","proto.py"):
            continue  # validated against the actual installation again by design.validate
        require(any((d/file).is_file() and sha(d/file)==want for d in search),"drift "+file)
    for i,k in enumerate(("warm1","warm2","warm3")):
        cfg=config(k)
        loc=HERE/"runs"/("pilot-"+str(cfg["prior"]))
        require(sha(loc/"final-ema.pt")==cfg["prior_sha"],"v1 transfer drift")
        previous=verify_panel(load(loc/"panel.json"))
        require(previous["sha256"]==doc["v1_panels"][i] and
                not any(all_seeds.intersection(s) for s in previous["partitions"].values()),
                "old seed overlap")
    return doc,{k:current["partitions"][k] for k in ("train","dev")}


def reconcile(hosts,rows):
    stats=load(hosts/"counters.json")
    require(sum(x["episodes"] for x in stats)==len(rows),"host session attempt count")
    for c in stats:
        log=hosts/c["log"]
        text=log.read_text(encoding="utf-8-sig",errors="replace")
        require(sha(log)==c["sha256"] and "serve done: exit 0," in text and
                "0 errors, debug episodes 0, debug RESETs refused 0," in text and
                "order violations 0, choice order 0, unmapped refs 0, overflows 0, UNK lookups 0" in text,
                "host reports an error")
        lane=[r for r in rows if r["lane"]==c["lane"]]
        n=len(lane)
        deaths=sum(r["result"]=="team_death" for r in lane)
        caps=sum(r["result"]=="decision_cap" for r in lane)
        wins=n-deaths-caps
        actions=sum(r["accepted"]+r["prefix_actions"] for r in lane)
        require(len({r["episode"] for r in lane})==n and n==c["episodes"] and
                deaths==c["losses"] and wins==c["two_wins"] and caps==c.get("capped",0) and
                c["pending"] in (0,1) and wins+caps==c["abandoned"]+c["pending"] and
                actions==c["accepted"] and actions+wins+caps==c["host_frames"],"host counters")
        require(f'{n} episodes (0 win, {deaths} loss, 0 truncated, 0 aborted, {c["abandoned"]} abandoned), '
                f'{c["host_frames"]} decisions, 0 errors' in text,"raw native count drift")
    return dict(episodes=len(rows),acknowledged=sum(c["accepted"] for c in stats),
                native_frames=sum(c["host_frames"] for c in stats),hosts=len(stats),
                native_errors=0,host_truncations=0,overflows=0,aborts=0)


def check_batch(obj,indices,seeds,split,method):
    rows=obj["rows"]
    # Keep all accepted steps. Intern equal menu records of long capped traces in
    # memory for multi-model audits; raw files and attempt counts are unchanged.
    for row in rows:
        require(0<=row["prefix_actions"]==row["starts"][0]["step"]<100 and
                row["prefix_actions"]+row["accepted"]<=2048 and
                len(row["b1_decks"])==2 and
                (row["b2_decks"] is not None)==(len(row["starts"])==2) and
                (row["first_hp"] is not None)==(row["wins"]>=1) and
                (not row["first"] or re.fullmatch("[0-9a-f]{64}",row["first"])) and
                row["choices"][1]==[sum(m["seat"]==s and len(m["choices"])>1 for m in row["menu"])
                                    for s in (0,1)],"episode boundary or seat choices")
        if len(row["menu"])>100:
            seen={}
            for j,m in enumerate(row["menu"]):
                key=(m["seat"],m["floor"],m["kind"],tuple(m["choices"]),m["selected"])
                original=seen.setdefault(key,m)
                require(original==m,"noncanonical menu")
                row["menu"][j]=original
    require(len(rows)==len(indices) and all(
        r["index"]==i and r["seed"]==seeds[i] and r["split"]==split and r["method"]==method
        for r,i in zip(rows,indices)),"seed order or attempt drift")
    stats=count(rows)
    require(stats==obj["summary"],"batch summary differs")
    speed=obj["timing"]
    require(len(rows)==speed["episodes"] and stats["accepted"]==speed["events"] and
            stats["eligible"]==speed["eligible"] and
            stats["prefix"]+stats["accepted"]==speed["with_prefix"] and
            math.isclose(speed["events"]/speed["wall_s"],speed["events_s"]) and
            sum(int(key)*b for key,b in speed["batches"].items())==speed["events"],"timing counts")
    return rows


def training(out,name,reg,parts):
    root=out/"train"/name
    meta=load(root/"meta.json")
    init=load(root/"initial.json")
    final=load(root/"final.json")
    cfg=config(name)
    require(meta["config"]==cfg and meta["contract"]==reg["interface"] and
            meta["panel"]==reg["panel"] and all(sha(BASE/k)==v for k,v in meta["source"].items())
            and final["initial_sha"]==sha(root/"initial.pt") and
            final["model_sha"]==sha(root/"final-ema.pt") and
            final["resume_sha"]==sha(root/"resume.pt"),"training metadata")
    require(init["epoch"]==0 and init["config"]==cfg and not init["ema"],"bad initial")
    rows,metrics,curve=[],[],[]
    sessions=defaultdict(list)
    n=eligible=updates=0
    sample=update=0.
    last=init["actor_sha256"]
    initial=last
    for i in range(cfg["epochs"]+1):
        if i:
            obj=load(root/f"epoch-{i:02d}.json")
            items=check_batch(obj,range(len(rows),len(rows)+len(obj["rows"])),
                              parts["train"],"train","sample")
            require(obj["epoch"]==i and obj["actor_before"]==last and
                    obj["actor_after"]!=last and obj["summary"]["accepted"]>=cfg["rollout"] and
                    obj["summary"]["capped"]==0,"PPO chain")
            last=obj["actor_after"]
            t=obj["timing"]
            u=obj["update"]
            n+=t["events"]
            eligible+=t["eligible"]
            sample+=t["wall_s"]
            update+=u["update_s"]
            updates+=u["optimizer_steps"]
            require(u["behavior_logp_error"]<2.e-4 and u["actor_grad"]>0 and
                    sum(z["n"] for z in u["normalization"].values())==t["eligible"] and
                    u["normalization"]["macro"]["n"]==sum(obj["summary"]["choices_by_stage"][1]),
                    "PPO inputs")
            rows.extend(items)
            sessions[obj["session"]].extend(items)
            actual=obj["step"]
            require(actual["config"]==cfg and actual["interface"]==reg["interface"] and
                    (len(rows),i,n,eligible,updates)==tuple(actual[k] for k in
                    ("episodes","epoch","accepted","eligible","updates")),"checkpoint counters")
            metrics.append(dict(epoch=i,events=n,wins=obj["summary"]["wins"],teams=len(items),
                                sample=t["events_s"],throughput=t["events"]/obj["training_s"],
                                update=u,actor=last,ema=obj["ema"],peaks=obj["peaks"],
                                device=obj["device"]))
        if i%cfg["preview_every"]==0:
            check=load(root/f"preview-{i:02d}.json")
            require(check["actor"]==(obj["ema"] if i else initial),"wrong preview weights")
            view=check_batch(check,range(DESIGN["preview"]),parts["dev"],"dev","sample")
            sessions[check["session"]].extend(view)
            curve.append(dict(epoch=i,events=n,**check["summary"]))
    require(final["model"]==dict(obj["step"],schema="duo-two-actor/1",ema=True,actor_sha256=obj["ema"]),
            "final EMA mismatch")
    native=[reconcile(root/f"session-{j:02d}"/"hosts",rs) for j,rs in sessions.items()]
    require(len(list(root.glob("session-*")))==len(native),"unreported session")
    tr=count(rows)
    return dict(name=name,summary=tr,preview=curve,epochs=metrics,native=native,
                online_initial=initial,ema_final=obj["ema"],weights=final["model_sha"],
                speed=dict(sample_s=sample,update_s=update,training_s=sample+update,
                           sample_events_s=n/sample,training_events_s=n/(sample+update),
                           sample_free_s=eligible/sample,training_free_s=eligible/(sample+update)),
                optimizer_steps=updates)


def evaluation(out,name,reg,parts,extra=(),*,components=True):
    root=out/"eval"/name
    meta=load(root/"meta.json")
    tr=out/"train"/name
    require(meta["initial"]==load(tr/"initial.json") and meta["final"]==load(tr/"final.json")["model"]
            and meta["name"]==name and meta["eval"]==DESIGN["evaluation"] and
            meta["panel"]==reg["panel"] and meta["interface"]==reg["interface"],"wrong evaluation")
    sessions=defaultdict(list)
    summary={}
    groups={}
    for method in DESIGN["evaluation"]["method"]:
        versions={}
        for variant in ("initial","final","hybrid",*extra):
            batch_dir=root/f"{method}-{variant}"
            rows=[]
            for i,p in enumerate(sorted(batch_dir.glob("batch-*.json"))):
                batch=load(p)
                require(batch["condition"]==variant and batch["method"]==method and
                        batch["version"]==digest(meta),"stale eval")
                start=DESIGN["preview"]+32*i
                x=check_batch(batch,range(start,min(start+32,DESIGN["dev"])),parts["dev"],"dev",method)
                sessions[batch["session"]].extend(x)
                rows.extend(x)
            require(len(rows)==DESIGN["dev"]-DESIGN["preview"],"missing evaluation")
            versions[variant]=rows
        d=dict(scores={v:count(items) for v,items in versions.items()},
               effect=paired(versions["initial"],versions["final"]),
               incremental={v:paired(versions[v],versions["final"],hybrid=True)
                            for v in versions if v not in ("initial","final")})
        require(d==load(root/f"{method}.json"),"paired summary discrepancy")
        summary[method]=d
        groups[method]=versions
    native=[]
    for j,rs in sessions.items():
        d=root/f"session-{j:02d}"
        require(load(d/"meta.json")["source"]==sha(BASE/"assess.py"),"evaluation code changed")
        native.append(reconcile(d/"hosts",rs))
    require(len(list(root.glob("session-*")))==len(native),"unreported evaluation session")
    if components:
        from components import verify
        native.extend(verify(out,name,meta,parts,summary,groups,check_batch,reconcile))
    return dict(scores=summary,native=native),groups


def tests(out,reg):
    qa=load(out/"qatwo1/qa.json")
    require(qa["interface"]==reg["interface"] and qa["resume_exact"] and qa["ema_load"] and
            qa["logit_max_error"]<3.e-5 and qa["gradient_accumulation_max_error"]<3.e-5 and
            qa["menu_overfit"][-1]<.35*qa["menu_overfit"][0] and
            qa["negative_privacy"]==qa["swapped"]==qa["hp_changed"]>0 and
            all(g["norm"]>0 for g in qa["gradient"].values()) and qa["illegal_probability"]==0,
            "QA drift")
    require(all(r["seed"]==label(QA[r["index"]]) and r["split"]=="qa" for r in qa["rows"]),"QA overlap")
    # First engineering sweep predated the censor field. No capped QA probes.
    traces=[]
    for f in ("probe2a","probe2b"):
        if out.resolve()!=RUNS.resolve() and not (out/f).exists():
            continue
        rows=list(read_rows(out/f/"qa.jsonl"))
        reconcile(out/f/"hosts",rows)
        traces.append([r["trace"] for r in rows])
    require(not traces or (len(traces)==2 and traces[0]==traces[1][:len(traces[0])]),"probe replay")
    return dict(replay=len(traces[0]) if traces else 0,views=qa["negative_privacy"],gradients=qa["gradient"],
                privacy=True,fit=[qa["menu_overfit"][0],qa["menu_overfit"][-1]],
                max_logit_diff=qa["logit_max_error"],max_accumulation_diff=qa["gradient_accumulation_max_error"])


def benchmark(dest):
    b=load(dest/"result.json")
    timing=list(read_rows(dest/"times.jsonl"))
    require(timing and all(t["matches"] and t["trace"]==b["trace"] for t in timing),"benchmark integrity")
    rows=list(read_rows(dest/"warmup.jsonl"))
    clocks=Counter()
    n=Counter()
    baseline=None
    for t in timing:
        mode=t["mode"]
        trials=list(read_rows(dest/f'{mode}-{t["rep"]}.jsonl'))
        rows.extend(trials)
        keys=[(r["index"],r["trace"]) for r in trials]
        require(len(trials)==b["seeds"] and digest(keys)==b["trace"] and (not baseline or baseline==keys),
                "different timing trajectories")
        baseline=keys
        require(sum(r["accepted"] for r in trials)==t["stats"]["events"],"event count")
        clocks[mode]+=t["stats"]["wall_s"]
        n[mode]+=t["stats"]["events"]
    require(all(math.isclose(n[k]/clocks[k],d["events"]) for k,d in b["per_second"].items()),
            "inconsistent speed")
    reconcile(dest/"hosts",rows)
    return b


def demo(out):
    from history_stats import protocol
    _,parts,fresh=protocol(out)
    d=load(out/"demo/demo.json")
    r=d["row"]
    require(d["scope"]=="unscored offline demo" and d["policy"]=="history" and
            d["checkpoint"]==sha(out/"revisit/fit/actor.pt") and
            r["split"]=="qa" and r["index"]==0 and r["method"]=="greedy"
            and r["seed"] not in {label(i) for i in QA} and r["seed"] not in fresh and
            all(r["seed"] not in p for p in parts.values()),"demo identity")
    for cfg in DESIGN["experiments"].values():
        if cfg["prior"] is None:
            continue
        prior=verify_panel(load(HERE/"runs"/f'pilot-{cfg["prior"]}'/"panel.json"))
        require(all(r["seed"] not in p for p in prior["partitions"].values()),"demo overlap")
    check_batch(dict(rows=[r],summary=d["summary"],timing=d["telemetry"]),[0],[r["seed"]],"qa","greedy")
    if (out/"demo-warm1/demo.json").is_file():
        alt=load(out/"demo-warm1/demo.json")
        row=alt["row"]
        require(alt["scope"]==d["scope"] and alt["policy"]=="warm1" and
                alt["checkpoint"]==sha(out/"train/warm1/final-ema.pt") and
                all(row[k]==r[k] for k in ("opening","priority","b1_decks","prefix_actions","seed")),
                "alternate demonstration identity")
        check_batch(dict(rows=[row],summary=alt["summary"],timing=alt["telemetry"]),[0],[r["seed"]],"qa","sample")
        reconcile(out/"demo-warm1/hosts",[row])
    return dict(seed=r["seed"],trace=r["trace"],result=r["result"],accepted=r["accepted"],
                native=reconcile(out/"demo/hosts",[r]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=RUNS)
    p.add_argument("--name",nargs="*",default=list(DESIGN["experiments"]))
    p.add_argument("--train-only",action="store_true")
    a=p.parse_args()
    reg,parts=registry(a.out)
    if a.out.resolve()==RUNS.resolve() or (a.out/"qatwo1").exists():
        print("QA",tests(a.out,reg))
    if (a.out/"restart/restart.json").is_file():
        from check_restart import check as check_restart
        state=check_restart(a.out/"restart",a.out)
        require(state==load(a.out/"restart/restart.json"),"CLI restart evidence")
        print("Cross-process restart",state["trajectory_and_weights_match"])
    for bench in ("bench2a","bench4"):
        if (a.out/bench).exists():
            print("timing",bench,benchmark(a.out/bench)["per_second"])
    for name in a.name:
        result=training(a.out,name,reg,parts)
        print("training",name,result["summary"]["teams"],result["summary"]["wins"],result["speed"])
        if not a.train_only:
            extra=("frozen_reward","frozen_map") if (a.out/"eval"/name/"greedy-frozen_map").exists() else ()
            result,groups=evaluation(a.out,name,reg,parts,extra)
            for m,k in result["scores"].items():
                print("evaluation",name,m,[(j,v["wins"],v["capped"]) for j,v in k["scores"].items()],
                      "resolved",k["effect"]["resolved"])
            del groups
    if not a.train_only and set(a.name)==set(DESIGN["experiments"]) and (a.out/"revisit/registration.json").exists():
        from history_stats import report
        history=report(a.out)
        if (a.out/"revisit/result.json").is_file():
            require(json.loads(json.dumps(history))==load(a.out/"revisit/result.json"),"history output drift")
        print("history",history["fit"]["weight"],history["fresh"]["transitions"])
        if (a.out/"demo/demo.json").exists():
            print("demo",demo(a.out))
        if (a.out/"cap-cases/plan.json").exists():
            from cap_cases import verify as verify_cases
            cases=verify_cases(a.out)
            print("unresolved case replays",cases["native"],cases["transitions"])
    print("PASS")
