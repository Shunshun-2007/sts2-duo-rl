"""Reconcile each native host counter with the training and development records. No torch required."""
import argparse
from pathlib import Path
import math
import re
from project import require, digest, sha, dump, HERE, SKILL, GAME, CATALOG, FLAGS, VOCAB
from audit_run import audit,read

STATUS = re.compile(
    r"serve done: exit 0, (\d+) episodes \(0 win, (\d+) loss, 0 truncated, 0 aborted, (\d+) abandoned\), "
    r"(\d+) decisions, 0 errors, debug episodes 0, debug RESETs refused 0, .*?"
    r"order violations 0, choice order 0, unmapped refs 0, overflows 0, UNK lookups 0")
CORE=("battle.py","tokens.py","model.py","learner.py","train.py","project.py","metrics.py","resources.py")
SCORING=("eval_stats.py","evaluate_pilot.py","survey.py")


def verify(out, data=None):
    if data is None: data=audit(out)
    meta=read(out/"run.json")
    cfg=data["cfg"]
    panel=data["panel"]
    host=meta["host"]
    contract=meta["interface"]
    require(host["sts2_sha256"]==contract["game"]==GAME and host["driver_api_version"]=="h5-4p"
            and int(host["catalog_hash_hex"],16)==int(contract["catalog"],16)==CATALOG
            and int(host["vocab_hash_hex"],16)==int(contract["vocab"],16)==VOCAB
            and contract["flags"]==FLAGS and not contract["fallback"] and not contract["undo"],
            "host drift")
    paths=sorted((out/"sessions").glob("*"))
    require(len(paths)==len(data["sessions"]),"unfinished sessions")
    totals=dict(episodes=0,losses=0,reset_before_run_end=0,quit_before_run_end=0,observations=0)
    extra=dict(attempts=0,accepted_steps=0)
    peaks=[]
    versions={k:meta["sources"][k] for k in CORE}
    scorers={k:sha(HERE/k) for k in SCORING}
    devices=[]
    last=None
    for d,session in zip(paths,data["sessions"],strict=True):
        raw=read(d/"finish.json")
        require(all(raw["source_hashes"][k]==h for k,h in versions.items()),"code changed during run")
        if raw["evaluate_only"] and raw.get("clean") and raw.get("protocol")=="decision_cap_separate/v1":
            require(all(raw["source_hashes"].get(k)==h for k,h in scorers.items()),
                    "recorded evaluation implementation differs")
        require((d/"resources.json").is_file(),"missing device samples")
        if not raw["evaluate_only"]:
            last=raw
            devices.append(raw["device"])
        m=STATUS.search(session["host"])
        require(m, "unexpected host counts or protocol failures")
        episodes,losses,abandoned,steps=map(int,m.groups())
        dangling=episodes-losses-abandoned
        require(dangling in (0,1),"unexpected number of pending runs")
        incident=session.get("incident")
        if incident:
            extra["attempts"]+=1
            extra["accepted_steps"]+=incident["accepted_steps"]
            if incident["category"].startswith("observer_"):
                require(episodes==dangling==1 and losses==abandoned==0 and
                        steps==incident["accepted_steps"]+1,"observer count mismatch")
        for key,value in zip(totals,(episodes,losses,abandoned,dangling,steps),strict=True):
            totals[key]+=value
        peaks.append(session["telemetry"])
    tr=data["training"]
    require(last and last.get("training_finished") and last["epoch"]==cfg["updates"] and
            (last["episodes"],last["events"],last["eligible"])==
            (tr["teams"],tr["combat_events"],tr["eligible"]), "incomplete run")
    require(len(set(devices))==1,"mixed-device training needs separate reporting")
    evaluations=[]
    identifiers={}
    for p in sorted((out/"eval").glob("*.json")):
        e=read(p)
        require(p.stem==f"{e['scope']}-{e['checkpoint']}-{e['method']}" and
                e["panel"]==panel and e["interface"]==data["interface"] and e["sampling_root"]==859691,
                "evaluation provenance")
        require(identifiers.setdefault(e["checkpoint"],e["weights"])==e["weights"],"checkpoint changed")
        evaluations.append(e["summary"])
    require(len(evaluations)==len(data["preview"])+4, "extra evaluations")
    stats=[tr]+evaluations
    counts={k:sum(x[k] for x in stats) for k in ("teams","first_wins","team_deaths","prefix_actions","combat_events")}
    counts["unresolved"]=sum(x.get("unresolved",0) for x in stats)
    # SpireHost Decisions counts emitted OBS. Every RESET or QUIT during an
    # open run leaves one final prompt unconsumed. Only STEP acknowledgments count in PPO.
    pending=totals["reset_before_run_end"]+totals["quit_before_run_end"]
    totals["decisions"]=totals["observations"]-pending
    require(totals["episodes"]==counts["teams"]+extra["attempts"] and totals["losses"]==counts["team_deaths"]
            and pending==counts["first_wins"]+counts["unresolved"]+extra["attempts"]
            and totals["decisions"]==counts["prefix_actions"]+counts["combat_events"]+extra["accepted_steps"],
            f"native counter discrepancy: {totals} vs {counts}")
    require(all(sha(HERE/k)==h for k,h in versions.items()),"trainer sources differ from this run")
    require(sha(SKILL/"scripts/duo_view.py")==contract["files"]["duo_view.py"],
            "prefix actor and scheduling code mismatch")
    for k,h in contract["files"].items():
        if k in versions: require(versions[k]==h,"inconsistent source versions")
    batches=[read(p) for p in sorted((out/"batches").glob("batch-*.json"))]
    for d in batches:
        perf,train,opt=d["performance"],d["summary"],d["optimization"]
        require(train["combat_events"]-sum(d["rows"][-1]["seats"])<cfg["rollout"],
                "continued collecting past first batch boundary")
        require(math.isclose(perf["combat_sps"]*perf["train_s"],train["combat_events"]) and
                math.isclose(perf["eligible_sps"]*perf["train_s"],train["eligible"]) and
                perf["train_s"]>=perf["collect_s"]+opt["update_s"]>0,"timing mismatch")
        gpu=perf["gpu"]
        require(0<=gpu["allocated_mib"]<=gpu["reserved_mib"] and
                (gpu["allocated_mib"]>0)==(devices[0]=="cuda"), "unexpected GPU usage")
        require(opt["grad_actor"]>0 and opt["grad_critic"]>0 and
                opt["optimizer_steps"]==cfg["ppo_epochs"]*max(1,round(train["combat_events"]/cfg["minibatch"])),
                "missing optimization")
    return dict(verified=True,device=devices[0],native=totals,combined=counts,diagnostic=extra,panel=panel,
                scope="training + preview + heldout, excluding QA and replays",sources=versions,scoring=scorers,
                total_optimizer_steps=sum(b["optimization"]["optimizer_steps"] for b in batches),
                reply_hash_verified=True,actor_id=identifiers["final-ema"],
                files={k:sha(out/k) for k in ("init.pt","final-ema.pt","panel.json","matched.json","run.json")},
                failures=dict(protocol=0,aborted=0,truncated=0,overflow=0,unmapped=0,unknown=0,order=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    d=verify(a.run)
    if a.save: dump(a.save,d)
    print("PASS",d["native"],d["device"],d["total_optimizer_steps"],"optimizer steps")
