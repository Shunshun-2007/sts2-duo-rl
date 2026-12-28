"""Independent replay of scheduled indices, native totals and the coverage of each objective."""
from registry import *
from metrics0 import showgame,aggregate,fight_rows,mean,quantile
from evaluate0 import ALL,OFF,MAIN,score_board,board,identify
from baseline import compare
import math
import argparse


def count_labels(r):
    """Re-derive decision scopes from the native timeline without consulting learner masks."""
    result=Counter()
    for j,b in enumerate(r["fights"],1):
        for step in range(b["step"],b["end"]):
            _,seat,_,_,legal=r["moves"][step]
            if legal>1:
                result["combat"]+=1
                result["four"]+=int(j==4)
                result["elite"]+=int(b["room"]=="Elite")
                result["both"]+=int(b["room"]=="Elite" and j==4)
                result[f"seat{seat}"]+=1
    for m in r["menu"]:
        if m["n"]>1:
            k=m["kind"]
            menus=("REWARD","TREASURE","REST","SHOP")
            result[f"seat{m['seat']}"]+=1
            if k in menus:
                result["menu"+str(menus.index(k))]+=1
    require(result["seat0"]+result["seat1"]==r["free"],"free-choice sum")
    return result


def for_model(arm,rep,identity,panels,root=OUT0,expect_resume=True):
    name=key(arm,rep)
    dest=root/"train"/name
    final=load(dest/"final.json")
    init=load(dest/"init.json")
    for k in ("combat","resources"):
        if not params(arm)[k]:
            require(final["post"][k]==init[k],"disabled parameters moved")
    if arm=="win_only" and not final["updates"]:
        require(final["ema"]["fingerprint"]==init["actor"],"win-only changed without reward")
    require(all((final["epoch"]==EP,final["teams"]==COUNT,final["ema"]["epoch"]==EP,
                 final["ema"]["sha256"]==sha(dest/"final-ema.pt"),final["arm"]==arm,final["rep"]==rep)),
            "final actor metadata")
    stages=[]
    track=[]
    allc=Counter()
    work=Counter()
    steps=updates=0
    max_rss=0.
    for start in groups():
        folder=dest/f"block-{start:02}"
        data=load(folder/"done.json")
        require(data["interface"]==identity and data["arm"]==arm and data["rep"]==rep
                and not data["hardware"]["initialized_cuda"] and data["hardware"]["device"]=="cpu",
                "training metadata")
        for f,h in data["files"].items():
            if not expect_resume and f in ("monitor.pt","resume.pt") and not (folder/f).exists():
                continue
            require(sha(folder/f)==h,"training dump drift "+str(folder/f))
        max_rss=max(max_rss,data["hardware"]["range"]["aggregate_rss"][1])
        recorded=[]
        for e in epochs(start):
            m=load(folder/f"e{e:02}.json")
            a,t=m["stats"],m["timing"]
            games=read_rows(folder/f"e{e:02}.jsonl.gz")
            require(len(games)==N and [r["index"] for r in games]==list(train_range(rep,e))
                and m["brief"]==brief(games) and t["events"]==m["brief"]["steps"]
                and all(r["index"]%2==r["priority"] and r["seed"]==panels["train"][r["index"]]
                    and r["replica"]==rep and r["version"]==e and r["split"]=="train" and r["lane"]==0
                    and r["method"]=="sample" and r["steps"]==len(r["effects"]) for r in games),
                    "training identity")
            cd=Counter()
            for r in games:
                showgame(r)
                cd.update(count_labels(r))
            require(cd==Counter(a["coverage"]) and
                    all(a[k]["frozen_error"]<.00015 for k in ("combat","menu")),"training support")
            steps+=t["events"]
            updates+=a["combat"]["steps"]+a["menu"]["steps"]
            require(a["steps"]==steps and a["epoch"]==e+1 and a["actor_updates"]==updates and
                    a["teams"]==(e+1)*N and t["eligible"]==m["brief"]["free"],"training progress mismatch")
            d=dict(name=name,arm=arm,rep=rep,epoch=e+1,**m["brief"])
            d.update(collect_s=t["wall_s"],infer_s=t["infer_s"],update_s=a["seconds"],
                     samples_s=t["events_s"],critic=a["critic_mse"],aux=a["aux_scale"])
            for side in ("combat","menu"):
                for k in ("steps","kl","clip","entropy","max_grad","frozen_error","stop"):
                    d[side+"_"+k]=a[side][k]
            for k in ("combat","four","elite","both","menu0","menu1","menu2","menu3","seat0","seat1"):
                d.setdefault("train_"+k,cd[k])
            # 'four' and 'elite' in brief count team successes, in coverage count choices.
            d["four_succeeded"]=m["brief"]["four"]
            d["elite_succeeded"]=m["brief"]["elite"]
            stages.append(d)
            allc.update(cd)
            work.update(steps=t["events"],free=t["eligible"],episodes=N,wins=m["brief"]["clears"],
                        act2=m["brief"]["act2"],act3=m["brief"]["act3"],collect=t["wall_s"],
                        update=a["seconds"],infer=t["infer_s"],c_updates=a["combat"]["steps"],
                        m_updates=a["menu"]["steps"])
            recorded+=games
        q=read_rows(folder/"monitor.jsonl.gz")
        require([(r["seed"],r["split"],r["version"],r["method"]) for r in q]==
                [(label(QA[192+j]),"qa",start+GROUP,"greedy") for j in range(CFG["monitor"])],
                "monitor sample mismatch")
        require(host_counts(folder/"native",recorded+q)==data["native"],"unreconciled native log")
        work.update(block_seconds=data["seconds"])
        require(data["monitor"]==brief(q),"QA mismatch")
        gs=[showgame(r) for r in q]
        track.append(dict(name=name,epoch=start+GROUP,hash=data["fingerprint"],**brief(q),
                    gold=sum(r["gold"] for r in gs),left_gold=sum(r["left_gold"] for r in gs),
                    relic=sum(r["relic"] for r in gs),left_relic=sum(r["left_relic"] for r in gs),
                    early_damage=sum(r["damage_early"] for r in gs)/len(gs)))
    require(final["steps"]==steps and final["updates"]==updates and final["ema"]["fingerprint"]==track[-1]["hash"],
            "final training trace mismatch")
    if not work["wins"] and arm=="win_only":
        require(not updates,"terminal-only gradients with no success")
    require(max_rss>0 and work["steps"]==steps and work["episodes"]==COUNT,"summary")
    info=dict(name=name,rep=rep,arm=arm,**dict(work),peak_rss=max_rss,coverage=dict(allc),
              best=max(s["best"] for s in stages),version=data["hardware"]["torch"],
              ema=final["ema"]["fingerprint"],change={k:final["post"][k]!=init[k] for k in ("combat","resources")})
    return info,stages,track


def after_actions(name,split,rows,root=OUT0,out=EVID):
    parts,where,signed,sign=board(name,split,root,out)
    proof=Counter()
    states,choices=[],[]
    times=Counter()
    elapsed=0.
    for k,jobs in parts:
        folder=(root/"baseline-replay"/k if name=="baseline" and split=="dev" else where/k)
        data=load(folder/"after.json")
        require(data["signature"]==sign and data["source"]==sha(folder/"traces.jsonl.gz")
                and data["data"]==sha(folder/"after.jsonl.gz"),"supplement mismatch")
        obs,=read_rows(folder/"after.jsonl.gz")
        grp=receipts(folder,jobs,signed,sign["policy_sha256"])
        compare([rows[i] for _,i,_ in jobs],grp)
        require(data["counts"]==obs["counts"] and sum(r["steps"] for r in grp)==obs["counts"]["steps"],
                "post-action coverage")
        proof.update(obs["counts"])
        elapsed+=load((where/k)/"done.json")["timing"]["wall_s"]
        for r in grp:
            times.update(r["latency_us"])
        states.extend(obs["states"])
        choices.extend(obs["resources"])
    require(sum(times.values())==proof["steps"]==sum(r["steps"] for r in rows)
            and len(states)==proof["offered"] and proof["attack"]==sum(x["taken"] for x in states)
            and proof["danger"]==sum(bool(x["danger"]) for x in states)
            and proof["risk_taken"]==sum(x["unsafe"] for x in states),"risk stats")
    menus=[{m["step"]:m for m in r["menu"]} for r in rows]
    for x in states+choices:
        r=rows[x["index"]]
        move=r["moves"][x["step"]]
        require(x["seed"]==r["seed"] and x["seat"]==move[1],"post-action binding")
        if "move" in x:
            require(menus[x["index"]][x["step"]]["move"]==x["move"],"choice binding")
        else:
            require(x["options"]==move[4] and x["taken"]==(str(x["selected"]) in x["targets"]) and
                    x["unsafe"]==(x["selected"] in x["danger"]),"attack binding")
    return dict(counts=dict(proof),seconds=elapsed,latency_us={k:quantile(times,q) for k,q in
                (("p50",.5),("p95",.95),("p99",.99))}),states,choices


def panel_metrics(name,split,root=OUT0,out=EVID):
    rows,score=score_board(name,split,root,out)
    gs=[showgame(r) for r in rows]
    fs=[s for r in rows for s in fight_rows(r)]
    info=aggregate(gs,fs)
    extra,states,choices=after_actions(name,split,rows,root,out)
    require(score["wins"]==info["clear"]["count"] and info["n"]==score["independent_seeds"]
            and info["totals"]["steps"]==extra["counts"]["steps"],"score denominator")
    info.update(name=name,split=split,audit=extra,policy=score["policy_sha256"])
    return info,gs,fs,states,choices


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("--only",nargs="+",default=ALL)
    opts.add_argument("--eval",action="store_true")
    opts.add_argument("--split",default="dev")
    a=opts.parse_args()
    key0,panels=verified0()
    for name in a.only:
        if a.eval:
            d,*_=panel_metrics(name,a.split)
            print(name,d["clear"],d["mean_floor"],d["max_floor"],d["per_seed"],d["audit"])
        else:
            arm,rep=name.rsplit("-",1)
            print(for_model(arm,int(rep),key0,panels)[0])
