"""Read-only audit of committed training blocks, with no torch, checkpoint loading or native game."""
from campaign import *
from platform_duo import read_rows,brief,GAME
from analyze import check
from statistics import mean
from collections import defaultdict
import argparse,math,re


def verify_plan(root):
    spec=load(root/"schedule.json")
    require(spec["panel"]==panel()["sha256"] and spec["host"]["game"]==GAME and
            spec["prior"]==verified0()[0] and spec["scripts"]=={f:normalized(BASE/f) for f in SCRIPT},
            "reproduction script or parent versions differ")
    return digest(spec)


def validate_epoch(rep,cfg,epoch,rows,stats):
    original=[r for r in rows if not r["retry"]]
    extra=[r for r in rows if r["retry"]]
    modes={r["mode"] for r in original}
    age=int(cfg["stale"] and epoch>0)
    require(stats["epoch"]==epoch+1 and stats["age"]==age and
            [(r["mode"],r["index"],r["lane"]) for r in original]==assignment(cfg,rep,epoch)
            and stats["batch"]=={m:brief([r for r in original if r["mode"]==m]) for m in modes},"batch drift")
    seeds=panel()["partitions"]["train"]
    for r in rows:
        check(r)
        require(r["ascension"]==10 and r["characters"]==PLAN["seats"] and r["mode"] in MODES and
                r["initial"] and r["split"]=="train" and r["method"]=="sample" and
                r["seed"]==seeds[r["index"]] and r["age"]==age and r["version"]==epoch-age and
                r["replica"]==rep and r["steps"]==r["accepted"]==len(r["latency_us"]) and
                r["reason"] in ("WIN","DEATH") and len(r["fights"])==len(r["starts"]) and
                [t["step"] for t in r["fights"]]==[t["step"] for t in r["starts"]],"native training case")
        if not r["retry"]:
            require(len(r["effects"])==r["steps"],"missing effects")
    groups=Counter()
    if cfg["group"]:
        for i in range(0,len(original),4):
            batch=original[i:i+4]
            require(len({(r["initial"],r["seed"],r["priority"],r["mode"]) for r in batch})==1,"CRN invariant")
            n=sum(r["result"]=="win" for r in batch)
            groups["all_loss" if n==0 else "all_win" if n==4 else "mixed"]+=1
    require(dict(groups)==stats["crn"],"CRN label mismatch")
    used=set()
    selected=[r for r in original if r["reason"]=="DEATH" and r["fights"]
              and r["fights"][-1]["status"]=="loss"][:cfg["retry"]]
    require([(r["index"],r["lane"]) for r in extra]==[(x["index"],l) for x in selected for l in (8,9)],
            "retry budget changed")
    for r,h in zip(extra,stats["attempts"],strict=True):
        source=next(g for g in selected if g["seed"]==r["seed"])
        k=len(source["starts"])
        b=r["fights"][k-1]
        require(source["starts"]==r["starts"][:k] and source["moves"][:b["step"]]==r["moves"][:b["step"]]
                and h==dict(index=r["index"],seed=r["seed"],encounter=k,step=b["step"],end=b["end"],
                             lane=r["lane"],won=b["status"]=="won",stamp=r["starts"][k-1]["prefix"],
                             steps=r["steps"]),"target fight did not reproduce")
        if h["won"] and any(m[4]>1 for m in r["moves"][b["step"]:b["end"]]):
            used.add(r["seed"])
    require(stats["successes"]==len(used),"SIL source or deduplication")
    sil=stats["combat"]["sil"]
    if sil is not None:
        require(cfg["sil"]>0 and sil["cases"]==len(used) and 0<=sil["grad_fraction"]<=.150001,
                "unbounded imitation")
    for branch in ("combat","menu"):
        s=stats[branch]
        require(s["frozen_error"]<.0002 and .5<=s["ess_fraction"]<=1.0001 and
                all(math.isfinite(s[k]) for k in ("loss","kl","entropy","max_grad")),"optimizer audit")
    active=0
    for r in original:
        end=next((z["step"] for z in r["floors"] if cfg["goal"]=="act1" and z["act"]>1),r["steps"])
        active+=sum(v[4]>1 for v in r["moves"][:end])
    return original,extra,active


def native_receipts(block,report,rows):
    total=0
    for mode,logs in report["native"].items():
        require(load(block/mode/"counters.json")==logs and len(logs)==report["workers"][mode],"worker count")
        for worker,data in enumerate(logs):
            games=[r for r in rows if r["worker"]==worker and r["mode"]==mode]
            text=(block/mode/f"host-{worker}.log").read_text(encoding="utf-8-sig",errors="replace")
            require(data["teams"]==len(games)==len({g["episode"] for g in games}) and
                    data["wins"]==sum(g["result"]=="win" for g in games) and
                    data["deaths"]==len(games)-data["wins"] and data["decisions"]==sum(g["steps"] for g in games)
                    and data["mode"]==mode and ("DREAD MODE" in text)==(mode=="Dread")
                    and "serve done: exit 0," in text and "; manual gold; wire round trip" in text and
                    all(v==0 for k,v in data.items() if k not in ("teams","wins","deaths","decisions","mode")),
                    "non-clean host or incorrect team accounting")
            total+=len(games)
    require(total==len(rows),"unreported games")


def summarize(games):
    metrics=brief(games)
    metrics.update(unique_seeds=len({g["seed"] for g in games}),
                   first=sum(g["fights_won"]>=1 for g in games),two=sum(g["fights_won"]>=2 for g in games),
                   dom_frames=sum(g["domains_seen"] for g in games))
    return metrics


def inspect(root,key,identity,complete=False):
    arm,rep=parse(key)
    require(arm,"select a trained model")
    cfg=config(arm)
    dest=root/"train"/key
    init=load(dest/"init.json")
    require(init["key"]==key and init["signature"]["contract"]==identity and
            init["signature"]["cfg"]==cfg and init["signature"]["rep"]==rep,"initial actor identity")
    current=init["model"]
    blocks=[]
    series=[]
    main=[]
    retries=[]
    gradients=eligible=0
    seen=set()
    summary=Counter()
    elapsed=sampled=trained=0.
    peak=0.
    for start in range(0,cfg["epochs"],cfg["block"]):
        path=dest/f"completed-{start:03}.json"
        if not path.exists():
            break
        d=load(path)
        require(d["initial"]==current and d["key"]==key and d["contract"]==identity
                and re.fullmatch(f"block-{start:03}-[a-f0-9]{{10}}",d["dir"]),"wrong continuation")
        block=dest/d["dir"]
        require({x.relative_to(block).as_posix():sha(x) for x in block.rglob("*") if x.is_file()}==d["files"],
                "committed block checksum mismatch")
        current=d["current"]
        hardware=list(d["hardware"].values())
        require(all(h["device"]=="cpu" and not h["initialized_cuda"] for h in hardware),"unexpected CUDA")
        peak=max(peak,max(h["range"]["python_rss"][1] for h in hardware)
                 +sum(h["range"]["hosts_rss"][1] for h in hardware))
        elapsed+=d["seconds"]
        blockrows=[]
        for e in range(start,start+cfg["block"]):
            seq=read_rows(block/f"{e:03}.jsonl.gz")
            blockrows.extend(seq)
            stats=load(block/f"{e:03}.json")
            games,extra,active=validate_epoch(rep,cfg,e,seq,stats)
            seeds={g["seed"] for g in games}
            require(seen.isdisjoint(seeds),"unplanned seed reuse")
            seen.update(seeds)
            eligible+=active
            gradients+=stats["combat"]["steps"]+stats["menu"]["steps"]
            summary["retry_wins"]+=sum(t["won"] for t in stats["attempts"])
            summary["winning_sources"]+=stats["successes"]
            summary["imitation_updates"]+=int(stats["combat"]["sil"] is not None)
            summary.update(stats["crn"])
            sampled+=sum(v["wall_s"] for v in stats["rates"].values() if v)
            trained+=stats["seconds"]
            for src,target in ((games,main),(extra,retries)):
                target.extend([{k:r[k] for k in ("mode","result","seed","steps","free","highest_act",
                    "highest_floor","fights_won","elites_won","domains_seen")} for r in src])
            require(stats["teams"]==len(main) and stats["eligible"]==eligible and stats["updates"]==gradients
                    and stats["steps"]==sum(r["steps"] for r in main)
                    and stats["retry_steps"]==sum(r["steps"] for r in retries),"running totals")
            series.append(dict(epoch=e+1,version=e-stats["age"],age=stats["age"],
                  active=eligible,steps=stats["steps"],retry_steps=stats["retry_steps"],
                  mse=stats["critic_mse"],scale=stats["scale"],batch=stats["batch"],
                  crn=stats["crn"],successes=stats["successes"],combat=stats["combat"],menu=stats["menu"]))
        native_receipts(block,d,blockrows)
        blocks.append(d)
    require(blocks and (not complete or (dest/"final.json").exists()),"no committed blocks or incomplete run")
    done=(dest/"final.json").exists()
    final=None
    if done:
        ema=verify_ema(dest,key,identity)
        require(ema["model"]==blocks[-1]["ema"] and ema["teams"]==len(main) and ema["updates"]==gradients
                and len(series)==cfg["epochs"] and digest(blocks)==load(dest/"final.json")["evidence"],
                "final EMA or evidence mismatch")
        final=ema["model"]
    events=sum(g["steps"] for g in main+retries)
    return dict(key=key,complete=done,identity=identity,model=final,init=init["model"],params=init["params"],
             team_value=init["value"],epochs=len(series),workers=blocks[-1]["workers"],
             teams=len(main),attempts=len(retries),eligible=eligible,updates=gradients,
             events=events,environment_steps=sum(r["steps"] for r in main),
             retry_steps=sum(r["steps"] for r in retries),seconds=elapsed,sample_s=sampled,update_s=trained,
             events_s=events/elapsed,eligible_s=eligible/elapsed,sampling_rate=events/sampled,
             peak_rss_bound_mib=peak,torch_cuda=False,statistics=dict(summary),evidence=digest(blocks),
             modes={m:summarize([r for r in main if r["mode"]==m]) for m in sorted({x["mode"] for x in main})},
             series=series)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--models",nargs="+",required=True)
    p.add_argument("--result",type=Path)
    p.add_argument("--complete",action="store_true")
    args=p.parse_args()
    identity=verify_plan(args.out)
    data={}
    for k in args.models:
        item=inspect(args.out,k,identity,args.complete)
        print(k,item["complete"],item["teams"],"main teams",item["attempts"],"retries",item["events"],
              "events",item["eligible"],"free",round(item["eligible_s"],1),"effective/s",item["modes"],flush=True)
        data[k]=item
    if args.result:
        require(not args.result.exists(),"choose a new result file")
        args.result.parent.mkdir(exist_ok=True,parents=True)
        dump(args.result,data)


if __name__=="__main__":
    main()
