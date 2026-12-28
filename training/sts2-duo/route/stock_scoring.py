"""Checkpoints and evidence for the stock study. All external interchange uses numeric JSON."""
from stock_spec import *
from platform_duo import brief,read_rows
from audit_play import diagnostic
from analyze import check
from statistics import mean
from metrics0 import paired
from merge_duo import wilson
import re

METRICS=("win","a2","a3","floor","battles","four","elite","menu_discard","battle_discard",
         "total_discard","bottle_battle","boss_use","elite_use",
         "success_use","at_least_one","take_potion","left_potion","pick","early_loss")


def agreement(folder,mark):
    require(re.fullmatch(r"batch-[0-9]{3}-[a-f0-9]{10}",mark["dir"]),"unknown directory")
    d=folder/mark["dir"]
    require(d.resolve().parent==folder.resolve() and
            mark["files"]=={f.relative_to(d).as_posix():sha(f) for f in d.rglob("*") if f.is_file()},
            "block checksum")
    return d


def check_batch(rows,index,rep,split,version):
    require([r["index"] for r in rows]==index,"seed coverage")
    prompts=Counter()
    for r in rows:
        check(r)
        train=split=="train"
        require(r["mode"]=="Standard" and r["ascension"]==10 and r["characters"]==PLAN["seats"] and
            r["accepted"]==r["steps"]==len(r["moves"])==len(r["latency_us"]) and
            r["method"]==("sample" if train else "greedy") and r["priority"]==r["index"]%2 and
            r["replica"]==rep and r["version"]==version and not r["prefix_actions"] and
            r["age"]==r["lane"]==0 and not r["retry"] and r["seed"]==seeds()["partitions"][split][r["index"]]
            and r["split"]==split and r["result"] in ("win","loss"),"invalid run")
        successful=r["confirmed_use"]
        require(len({j for j,i in successful})==len(successful) and all(
                 0<=j<r["steps"] and r["moves"][j][1:3]==[i,4] for j,i in successful),"unexpected use label")
        if train:
            seq=r["opportunities"]
            require([j for j,u,c in seq]==sorted({j for j,u,c in seq}),"duplicated decision")
            for j,until,c in seq:
                require(0<=j<until<=r["steps"] and r["moves"][j][4]>1,"invalid decision")
                _,seat,verb,_,_=r["moves"][j]
                end=next((b["end"] for b in r["fights"] if b["end"]>j),r["steps"])
                require(end==until and c==int(any(j<=k<until and i==seat for k,i in successful)),
                        "lookback interval")
                prompts["future_use"]+=c
                prompts["seat"+str(seat)]+=1
                prompts["eligible"]+=1
    return prompts


def verify_native(d,rows,native):
    require(load(d/"native/counters.json")==native,"native data")
    require({r["worker"] for r in rows}==set(range(len(native))),"missing host records")
    for i,c in enumerate(native):
        g=[r for r in rows if r["worker"]==i]
        logs=(d/"native"/f"host-{i}.log").read_text(encoding="utf-8-sig",errors="replace")
        require("serve done: exit 0" in logs and "DREAD MODE" not in logs and
                "; manual gold; wire round trip" in logs and "DEBUG OPTIONS ALLOWED" not in logs and
                c["mode"]=="Standard" and c["teams"]==len(g)==len(set(r["episode"] for r in g)) and
                c["decisions"]==sum(r["steps"] for r in g) and c["wins"]==sum(r["result"]=="win" for r in g)
                and c["deaths"]==len(g)-c["wins"] and
                not any(c[k] for k in ("caps","aborts","abandoned","errors","debug","refused","order",
                                       "choice_order","unmapped","overflows","unknown")),"native disagreement")


def inspect(out,key,identity):
    folder=out/"train"/key
    rep=int(key.split("-")[1])
    blocks=[]
    curves=[]
    counters=Counter()
    elapsed=0.
    last=None
    for start in range(0,SPEC["epochs"],SPEC["block"]):
        mark=load(folder/f"done-{start:03}.json")
        require(mark["key"]==key and mark["identity"]==identity and
                (not start or mark["initial"]==last),"training chain")
        block=agreement(folder,mark)
        group=[]
        for epoch in range(start,start+SPEC["block"]):
            rows=read_rows(block/f"{epoch:03}.jsonl.gz")
            t=load(block/f"{epoch:03}.json")
            p=check_batch(rows,assignments(rep,epoch),rep,"train",epoch)
            require(t["valid"]==p["eligible"] and t["epoch"]==epoch+1 and t["batch"]==brief(rows) and
                    all(t["counts"].get(k,0)==p[k] for k in ("seat0","seat1","future_use")) and
                    t["counts"]["battle"]+t["counts"]["menu"]==t["valid"] and
                    t["rates"]["events"]==sum(r["steps"] for r in rows) and
                    t["ledger"].get("removed_use",0)==sum(len(r["confirmed_use"]) for r in rows) and
                    t["updates"]>0 and t["max_ref_error"]<.0002,"training statistics")
            counters.update(p)
            counters.update(games=len(rows),events=t["rates"]["events"],updates=t["updates"],
                            successful=t["ledger"].get("removed_use",0))
            curves.append(t)
            group.extend(rows)
        verify_native(block,group,mark["native"])
        require(mark["current"]==curves[-1]["model"] and mark["ema"]==curves[-1]["ema"] and
                not mark["hardware"]["initialized_cuda"],"epoch end")
        elapsed+=mark["seconds"]
        last=mark["current"]
        blocks.append(mark)
    best=load(folder/"final.json")
    require(best["evidence"]==digest(blocks) and best["actor"]["model"]==curves[-1]["ema"] and
            best["key"]==key and best["identity"]==identity,"wrong final residual")
    return dict(key=key,identity=identity,seconds=elapsed,counts=dict(counters),events_s=counters["events"]/elapsed,
                evidence=best["evidence"],ema=best["actor"]["model"],series=curves)


def verify_eval(out,key,split,identity,model,lock):
    folder=out/"eval"/split/key
    rows=[]
    for i in range(0,SPEC[split],32):
        mark=load(folder/f"done-{i:03}.json")
        require(mark["identity"]==identity and mark["key"]==key and mark["split"]==split and
                mark["model"]==model and mark["lock"]==lock,"wrong model or lock")
        block=agreement(folder,mark)
        group=read_rows(block/"games.jsonl.gz")
        check_batch(group,list(range(i,i+32)),0,split,0)
        verify_native(block,group,mark["native"])
        require(mark["rate"]["events"]==sum(r["steps"] for r in group),"bad evaluation speed")
        rows.extend(group)
    d,trials,_=diagnostic(rows)
    stats=[]
    for game,summary in zip(rows,trials,strict=True):
        v={k:summary.get(k,0) for k in METRICS}
        v.update(success_use=len(game["confirmed_use"]),at_least_one=int(bool(game["confirmed_use"])),
                 index=game["index"],seed=game["seed"],priority=game["priority"],trace=game["trace"])
        stats.append(v)
    return dict(identity=identity,key=key,split=split,model=model,lock=lock,teams=brief(rows),behavior=d,
                wilson95=wilson(sum(v["win"] for v in stats),len(stats)),rows=stats)


def contrast(scored,split):
    active=pick(split)
    rep=RUNS if split=="test" else RUNS[:1]
    require(set(scored)==set(active),"analysis must include every registered model")
    groups={k:[scored[f"{k}-{r}"]["rows"] for r in rep] for k in ARMS_S}
    groups[PARENT]=[scored[PARENT]["rows"]]*len(rep)
    return {a+"~"+b:paired(groups[a],groups[b],METRICS) for a,b in
            ((PARENT,"team"),(PARENT,"convert"),("team","convert"))}
