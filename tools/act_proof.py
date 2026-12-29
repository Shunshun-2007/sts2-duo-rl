"""Stdlib-only evidence checks and numerical inference export for the three combat heads."""
import argparse
import hashlib
import math
import re
import struct
from collections import Counter
from pathlib import Path
from act_base import ROOT, BATCH, MODE, ARMS, atomic, load, require
from act_plan import (STREAMS, GROUPS, LANES, BLOCK, EPOCHS, BANK, SCOUT, MAX_SCOUT, training)
from mode_probe import ZERO

RELEASE = ROOT/"models/acts-v2"
HEADS = ("G","B","E")
PHASES = tuple(EPOCHS)
KEYS = (*ARMS,*(f"{name}-{rep}" for rep in STREAMS for name in HEADS))


def valid_hash(k):
    return isinstance(k,str) and re.fullmatch("[0-9a-f]{64}",k) is not None


def verify_delta(obj):
    require(set(obj)=={"card","weights","model"} and obj["card"][:2]==[0.,0.],"bad delta keys")
    h = hashlib.sha256()
    for key,n in (("card",1024),("weights",102)):
        values = obj[key]
        require(len(values)==n and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<100 for x in values),
                "bad delta numbers")
        h.update(key.encode())
        b = struct.pack(f"<{n}f",*values)
        require(list(struct.unpack(f"<{n}f",b))==values,"lossy delta")
        h.update(b)
    require(h.hexdigest()==obj["model"],"delta fingerprint")
    return obj["model"]


def zero_id():
    h = hashlib.sha256()
    for k,n in (("card",1024),("weights",102)):
        h.update(k.encode())
        h.update(bytes(4*n))
    return h.hexdigest()


def native_check(proof,teams,steps,blocks):
    require(len(proof)==blocks,"block count")
    n = m = 0
    for item in proof:
        key,stats = item[:2]
        require(valid_hash(key) and set(stats)==set((*ZERO,"teams","wins","deaths","decisions","mode"))
                and stats["mode"]==MODE and not any(stats[k] for k in ZERO)
                and stats["teams"]==stats["wins"]+stats["deaths"]>0 and stats["decisions"]>0,"host failures")
        n += stats["teams"]
        m += stats["decisions"]
    require(n==teams and m==steps,"host totals do not match")


def check_bank(record,lock):
    g = record["games"]
    require(record["identity"]==lock["identity"] and g["teams"]==BANK and
            g["enter"]<=g["boss"]<=BANK and 0<=g["early"]<=g["enter"] and
            set(record["sources"])=={"boss","early"} and all(valid_hash(k) for k in record["sources"].values()),
            "bank identity or count")
    native_check(record["batches"],BANK,g["steps"],BANK//BATCH)


def check_curve(item,goal,rep,lock,initial,*,rounds=None):
    expected = EPOCHS[goal] if rounds is None else rounds
    require(expected>0 and expected%BLOCK==0 and (rounds is None or rep not in STREAMS),
            "cannot override the original schedule")
    require(set(item)=={"study","rep","goal","pool","size","starts","init","actor","curve","totals",
                        "proof","seconds"} and item["study"]==lock["identity"] and item["rep"]==rep and
            item["goal"]==goal and item["init"]==initial and item["seconds"]>0 and valid_hash(item["pool"])
            and len(item["curve"])==expected,"bad training evidence")
    if goal=="climb":
        require(item["size"]==item["starts"]==0,"unexpected replay")
        n = GROUPS[goal]
    else:
        require(item["starts"]>=item["size"]>=1,"no source")
        n = min(GROUPS[goal],item["size"])*LANES[goal]
    prev = initial
    total = Counter()
    for j,line in enumerate(item["curve"],1):
        p,e,g = line["ppo"],line["events"],line["games"]
        require(g["teams"]==n and g["steps"]==e["received"] and p["epoch"]==j and
                p["first"]==prev and valid_hash(p["last"]) and p["last"]!=prev and valid_hash(p["ema"])
                and p["grad"]>0 and 1<=p["updates"]<=5 and p["max_error"]<5.e-5
                and p["actions"]==e["eligible"]==g["eligible"]==e.get("seat0",0)+e.get("seat1",0)
                and e["target_steps"]==g["target_steps"]>=g["eligible"]>0
                and g["prefix"]==e["prefix"] and g["prefix"]+g["target_steps"]<=g["steps"]
                and ((goal=="climb" and g["prefix"]==0) or (goal!="climb" and g["prefix"]>0))
                and 0<=g["wins"]<=g["attempts"] and 0<=g["enter"]<=n,"curve order, actions or scores")
        if goal=="boss":
            require(g["attempts"]==n and g["wins"]==g["boss_wins"],"boss target count")
        if goal=="early":
            require(n<=g["attempts"]<=2*n and g["enter"]==n,"early target count")
        total.update(g)
        prev = p["last"]
    require(item["totals"]==dict(total) and total["seat0"]>0 and total["seat1"]>0 and
            verify_delta(item["actor"])==p["ema"] and p["ema"]!=initial,"EMA or campaign totals changed")
    native_check(item["proof"],total["teams"],total["steps"],expected//BLOCK)
    for j,(tr,c,after) in enumerate(item["proof"]):
        block = item["curve"][j*BLOCK:(j+1)*BLOCK]
        require(valid_hash(after) and c["teams"]==BLOCK*n and c["decisions"]==sum(x["games"]["steps"] for x in block),
                "restart evidence or native decisions")
    return item["actor"]


def read_head(folder,lock,rep,goal):
    require(rep in STREAMS and goal in PHASES,"unknown head")
    folder = folder/str(rep)
    g = check_curve(load(folder/"climb/final.json"),"climb",rep,lock,zero_id())
    if goal=="climb":
        return g
    t = load(folder/goal/"final.json")
    h = check_curve(t,goal,rep,lock,g["model"])
    if goal=="early":
        s = load(folder/"scout/summary.json")
        count = s["games"]["teams"]
        b = read_head(folder.parent,lock,rep,"boss")
        require(s["study"]==lock["identity"] and s["rep"]==rep and s["pool"]==t["pool"] and
                (s["g"],s["b"])==(g["model"],b["model"]) and SCOUT<=count<=MAX_SCOUT and count%SCOUT==0,
                "scout provenance")
        native_check(s["proof"],count,s["games"]["steps"],count//BATCH)
    return h


def state(folder,lock,key):
    require(key in KEYS,"unknown deployment")
    if key in ARMS:
        return dict(arm=key,heads={})
    tag,rep = key.split("-")
    stages = PHASES[:HEADS.index(tag)+1]
    return dict(arm="merged",heads={k:read_head(folder,lock,int(rep),k) for k in stages})


def signature(data):
    return dict(arm=data["arm"],heads={k:verify_delta(v) for k,v in data["heads"].items()})


def publish(out,reps,write=False):
    lock,bank = training()
    root = out/"learn" if write else RELEASE
    item = load(out/"bank/summary.json" if write else RELEASE/"bank.json")
    check_bank(item,bank)
    if write:
        RELEASE.mkdir(parents=True,exist_ok=True)
        if not (RELEASE/"bank.json").exists():
            atomic(RELEASE/"bank.json",item)
        require(load(RELEASE/"bank.json")==item,"different training bank")
    results = {}
    for rep in reps:
        actor = state(root,lock,f"E-{rep}")
        summary = signature(actor)
        if write:
            for k in (*PHASES,"scout"):
                leaf = Path(str(rep))/k/("summary.json" if k=="scout" else "final.json")
                local = load(root/leaf)
                (RELEASE/leaf).parent.mkdir(parents=True,exist_ok=True)
                if not (RELEASE/leaf).exists():
                    atomic(RELEASE/leaf,local)
                require(load(RELEASE/leaf)==local,"published artifact differs")
            require(signature(state(RELEASE,lock,f"E-{rep}"))==summary,"exported signature changed")
        results[rep] = summary
        print("PASS",rep,summary)
    return results


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--export",type=Path)
    parser.add_argument("--reps",type=int,nargs="+",choices=STREAMS,default=STREAMS)
    args = parser.parse_args()
    publish(args.export,args.reps,bool(args.export))
