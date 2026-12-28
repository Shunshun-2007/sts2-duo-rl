"""Standard A0. A new contract over the local 0.115.0 host, with the A10 runs kept read-only."""
from pathlib import Path
import sys
import json
import gzip
from collections import Counter

HOME0=Path(__file__).resolve().parent
sys.path.insert(0,str(HOME0.parent/"full"))
import protocol as p
from protocol import (SKILL,PREV,HERE,ROOT,SRC,DIST,PRIOR,FIT,HEAD,FLAGS,require,sha,load,dump,
                      digest,append,now,verify_panel,make_panel,QA,label,wire_id,wilson,verify_host)
from runner import native
EVID=HOME0/"evidence"
PLAN=dict(name="duo-standard-zero-01",ascension=0,mode="Standard",characters=["SILENT","SILENT"],
          flags=FLAGS,manual_gold=True,actors=2,shared=True,arbitration="alternate_on_joint_combat",
          priority="index mod 2",hidden=False,auto_single=False,team_votes=False,search=False,
          start="first original prompt",stop="native WIN/WIN or LOSS/DEATH only; log all exceptions",
          method="greedy@1",train=8192,dev=192,test=256,
          baseline="A10 warm1 + paired_h-4801 EMA + previous per-seat history, unchanged",
          previous="359e0dbcfd084d8eef7dfccbe330365cab0f728297f46864d498113042a42c0b")


def panel():
    data=make_panel("sts2-01150-duo-standard-a0-complete-v1",PLAN["train"],PLAN["dev"],PLAN["test"])
    old=p.load(p.OLD/"revisit/registration.json")["plan"]
    groups=[p.short_panel(),p.prior_panel(),p.mix_panel(),p.fit_panel(),p.erase_panel(),p.panel(),
            make_panel(old["fresh"],1,old["fresh_n"],1)]
    groups.extend(load(HERE/f"runs/pilot-{k}/panel.json") for k in (1701,1702,1703))
    values={s for seq in data["partitions"].values() for s in seq}
    require(len(values)==sum(PLAN[k] for k in ("train","dev","test")) and "9CRED1T28A10" not in values,
            "bad partition")
    for item in groups:
        require(values.isdisjoint(s for seq in item["partitions"].values() for s in seq),
                "A0 panel overlaps A10 or reserved seeds")
    return verify_panel(data)


def identity(live=False):
    previous,old=p.verified(live=live)
    require(previous["interface"]==PLAN["previous"],"old protocol changed")
    bundle=previous["identity"]
    if live:
        require(verify_host()==bundle["host"],"host check")
    return dict(parameters=PLAN,host=bundle["host"],host_manifest=bundle["host_manifest"],
                init=p.actor_sign(),files={name:sha(HOME0/name) for name in ("common0.py","arena.py","baseline.py")},
                panel=panel()["sha256"])


def register(out):
    meta=identity(True)
    out.mkdir(exist_ok=False,parents=True)
    dump(out/"panel.json",panel())
    dump(out/"registration.json",dict(utc=now(),interface=digest(meta),identity=meta))
    print("Registered new Standard A0 panel",meta["panel"],digest(meta),flush=True)


def checked(out,live=False):
    doc=load(out/"registration.json")
    seeds=load(out/"panel.json")
    require(verify_panel(seeds)==panel() and doc["identity"]==identity(live)
            and digest(doc["identity"])==doc["interface"],"registry drift")
    return doc,seeds["partitions"]


def write_rows(path,rows):
    temp=path.with_suffix(".partial")
    with gzip.open(temp,"wt",encoding="utf-8",compresslevel=2) as fp:
        for r in rows:
            fp.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
    temp.replace(path)


def read_rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as fp:
        return [json.loads(line) for line in fp]


def brief(rows):
    deaths=Counter(r["result"] for r in rows)
    return dict(n=len(rows),outcomes=dict(deaths),steps=sum(r["steps"] for r in rows),
                free=sum(r["free"] for r in rows),clears=deaths["win"],
                mean_wins=sum(r["fights_won"] for r in rows)/len(rows),
                mean_floor=sum(r["highest_floor"] for r in rows)/len(rows),
                best=max(r["highest_floor"] for r in rows),four=sum(r["fights_won"]>=4 for r in rows),
                elite=sum(r["elites_won"]>0 for r in rows),act2=sum(r["highest_act"]>=2 for r in rows),
                act3=sum(r["highest_act"]>=3 for r in rows))
